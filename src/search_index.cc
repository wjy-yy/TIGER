#include "index_storage.h"
#include "search/hnsw_index.h"
#include "query_hnsw.h"
#include "tools/data_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/time.h>
#include <unordered_set>
#include <vector>

using namespace tigerlib;

namespace {

constexpr double kSeedScale = 0.6;
constexpr double kStagnationRatio = 0.15;

struct SearchResult {
    double recall = 0;
    size_t ndc = 0;
    size_t query_ndc = 0;
    size_t graph_ndc = 0;
    size_t historical_gt_ndc = 0;
    size_t historical_gt_heap_insertions = 0;
    size_t search_hops = 0;
    size_t available_seed_count = 0;
    size_t unique_seed_count = 0;
    size_t selected_seed_count = 0;
    bool stopped_by_seed_radius = false;
    bool stopped_by_stagnation = false;
    int64_t latency_us = 0;
};

struct Options {
    std::string test_query_path;
    std::string test_gt_path;
    std::string train_gt_path;
    std::string index_path;
    std::string query_index_path;
    std::string result_path;
    std::string per_query_result_path;
    double seed_scale = kSeedScale;
    double stagnation_ratio = kStagnationRatio;
    bool disable_stagnation = false;
    size_t k = 100;
    size_t qindex_k = 5;
    size_t qindex_ef = 10;
    size_t train_gt_k = 100;
    size_t query_start = 0;
    size_t max_queries = 0;
    size_t warmup_queries = 100;
    size_t query_prefetch_lookahead = 2;
    size_t query_prefetch_cache_lines = 4;
    size_t seed_prefetch_lookahead = 2;
    size_t seed_prefetch_cache_lines = 1;
    size_t graph_prefetch_lookahead = 2;
    size_t graph_prefetch_cache_lines = 1;
    uint64_t query_order_seed = 0;
    bool shuffle_query_order = false;
    bool prefetch_data = true;
    std::vector<int> efs = {100, 120, 150, 200, 300, 500, 800, 1000, 1500, 2000};
    std::string label = "TIGER";
};

std::string CsvField(const std::string &value) {
    if (value.find_first_of(",\"\n\r") == std::string::npos) {
        return value;
    }
    std::string escaped = "\"";
    for (char ch : value) {
        if (ch == '"') {
            escaped.push_back('"');
        }
        escaped.push_back(ch);
    }
    escaped.push_back('"');
    return escaped;
}

std::vector<int> ParseIntList(const std::string &text) {
    std::vector<int> values;
    std::stringstream stream(text);
    std::string token;
    while (std::getline(stream, token, ',')) {
        if (!token.empty()) {
            values.push_back(std::stoi(token));
        }
    }
    if (values.empty()) {
        throw std::runtime_error("--efs must contain at least one value.");
    }
    return values;
}

void PrintHelp(const char *program) {
    std::cout << "Usage: " << program << " [options]\n\n"
              << "Required paths:\n"
              << "  --test_query_path PATH\n"
              << "  --test_gt_path PATH\n"
              << "  --train_gt_path PATH\n"
              << "  --index_path PATH\n"
              << "  --query_index_path PATH\n"
              << "  --result_path PATH\n\n"
              << "Optional output/workload controls:\n"
              << "  --per_query_result_path PATH\n"
              << "  --K N                    default 100\n"
              << "  --efq N                  historical-query count, default 5\n"
              << "  --query_ef N             query-index ef, default 10\n"
              << "  --g N                    GT seeds per history query, default 100\n"
              << "  --efs LIST               default 100,...,2000\n"
              << "  --query_start N          default 0\n"
              << "  --max_queries N          0 means all\n"
              << "  --warmup_queries N       default 100\n"
              << "  --query_order_seed N     enables deterministic shuffling\n"
              << "  --label TEXT\n"
              << "  --data_prefetch | --no_data_prefetch\n"
              << "  --query_prefetch_lookahead N\n"
              << "  --query_prefetch_cache_lines N\n"
              << "  --initial_seed_prefetch_lookahead N\n"
              << "  --initial_seed_prefetch_cache_lines N\n"
              << "  --graph_prefetch_lookahead N\n"
              << "  --graph_prefetch_cache_lines N\n\n"
              << "Method fixed internally: ip_float, query-index FP16, "
              << "Defaults: seed_scale=0.6, stagnation_ratio=0.15; "
              << "--seed_scale C --stagnation_ratio T --disable_stagnation; "
              << "global entrypoint enabled.\n";
}

Options ParseOptions(int argc, char *argv[]) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_value = [&]() {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for " + arg);
            }
            return std::string(argv[++i]);
        };
        if (arg == "--help" || arg == "-h") {
            PrintHelp(argv[0]);
            std::exit(0);
        } else if (arg == "--test_query_path") {
            options.test_query_path = need_value();
        } else if (arg == "--test_gt_path") {
            options.test_gt_path = need_value();
        } else if (arg == "--train_gt_path") {
            options.train_gt_path = need_value();
        } else if (arg == "--index_path") {
            options.index_path = need_value();
        } else if (arg == "--query_index_path") {
            options.query_index_path = need_value();
        } else if (arg == "--result_path") {
            options.result_path = need_value();
        } else if (arg == "--per_query_result_path") {
            options.per_query_result_path = need_value();
        } else if (arg == "--seed_scale") {
            options.seed_scale = std::stod(need_value());
        } else if (arg == "--stagnation_ratio") {
            options.stagnation_ratio = std::stod(need_value());
        } else if (arg == "--disable_stagnation") {
            options.disable_stagnation = true;
        } else if (arg == "--K") {
            options.k = std::stoull(need_value());
        } else if (arg == "--efq") {
            options.qindex_k = std::stoull(need_value());
        } else if (arg == "--query_ef") {
            options.qindex_ef = std::stoull(need_value());
        } else if (arg == "--g") {
            options.train_gt_k = std::stoull(need_value());
        } else if (arg == "--efs") {
            options.efs = ParseIntList(need_value());
        } else if (arg == "--query_start") {
            options.query_start = std::stoull(need_value());
        } else if (arg == "--max_queries") {
            options.max_queries = std::stoull(need_value());
        } else if (arg == "--warmup_queries") {
            options.warmup_queries = std::stoull(need_value());
        } else if (arg == "--query_order_seed") {
            options.query_order_seed = std::stoull(need_value());
            options.shuffle_query_order = true;
        } else if (arg == "--label") {
            options.label = need_value();
        } else if (arg == "--data_prefetch") {
            options.prefetch_data = true;
        } else if (arg == "--no_data_prefetch") {
            options.prefetch_data = false;
        } else if (arg == "--query_prefetch_lookahead") {
            options.query_prefetch_lookahead = std::stoull(need_value());
        } else if (arg == "--query_prefetch_cache_lines") {
            options.query_prefetch_cache_lines = std::stoull(need_value());
        } else if (arg == "--initial_seed_prefetch_lookahead") {
            options.seed_prefetch_lookahead = std::stoull(need_value());
        } else if (arg == "--initial_seed_prefetch_cache_lines") {
            options.seed_prefetch_cache_lines = std::stoull(need_value());
        } else if (arg == "--graph_prefetch_lookahead") {
            options.graph_prefetch_lookahead = std::stoull(need_value());
        } else if (arg == "--graph_prefetch_cache_lines") {
            options.graph_prefetch_cache_lines = std::stoull(need_value());
        } else {
            throw std::runtime_error("Unknown/removed argument: " + arg);
        }
    }

    if (options.test_query_path.empty() || options.test_gt_path.empty() ||
        options.train_gt_path.empty() || options.index_path.empty() ||
        options.query_index_path.empty() || options.result_path.empty()) {
        throw std::runtime_error("Missing required path option.");
    }
    if (options.k == 0 || options.qindex_k == 0 || options.qindex_ef < options.qindex_k ||
        options.train_gt_k == 0) {
        throw std::runtime_error("Require K>0, efq>0, query_ef>=efq, and g>0.");
    }
    if (!std::isfinite(options.seed_scale) || options.seed_scale <= 0 ||
        !std::isfinite(options.stagnation_ratio) || options.stagnation_ratio <= 0) {
        throw std::runtime_error("seed_scale and stagnation_ratio must be finite and positive; use "
                                 "--disable_stagnation to disable.");
    }
    for (int ef : options.efs) {
        if (ef <= 0) {
            throw std::runtime_error("Every ef must be positive.");
        }
    }
    if (options.query_prefetch_cache_lines == 0 || options.seed_prefetch_cache_lines == 0 ||
        options.graph_prefetch_cache_lines == 0) {
        throw std::runtime_error("Prefetch cache-line counts must be positive.");
    }
    return options;
}

void BuildEntryPoints(float *query, QueryHNSW *query_index, const int *train_gt,
                      size_t train_gt_rows, size_t train_gt_dim, const Options &options,
                      size_t &query_ndc, std::vector<id_t> &entry_points) {
    query_ndc = 0;
    const auto history = query_index->searchKnn(
        query, options.qindex_k, options.qindex_ef, query_ndc, options.prefetch_data, 0,
        options.query_prefetch_lookahead, options.query_prefetch_cache_lines);

    entry_points.clear();
    entry_points.reserve(history.size() * options.train_gt_k);
    for (const auto &item : history) {
        const id_t query_id = item.second;
        if (static_cast<size_t>(query_id) >= train_gt_rows) {
            throw std::runtime_error("Query-index result exceeds train-GT row count.");
        }
        const int *row = train_gt + static_cast<size_t>(query_id) * train_gt_dim;
        for (size_t rank = 0; rank < options.train_gt_k; ++rank) {
            entry_points.push_back(static_cast<id_t>(row[rank]));
        }
    }
    std::sort(entry_points.begin(), entry_points.end());
    entry_points.erase(std::unique(entry_points.begin(), entry_points.end()), entry_points.end());
}

SearchResult RunSingleQuery(float *query, const int *gt, size_t ef, HNSW_NGFix<float> *base_index,
                            QueryHNSW *query_index, const int *train_gt, size_t train_gt_rows,
                            size_t train_gt_dim, const Options &config) {
    timeval start{};
    gettimeofday(&start, nullptr);

    static thread_local std::vector<id_t> entry_points;
    size_t query_ndc = 0;
    BuildEntryPoints(query, query_index, train_gt, train_gt_rows, train_gt_dim, config, query_ndc,
                     entry_points);

    const size_t selected_seed_count = static_cast<size_t>(std::ceil(
        config.seed_scale * std::sqrt(static_cast<double>(config.k) * static_cast<double>(ef))));
    const size_t stagnation_hops =
        config.disable_stagnation
            ? 0
            : std::max<size_t>(
                  1, static_cast<size_t>(static_cast<double>(ef) * config.stagnation_ratio));

    size_t base_ndc = 0;
    QueryIndexSearchStats stats;
    const auto result = base_index->searchKnn(
        query, config.k, ef, base_ndc, entry_points, selected_seed_count, stagnation_hops,
        config.prefetch_data, config.seed_prefetch_lookahead, config.seed_prefetch_cache_lines,
        config.graph_prefetch_lookahead, config.graph_prefetch_cache_lines, stats);

    timeval finish{};
    gettimeofday(&finish, nullptr);
    const int64_t latency_us =
        (finish.tv_sec - start.tv_sec) * 1000000ll + (finish.tv_usec - start.tv_usec);
    if (result.size() < config.k) {
        throw std::runtime_error("Search returned fewer than K results.");
    }

    std::unordered_set<id_t> expected;
    expected.reserve(config.k * 2);
    for (size_t rank = 0; rank < config.k; ++rank) {
        expected.insert(static_cast<id_t>(gt[rank]));
    }
    size_t hits = 0;
    for (size_t rank = 0; rank < config.k; ++rank) {
        hits += expected.erase(result[rank].second);
    }

    return SearchResult{static_cast<double>(hits) / static_cast<double>(config.k),
                        query_ndc + base_ndc,
                        query_ndc,
                        base_ndc - stats.historical_gt_ndc,
                        stats.historical_gt_ndc,
                        stats.historical_gt_heap_insertions,
                        stats.search_hops,
                        entry_points.size(),
                        stats.unique_seed_count,
                        stats.selected_seed_count,
                        stats.stopped_by_seed_radius,
                        stats.stopped_by_stagnation,
                        latency_us};
}

void WriteResultHeader(std::ostream &output) {
    output << "label,ef,recall,qps,ndc,query_ndc,graph_ndc,"
           << "historical_gt_ndc,historical_gt_heap_insertions,search_hops,"
           << "available_seed_count,unique_seed_count,selected_seed_count,"
           << "stagnation_hops,radius_stop_rate,stagnation_stop_rate,latency_ms\n";
}

void WritePerQueryHeader(std::ostream &output) {
    output << "label,ef,query_id,recall,ndc,query_ndc,graph_ndc,"
           << "historical_gt_ndc,historical_gt_heap_insertions,search_hops,"
           << "available_seed_count,unique_seed_count,selected_seed_count,"
           << "stopped_by_seed_radius,stopped_by_stagnation,latency_ms\n";
}

void Evaluate(std::ostream &output, std::ostream *per_query_output, float *queries,
              const int *test_gt, const std::vector<size_t> &query_order, size_t test_count,
              size_t vector_dim, size_t test_gt_dim, HNSW_NGFix<float> *base_index,
              QueryHNSW *query_index, const int *train_gt, size_t train_gt_rows,
              size_t train_gt_dim, const Options &config) {
    for (int ef_value : config.efs) {
        const size_t ef = static_cast<size_t>(ef_value);
        const size_t warmups = std::min(config.warmup_queries, test_count);
        for (size_t index = 0; index < warmups; ++index) {
            const size_t offset = query_order[index];
            RunSingleQuery(queries + offset * vector_dim, test_gt + offset * test_gt_dim, ef,
                           base_index, query_index, train_gt, train_gt_rows, train_gt_dim, config);
        }

        double recall = 0;
        double ndc = 0;
        double query_ndc = 0;
        double graph_ndc = 0;
        double historical_gt_ndc = 0;
        double historical_gt_heap_insertions = 0;
        double search_hops = 0;
        double available_seed_count = 0;
        double unique_seed_count = 0;
        double selected_seed_count = 0;
        double radius_stop_rate = 0;
        double stagnation_stop_rate = 0;
        int64_t total_latency_us = 0;

        for (size_t index = 0; index < test_count; ++index) {
            const size_t offset = query_order[index];
            const SearchResult result = RunSingleQuery(
                queries + offset * vector_dim, test_gt + offset * test_gt_dim, ef, base_index,
                query_index, train_gt, train_gt_rows, train_gt_dim, config);
            recall += result.recall;
            ndc += result.ndc;
            query_ndc += result.query_ndc;
            graph_ndc += result.graph_ndc;
            historical_gt_ndc += result.historical_gt_ndc;
            historical_gt_heap_insertions += result.historical_gt_heap_insertions;
            search_hops += result.search_hops;
            available_seed_count += result.available_seed_count;
            unique_seed_count += result.unique_seed_count;
            selected_seed_count += result.selected_seed_count;
            radius_stop_rate += result.stopped_by_seed_radius;
            stagnation_stop_rate += result.stopped_by_stagnation;
            total_latency_us += result.latency_us;

            if (per_query_output != nullptr) {
                (*per_query_output)
                    << CsvField(config.label) << ',' << ef << ',' << config.query_start + offset
                    << ',' << result.recall << ',' << result.ndc << ',' << result.query_ndc << ','
                    << result.graph_ndc << ',' << result.historical_gt_ndc << ','
                    << result.historical_gt_heap_insertions << ',' << result.search_hops << ','
                    << result.available_seed_count << ',' << result.unique_seed_count << ','
                    << result.selected_seed_count << ',' << result.stopped_by_seed_radius << ','
                    << result.stopped_by_stagnation << ','
                    << static_cast<double>(result.latency_us) / 1000.0 << '\n';
            }
        }

        const double count = static_cast<double>(test_count);
        const double qps =
            total_latency_us == 0 ? 0 : count * 1000000.0 / static_cast<double>(total_latency_us);
        const double latency_ms = static_cast<double>(total_latency_us) / count / 1000.0;
        const size_t stagnation_hops =
            config.disable_stagnation
                ? 0
                : std::max<size_t>(
                      1, static_cast<size_t>(static_cast<double>(ef) * config.stagnation_ratio));
        output << CsvField(config.label) << ',' << ef << ',' << recall / count << ',' << qps << ','
               << ndc / count << ',' << query_ndc / count << ',' << graph_ndc / count << ','
               << historical_gt_ndc / count << ',' << historical_gt_heap_insertions / count << ','
               << search_hops / count << ',' << available_seed_count / count << ','
               << unique_seed_count / count << ',' << selected_seed_count / count << ','
               << stagnation_hops << ',' << radius_stop_rate / count << ','
               << stagnation_stop_rate / count << ',' << latency_ms << '\n';
        output.flush();
        if (per_query_output != nullptr) {
            per_query_output->flush();
        }
        std::cerr << config.label << " ef=" << ef << " recall=" << recall / count << " qps=" << qps
                  << " ndc=" << ndc / count << " selected_seeds=" << selected_seed_count / count
                  << " stagnation_hops=" << stagnation_hops << '\n';
    }
}

} // namespace

int main(int argc, char *argv[]) {
    try {
        const auto load_begin = std::chrono::steady_clock::now();
        const Options config = ParseOptions(argc, argv);

        size_t query_rows = 0;
        size_t vector_dim = 0;
        std::unique_ptr<float[]> all_queries(
            LoadData<float>(config.test_query_path, query_rows, vector_dim));
        size_t test_gt_rows = 0;
        size_t test_gt_dim = 0;
        std::unique_ptr<int[]> all_test_gt(
            LoadData<int>(config.test_gt_path, test_gt_rows, test_gt_dim));
        size_t train_gt_rows = 0;
        size_t train_gt_dim = 0;
        std::unique_ptr<int[]> train_gt(
            LoadData<int>(config.train_gt_path, train_gt_rows, train_gt_dim));

        const size_t available = std::min(query_rows, test_gt_rows);
        if (config.query_start >= available) {
            throw std::runtime_error("query_start exceeds available rows.");
        }
        size_t test_count = available - config.query_start;
        if (config.max_queries > 0) {
            test_count = std::min(test_count, config.max_queries);
        }
        if (config.k > test_gt_dim || config.train_gt_k > train_gt_dim) {
            throw std::runtime_error("K or g exceeds the corresponding GT width.");
        }

        std::vector<size_t> query_order(test_count);
        std::iota(query_order.begin(), query_order.end(), 0);
        if (config.shuffle_query_order) {
            std::mt19937_64 generator(config.query_order_seed);
            std::shuffle(query_order.begin(), query_order.end(), generator);
        }

        auto base_index = std::make_unique<HNSW_NGFix<float>>(IP_float, config.index_path);
        auto query_index = std::make_unique<QueryHNSW>(IP_float, config.query_index_path);
        if (query_index->graph->M_ != 16)
            throw std::runtime_error("0916 requires full Query HNSW M=16");
        query_index->enableFloat16QueryData();
        if (query_index->n.load() > train_gt_rows) {
            throw std::runtime_error("Query index has more nodes than train-GT rows.");
        }

        std::cout << "[SearchLoad] input_and_index_load_ms="
                  << index_storage::ms(load_begin, std::chrono::steady_clock::now()) << std::endl;
        std::ofstream output(config.result_path);
        if (!output) {
            throw std::runtime_error("Cannot open result_path.");
        }
        WriteResultHeader(output);

        std::ofstream per_query_output;
        std::ostream *per_query_stream = nullptr;
        if (!config.per_query_result_path.empty()) {
            per_query_output.open(config.per_query_result_path);
            if (!per_query_output) {
                throw std::runtime_error("Cannot open per_query_result_path.");
            }
            WritePerQueryHeader(per_query_output);
            per_query_stream = &per_query_output;
        }

        std::cerr << "method=TIGER metric=ip_float query_fp16=1"
                  << " queries=" << test_count << " K=" << config.k << " efq=" << config.qindex_k
                  << " query_ef=" << config.qindex_ef << " g=" << config.train_gt_k
                  << " seed_scale=" << config.seed_scale
                  << " stagnation_ratio=" << config.stagnation_ratio
                  << " disable_stagnation=" << config.disable_stagnation
                  << " data_prefetch=" << config.prefetch_data << " query_order="
                  << (config.shuffle_query_order ? std::to_string(config.query_order_seed)
                                                 : std::string("sequential"))
                  << '\n';

        Evaluate(output, per_query_stream, all_queries.get() + config.query_start * vector_dim,
                 all_test_gt.get() + config.query_start * test_gt_dim, query_order, test_count,
                 vector_dim, test_gt_dim, base_index.get(), query_index.get(), train_gt.get(),
                 train_gt_rows, train_gt_dim, config);

        return 0;
    } catch (const std::exception &error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
