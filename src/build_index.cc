#include "index_storage.h"
#include "builder/hnsw_index.h"
#include "builder/support.h"
#include "builder/trace.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <omp.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace tigerlib;

namespace {

struct Config {
    std::string train_query_path;
    std::string train_gt_path;
    std::string base_graph_path;
    std::string result_index_path;
    std::string metric_str = "ip_float";
    size_t k = 20;
    size_t ef_high = 500;
    size_t gt_topk = 10;
    size_t delta_t = std::numeric_limits<size_t>::max();
    size_t threads = 32;
    size_t batch_size = 100000;
    size_t max_queries = 0;
};

struct Counts0916 {
    uint64_t candidates = 0, attempts = 0, duplicates = 0, rejected = 0, invalid = 0, evictions = 0;
};
Counts0916 counts0916;

struct IndexHeader {
    size_t m = 0;
    size_t mex = 0;
};

struct StageOpsPack {
    std::vector<uint64_t> candidate_edges;
    std::vector<tigerlib::StageEdgeOp> ops;
};

struct EdgeLifecycleState {
    uint8_t add_batch = 0;
    uint8_t last_visit_batch = 0;
    bool has_last_visit = false;
};

using EdgeLifecycleMap = std::pmr::unordered_map<uint64_t, EdgeLifecycleState>;

enum class AddEdgeOutcome : uint8_t {
    kInvalid = 0,
    kDuplicate,
    kSuccess,
    kRejected,
};

struct AddEdgeAttemptResult {
    AddEdgeOutcome outcome = AddEdgeOutcome::kInvalid;
    bool has_evicted = false;
    uint64_t evicted_edge = 0;
};

static constexpr uint16_t SCORE_MAX_FINITE = static_cast<uint16_t>(SCORE_INF - 1);
static constexpr float LARGE_MAP_MAX_LOAD_FACTOR = 2.0f;
static constexpr size_t EDGE_MISS_RESERVE = 350000000;
static constexpr size_t EDGE_LIFECYCLE_RESERVE = 300000000;

class FlatEdgeMissCounts {
  public:
    static constexpr uint64_t EMPTY = std::numeric_limits<uint64_t>::max();
    static constexpr size_t SHARD_BITS = 8;
    static constexpr size_t SHARD_COUNT = size_t{1} << SHARD_BITS;

    struct Shard {
        std::vector<uint64_t> keys;
        std::vector<uint16_t> values;
        size_t mask = 0;
        size_t size = 0;
        size_t max_size = 0;
    };

    void reserve(size_t expected_keys) {
        const size_t per_shard = (expected_keys + SHARD_COUNT - 1) / SHARD_COUNT;
        for (Shard &shard : shards_) {
            initializeShard(shard, capacityForExpected(per_shard));
        }
        size_ = 0;
    }

    uint16_t value(uint64_t key) const {
        const size_t hashed = hash(key);
        const Shard &shard = shards_[shardIndex(hashed)];
        if (shard.keys.empty()) {
            return 0;
        }
        size_t slot = hashed & shard.mask;
        while (true) {
            const uint64_t stored = shard.keys[slot];
            if (stored == key) {
                return shard.values[slot];
            }
            if (stored == EMPTY) {
                return 0;
            }
            slot = (slot + 1) & shard.mask;
        }
    }

    static size_t shardForKey(uint64_t key) {
        return shardIndex(hash(key));
    }

    void addSaturatedExclusiveShard(size_t shard_index, uint64_t key, uint16_t increment) {
        if (key == EMPTY || shard_index >= SHARD_COUNT) {
            throw std::runtime_error("Invalid edge/shard in parallel edge-miss aggregate");
        }
        const size_t hashed = hash(key);
        if (shardIndex(hashed) != shard_index) {
            throw std::runtime_error("Edge-miss aggregate routed an edge to the wrong shard");
        }
        Shard &shard = shards_[shard_index];
        if (shard.keys.empty()) {
            initializeShard(shard, 16);
        }
        size_t slot = hashed & shard.mask;
        while (true) {
            if (shard.keys[slot] == key) {
                const uint32_t sum = static_cast<uint32_t>(shard.values[slot]) + increment;
                shard.values[slot] = static_cast<uint16_t>(std::min<uint32_t>(sum, SCORE_MAX_FINITE));
                return;
            }
            if (shard.keys[slot] == EMPTY) {
                if (shard.size >= shard.max_size) {
                    growShard(shard);
                    slot = hashed & shard.mask;
                    continue;
                }
                shard.keys[slot] = key;
                shard.values[slot] = increment;
                ++shard.size;
                return;
            }
            slot = (slot + 1) & shard.mask;
        }
    }

    void recountSizeAfterExclusiveShardUpdates() {
        size_ = 0;
        for (const Shard &shard : shards_) {
            size_ += shard.size;
        }
    }

  private:
    static size_t capacityForExpected(size_t expected_keys) {
        const size_t needed = expected_keys + expected_keys / 2 + 1;
        size_t capacity = 16;
        while (capacity < needed) {
            if (capacity > std::numeric_limits<size_t>::max() / 2) {
                throw std::overflow_error("FlatEdgeMissCounts capacity overflow");
            }
            capacity *= 2;
        }
        return capacity;
    }

    static void initializeShard(Shard &shard, size_t capacity) {
        shard.keys.assign(capacity, EMPTY);
        shard.values.assign(capacity, 0);
        shard.mask = capacity - 1;
        shard.size = 0;
        shard.max_size = capacity * 7 / 10;
    }

    static void growShard(Shard &shard) {
        if (shard.keys.size() > std::numeric_limits<size_t>::max() / 2) {
            throw std::overflow_error("FlatEdgeMissCounts shard capacity overflow");
        }
        const size_t new_capacity = shard.keys.size() * 2;
        std::vector<uint64_t> old_keys = std::move(shard.keys);
        std::vector<uint16_t> old_values = std::move(shard.values);
        initializeShard(shard, new_capacity);
        for (size_t i = 0; i < old_keys.size(); ++i) {
            const uint64_t key = old_keys[i];
            if (key == EMPTY) {
                continue;
            }
            size_t slot = hash(key) & shard.mask;
            while (shard.keys[slot] != EMPTY) {
                slot = (slot + 1) & shard.mask;
            }
            shard.keys[slot] = key;
            shard.values[slot] = old_values[i];
            ++shard.size;
        }
    }

    static size_t hash(uint64_t key) {
        key ^= key >> 30;
        key *= 0xbf58476d1ce4e5b9ULL;
        key ^= key >> 27;
        key *= 0x94d049bb133111ebULL;
        key ^= key >> 31;
        return static_cast<size_t>(key);
    }

    static size_t shardIndex(size_t hashed) {
        return hashed >> (std::numeric_limits<size_t>::digits - SHARD_BITS);
    }

    std::array<Shard, SHARD_COUNT> shards_;
    size_t size_ = 0;
};

struct EdgeMissShardBucket {
    std::vector<uint64_t> edges;
    std::vector<uint16_t> increments;
};

inline void addSaturated(uint64_t &dst, uint64_t inc) {
    if (std::numeric_limits<uint64_t>::max() - dst < inc) {
        dst = std::numeric_limits<uint64_t>::max();
        return;
    }
    dst += inc;
}

inline void addSaturated(uint16_t &dst, uint64_t inc) {
    const uint64_t room = static_cast<uint64_t>(std::numeric_limits<uint16_t>::max() - dst);
    dst = inc >= room ? std::numeric_limits<uint16_t>::max() : static_cast<uint16_t>(dst + inc);
}

inline uint32_t effectiveEdgeBatch(const EdgeLifecycleState *state) {
    if (state == nullptr) {
        return 0;
    }
    return state->has_last_visit ? state->last_visit_batch : state->add_batch;
}

bool increaseRepairEdgeScore(HNSW_NGFix<float> &index, uint64_t enc, uint32_t requested_delta,
                             uint32_t &actual_delta) {
    actual_delta = 0;
    if (requested_delta == 0) {
        return true;
    }

    const id_t from = tigerlib::decodeEdgeFrom(enc);
    const id_t to = tigerlib::decodeEdgeTo(enc);
    if (from >= index.n || to >= index.n) {
        return false;
    }

    id_t *neighbors = index.Graph[from].get_neighbors();
    const uint8_t ngfix_sz = GET_REPAIR_SZ((uint8_t *)neighbors);
    const uint8_t ngfix_capacity = GET_REPAIR_CAPACITY((uint8_t *)neighbors);
    if (ngfix_sz == 0 || ngfix_capacity == 0 || index.Graph[from].scores == nullptr) {
        return false;
    }

    const size_t begin = static_cast<size_t>(ngfix_capacity) - static_cast<size_t>(ngfix_sz);
    const size_t offset =
        node::find_neighbor_offset(neighbors + begin + 1, static_cast<size_t>(ngfix_sz), to);
    if (offset == static_cast<size_t>(ngfix_sz)) {
        return false;
    }
    const size_t score_index = begin + offset;
    const uint16_t old_score = index.Graph[from].scores[score_index];
    if (old_score >= SCORE_MAX_FINITE) {
        return true;
    }
    const uint32_t room = static_cast<uint32_t>(SCORE_MAX_FINITE - old_score);
    actual_delta = std::min(requested_delta, room);
    index.Graph[from].scores[score_index] = static_cast<uint16_t>(old_score + actual_delta);
    return true;
}

void applyRehitUpdatesParallel(HNSW_NGFix<float> &index,
                               const std::vector<std::pair<uint64_t, uint64_t>> &edge_gt_counts,
                               EdgeLifecycleMap &edge_lifecycle,
                               uint32_t current_batch, size_t thread_count) {
    if (edge_gt_counts.empty()) {
        return;
    }

    struct SourceRange {
        size_t begin = 0;
        size_t end = 0;
    };
    std::vector<SourceRange> ranges;
    ranges.reserve(edge_gt_counts.size() / 4 + 1);
    for (size_t begin = 0; begin < edge_gt_counts.size();) {
        const id_t source = tigerlib::decodeEdgeFrom(edge_gt_counts[begin].first);
        size_t end = begin + 1;
        while (end < edge_gt_counts.size() &&
               tigerlib::decodeEdgeFrom(edge_gt_counts[end].first) == source) {
            ++end;
        }
        ranges.push_back({begin, end});
        begin = end;
    }

    std::atomic<bool> lifecycle_missing{false};
#pragma omp parallel num_threads(static_cast <int>(thread_count))
    {
#pragma omp for schedule(dynamic, 256)
        for (long long raw_range = 0; raw_range < static_cast<long long>(ranges.size());
             ++raw_range) {
            const auto range = ranges[static_cast<size_t>(raw_range)];
            for (size_t pos = range.begin; pos < range.end; ++pos) {
                const uint64_t enc = edge_gt_counts[pos].first;
                const uint64_t cnt_gt = edge_gt_counts[pos].second;
                auto lifecycle_it = edge_lifecycle.find(enc);
                if (lifecycle_it == edge_lifecycle.end()) {
                    lifecycle_missing.store(true, std::memory_order_relaxed);
                    continue;
                }
                EdgeLifecycleState &state = lifecycle_it->second;
                const uint32_t requested_delta =
                    static_cast<uint32_t>(std::min<uint64_t>(cnt_gt, SCORE_MAX_FINITE));
                if (requested_delta == 0) {
                    continue;
                }
                uint32_t actual_delta = 0;
                if (!increaseRepairEdgeScore(index, enc, requested_delta, actual_delta)) {
                    continue;
                }
                if (actual_delta == 0) {
                    continue;
                }
                state.last_visit_batch = static_cast<uint16_t>(current_batch);
                state.has_last_visit = true;
            }
        }
    }
    if (lifecycle_missing.load(std::memory_order_relaxed)) {
        throw std::runtime_error(
            "Existing repair edge lacked lifecycle state during exact parallel update");
    }
}

struct RepairScoreMinimum {
    uint16_t value = SCORE_INF;
    size_t index = 0;
    size_t inf_count = 0;
};

inline RepairScoreMinimum scanRepairScoreMinimum(const uint16_t *values, size_t begin,
                                                       size_t end) {
    RepairScoreMinimum result;
    result.index = begin;
    const size_t count = end - begin;
#if defined(__AVX512BW__)
    if (count >= 32 && count <= 64) {
        const __m512i inf = _mm512_set1_epi16(static_cast<int16_t>(SCORE_INF));
        const __m512i first = _mm512_loadu_si512(reinterpret_cast<const void *>(values + begin));
        const size_t tail_count = count - 32;
        const __mmask32 tail_mask = tail_count == 32
                                        ? static_cast<__mmask32>(~uint32_t{0})
                                        : static_cast<__mmask32>((uint32_t{1} << tail_count) - 1);
        const __m512i second = _mm512_mask_loadu_epi16(inf, tail_mask, values + begin + 32);
        const __m512i combined = _mm512_min_epu16(first, second);
        const __m256i combined256 = _mm256_min_epu16(_mm512_castsi512_si256(combined),
                                                     _mm512_extracti64x4_epi64(combined, 1));
        __m128i combined128 = _mm_min_epu16(_mm256_castsi256_si128(combined256),
                                            _mm256_extracti128_si256(combined256, 1));
        combined128 = _mm_min_epu16(combined128, _mm_srli_si128(combined128, 8));
        combined128 = _mm_min_epu16(combined128, _mm_srli_si128(combined128, 4));
        combined128 = _mm_min_epu16(combined128, _mm_srli_si128(combined128, 2));
        result.value = static_cast<uint16_t>(_mm_extract_epi16(combined128, 0));
        const __m512i minimum = _mm512_set1_epi16(static_cast<int16_t>(result.value));
        const __mmask32 first_matches = _mm512_cmpeq_epu16_mask(first, minimum);
        if (first_matches != 0) {
            result.index =
                begin + static_cast<size_t>(__builtin_ctz(static_cast<uint32_t>(first_matches)));
        } else {
            const __mmask32 second_matches = _mm512_cmpeq_epu16_mask(second, minimum) & tail_mask;
            result.index =
                begin + 32 +
                static_cast<size_t>(__builtin_ctz(static_cast<uint32_t>(second_matches)));
        }
        result.inf_count =
            static_cast<size_t>(
                __builtin_popcount(static_cast<uint32_t>(_mm512_cmpeq_epu16_mask(first, inf)))) +
            static_cast<size_t>(__builtin_popcount(
                static_cast<uint32_t>(_mm512_cmpeq_epu16_mask(second, inf) & tail_mask)));
        return result;
    }
#endif
    for (size_t i = begin; i < end; ++i) {
        const uint16_t current = values[i];
        if (current < result.value) {
            result.value = current;
            result.index = i;
        }
        if (current == SCORE_INF) {
            ++result.inf_count;
        }
    }
    return result;
}

inline AddEdgeAttemptResult tryAddDirectedEdgeSerial(HNSW_NGFix<float> &index,
                                                     const IndexHeader &index_header,
                                                     EdgeLifecycleMap &edge_lifecycle, id_t from,
                                                     id_t to, uint16_t edge_score) {
    AddEdgeAttemptResult result;
    if (from == to || from >= index.n || to >= index.n) {
        result.outcome = AddEdgeOutcome::kInvalid;
        return result;
    }

    id_t *neighbors = index.Graph[from].get_neighbors();
    ExistingNeighborKind existing_kind = ExistingNeighborKind::kNone;
    existing_kind = index.Graph[from].update_repair_neighbor_score(to, edge_score);
    if (existing_kind != ExistingNeighborKind::kNone) {
        result.outcome = AddEdgeOutcome::kDuplicate;
        return result;
    }

    neighbors = index.Graph[from].get_neighbors();
    const uint8_t ngfix_sz = GET_REPAIR_SZ((uint8_t *)neighbors);
    const uint8_t ngfix_capacity = GET_REPAIR_CAPACITY((uint8_t *)neighbors);

    id_t evicted_to = std::numeric_limits<id_t>::max();
    if (ngfix_sz == index_header.mex) {
        const size_t begin = static_cast<size_t>(ngfix_capacity) - static_cast<size_t>(ngfix_sz);
        const size_t end = static_cast<size_t>(ngfix_capacity);
        const RepairScoreMinimum minimum =
            scanRepairScoreMinimum(index.Graph[from].scores, begin, end);
        const size_t inf_cnt = minimum.inf_count;
        const size_t min_idx = minimum.index;
        const uint16_t min_score = minimum.value;
        if (edge_score == SCORE_INF && inf_cnt >= static_cast<float>(index_header.mex) * INF_RATIO) {
            result.outcome = AddEdgeOutcome::kRejected;
            return result;
        }
        if (edge_score < min_score) {
            result.outcome = AddEdgeOutcome::kRejected;
            return result;
        }

        size_t chosen_idx = min_idx;
        if (edge_score == min_score) {
            uint32_t oldest_batch = std::numeric_limits<uint32_t>::max();
            // Break minimum-score ties by oldest batch, then adjacency order.
            for (size_t idx = begin; idx < end; ++idx) {
                if (index.Graph[from].scores[idx] != min_score) {
                    continue;
                }
                const uint64_t existing_enc =
                    tigerlib::encodeDirectedEdge(from, neighbors[idx + 1]);
                const auto it = edge_lifecycle.find(existing_enc);
                const uint32_t batch =
                    effectiveEdgeBatch(it == edge_lifecycle.end() ? nullptr : &it->second);
                if (batch < oldest_batch) {
                    oldest_batch = batch;
                    chosen_idx = idx;
                }
            }
        }

        evicted_to = neighbors[chosen_idx + 1];
        index.Graph[from].scores[chosen_idx] = edge_score;
        neighbors[chosen_idx + 1] = to;
    } else {
        index.Graph[from].add_repair_neighbor(to, edge_score, index_header.mex);
    }

    if (evicted_to != std::numeric_limits<id_t>::max() && evicted_to != to) {
        result.has_evicted = true;
        result.evicted_edge = tigerlib::encodeDirectedEdge(from, evicted_to);
    }

    result.outcome = AddEdgeOutcome::kSuccess;
    return result;
}

Metric parseMetric(const std::string &metric_str) {
    if (metric_str == "ip_float") {
        return IP_float;
    }
    if (metric_str == "l2_float") {
        return L2_float;
    }
    throw std::runtime_error("Unsupported metric: " + metric_str);
}

Config parseArgs(int argc, char **argv) {
    Config config;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_value = [&](const std::string &name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for argument: " + name);
            }
            return argv[++i];
        };

        if (arg == "--train_query_path") {
            config.train_query_path = need_value(arg);
        } else if (arg == "--train_gt_path") {
            config.train_gt_path = need_value(arg);
        } else if (arg == "--base_graph_path") {
            config.base_graph_path = need_value(arg);
        } else if (arg == "--result_index_path") {
            config.result_index_path = need_value(arg);
        } else if (arg == "--metric") {
            config.metric_str = need_value(arg);
        } else if (arg == "--k") {
            config.k = static_cast<size_t>(std::stoull(need_value(arg)));
        } else if (arg == "--ef_high") {
            config.ef_high = static_cast<size_t>(std::stoull(need_value(arg)));
        } else if (arg == "--gt_topk") {
            config.gt_topk = static_cast<size_t>(std::stoull(need_value(arg)));
        } else if (arg == "--delta_t") {
            config.delta_t = static_cast<size_t>(std::stoull(need_value(arg)));

        } else if (arg == "--threads") {
            config.threads = static_cast<size_t>(std::stoull(need_value(arg)));
        } else if (arg == "--batch_size") {
            config.batch_size = static_cast<size_t>(std::stoull(need_value(arg)));
        } else if (arg == "--max_queries") {
            config.max_queries = static_cast<size_t>(std::stoull(need_value(arg)));
        } else if (arg == "--help" || arg == "-h") {
            std::cout
                << "Usage: build_index --train_query_path F --train_gt_path G --base_graph_path B "
                   "--result_index_path O\n"
                << "Unit-vector inputs implement cosine.\n"
                << "TIGER query-guided graph construction.\n"
                << "Other options: --k --ef_high --gt_topk --delta_t --threads --batch_size "
                   "--max_queries\n";
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown argument: " + arg);
        }
    }

    if (config.train_query_path.empty() || config.train_gt_path.empty() ||
        config.base_graph_path.empty() || config.result_index_path.empty()) {
        throw std::runtime_error("Missing required arguments.");
    }
    if (config.k == 0 || config.ef_high == 0 || config.batch_size == 0 || config.gt_topk == 0) {
        throw std::runtime_error("k/ef_high/batch_size/gt_topk must be positive.");
    }
    if (config.threads == 0) {
        config.threads = 1;
    }
    return config;
}

IndexHeader readIndexHeader(const std::string &index_path) {
    std::ifstream input(index_path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Failed to open index file: " + index_path);
    }

    IndexHeader header;
    size_t ignored_m0 = 0;
    input.read(reinterpret_cast<char *>(&header.m), sizeof(header.m));
    input.read(reinterpret_cast<char *>(&ignored_m0), sizeof(ignored_m0));
    input.read(reinterpret_cast<char *>(&header.mex), sizeof(header.mex));
    if (!input) {
        throw std::runtime_error("Failed to read index header from: " + index_path);
    }
    return header;
}

template <typename Value>
void radixSortByPrimaryEdge(std::vector<std::pair<uint64_t, Value>> &items) {
    if (items.size() < 2) {
        return;
    }
    constexpr size_t RADIX_BITS = 16;
    constexpr size_t RADIX_SIZE = 1ULL << RADIX_BITS;
    constexpr uint64_t RADIX_MASK = RADIX_SIZE - 1;
    std::vector<std::pair<uint64_t, Value>> scratch(items.size());
    std::vector<size_t> offsets(RADIX_SIZE);
    auto *src = &items;
    auto *dst = &scratch;
    for (size_t shift = 0; shift < 64; shift += RADIX_BITS) {
        std::fill(offsets.begin(), offsets.end(), 0);
        for (const auto &item : *src) {
            ++offsets[static_cast<size_t>((item.first >> shift) & RADIX_MASK)];
        }
        size_t prefix = 0;
        for (size_t &count : offsets) {
            const size_t bucket_size = count;
            count = prefix;
            prefix += bucket_size;
        }
        for (const auto &item : *src) {
            const size_t bucket = static_cast<size_t>((item.first >> shift) & RADIX_MASK);
            (*dst)[offsets[bucket]++] = item;
        }
        std::swap(src, dst);
    }
    if (src != &items) {
        items.swap(*src);
    }
}

void appendStageOps(StageOpsPack &dst,
                    const tigerlib::StageEdgeCollectResult &src) {
    if (src.ops.empty()) {
        return;
    }
    const uint32_t base = static_cast<uint32_t>(dst.candidate_edges.size());
    dst.candidate_edges.insert(dst.candidate_edges.end(), src.candidate_edges.begin(),
                               src.candidate_edges.end());
    for (const auto &op : src.ops) {
        tigerlib::StageEdgeOp shifted;
        shifted.begin = base + op.begin;
        shifted.query_id = op.query_id;
        shifted.gt_miss = op.gt_miss;
        dst.ops.push_back(shifted);
    }
}

void appendStageOps(StageOpsPack &dst, const StageOpsPack &src) {
    if (src.ops.empty()) {
        return;
    }
    const uint32_t base = static_cast<uint32_t>(dst.candidate_edges.size());
    dst.candidate_edges.insert(dst.candidate_edges.end(), src.candidate_edges.begin(),
                               src.candidate_edges.end());
    for (const auto &op : src.ops) {
        tigerlib::StageEdgeOp shifted;
        shifted.begin = base + op.begin;
        shifted.query_id = op.query_id;
        shifted.gt_miss = op.gt_miss;
        dst.ops.push_back(shifted);
    }
}

inline void addDirectedStageOp(HNSW_NGFix<float> &index, const IndexHeader &index_header,
                               const FlatEdgeMissCounts &edge_miss_counts,
                               const StageOpsPack &all_ops,
                               const tigerlib::StageEdgeOp &op,
                               uint32_t current_batch, EdgeLifecycleMap &edge_lifecycle,
                               size_t &local_added) {
    if (op.begin >= all_ops.candidate_edges.size())
        return;
    const uint64_t edge = all_ops.candidate_edges[op.begin];
    const id_t from = tigerlib::decodeEdgeFrom(edge);
    const id_t to = tigerlib::decodeEdgeTo(edge);
    const uint16_t score = edge_miss_counts.value(edge);
    ++counts0916.attempts;
    const AddEdgeAttemptResult attempt =
        tryAddDirectedEdgeSerial(index, index_header, edge_lifecycle, from, to, score);
    if (attempt.outcome != AddEdgeOutcome::kSuccess) {
        if (attempt.outcome == AddEdgeOutcome::kDuplicate)
            ++counts0916.duplicates;
        else if (attempt.outcome == AddEdgeOutcome::kRejected)
            ++counts0916.rejected;
        else
            ++counts0916.invalid;
        return;
    }
    ++local_added;
    EdgeLifecycleState state;
    state.add_batch = static_cast<uint8_t>(current_batch);
    state.last_visit_batch = static_cast<uint8_t>(current_batch);
    edge_lifecycle[edge] = state;
    if (attempt.has_evicted) {
        ++counts0916.evictions;
        edge_lifecycle.erase(attempt.evicted_edge);
    }
}

inline ExistingNeighborKind classifyDirectedNeighborNoUpdate(HNSW_NGFix<float> &index,
                                                             uint64_t enc) {
    const id_t from = tigerlib::decodeEdgeFrom(enc);
    const id_t to = tigerlib::decodeEdgeTo(enc);
    if (from >= index.n || to >= index.n || from == to) {
        return ExistingNeighborKind::kNone;
    }
    return index.Graph[from].update_repair_neighbor_score(to, 0);
}

// Replay supplies admission order and rehit counts for each historical query.
void collectReplayEvidence(HNSW_NGFix<float> &index, const Config &config, uint32_t query_id,
                           const std::vector<id_t> &top_gt_ids,
                           const tigerlib::GTVisitRun &replay_run,
                           tigerlib::StageEdgeCollectResult &gt_ops,
                           tigerlib::GTEnhanceCollectScratch &scratch,
                           std::vector<std::pair<uint64_t, uint32_t>> &existing_gt_counts,
                           StageOpsPack &local_ops) {
    for (const auto &edge_count : replay_run.existing_ngfix_edge_gt_counts) {
        existing_gt_counts.push_back({edge_count.edge, edge_count.cnt_gt});
    }

    tigerlib::collectLinkProposals(index, top_gt_ids, replay_run.gt_vis, config.delta_t,
                                   gt_ops, scratch);
    for (auto &op : gt_ops.ops) {
        op.query_id = query_id;
    }
    appendStageOps(local_ops, gt_ops);
}

struct AggregatedBatchOps {
    StageOpsPack all_ops;
    std::vector<std::pair<uint64_t, size_t>> primary_with_index;
};

AggregatedBatchOps aggregateBatchOperations(
    HNSW_NGFix<float> &index, const Config &config, size_t thread_count, uint32_t current_batch,
    FlatEdgeMissCounts &edge_miss_counts, EdgeLifecycleMap &edge_lifecycle,
    std::vector<StageOpsPack> &thread_stage_ops,
    std::vector<std::vector<std::pair<uint64_t, uint32_t>>> &thread_existing_ngfix_gt_counts) {
    AggregatedBatchOps result;
    size_t merged_op_count = 0;
    size_t merged_edge_count = 0;
    for (const auto &pack : thread_stage_ops) {
        merged_op_count += pack.ops.size();
        merged_edge_count += pack.candidate_edges.size();
    }
    result.all_ops.ops.reserve(merged_op_count);
    result.all_ops.candidate_edges.reserve(merged_edge_count);
    for (const auto &pack : thread_stage_ops) {
        appendStageOps(result.all_ops, pack);
    }
    thread_stage_ops.clear();
    thread_stage_ops.shrink_to_fit();

    {
        std::vector<std::vector<EdgeMissShardBucket>> partitions(
            thread_count, std::vector<EdgeMissShardBucket>(FlatEdgeMissCounts::SHARD_COUNT));
        const size_t expected_per_bucket =
            result.all_ops.candidate_edges.size() /
                std::max<size_t>(1, thread_count * FlatEdgeMissCounts::SHARD_COUNT) +
            32;
        for (auto &worker : partitions) {
            for (auto &bucket : worker) {
                bucket.edges.reserve(expected_per_bucket);
                bucket.increments.reserve(expected_per_bucket);
            }
        }
#pragma omp parallel num_threads(static_cast <int>(thread_count))
        {
            const size_t tid = static_cast<size_t>(omp_get_thread_num());
            auto &local = partitions[tid];
#pragma omp for schedule(static)
            for (long long raw_op = 0; raw_op < static_cast<long long>(result.all_ops.ops.size());
                 ++raw_op) {
                const auto &op = result.all_ops.ops[static_cast<size_t>(raw_op)];
                if (op.gt_miss == 0 || op.begin >= result.all_ops.candidate_edges.size()) {
                    continue;
                }
                const uint64_t enc = result.all_ops.candidate_edges[op.begin];
                auto &bucket = local[FlatEdgeMissCounts::shardForKey(enc)];
                bucket.edges.push_back(enc);
                bucket.increments.push_back(static_cast<uint16_t>(op.gt_miss));
            }
        }
#pragma omp parallel for schedule(dynamic, 1) num_threads(static_cast <int>(thread_count))
        for (long long raw_shard = 0;
             raw_shard < static_cast<long long>(FlatEdgeMissCounts::SHARD_COUNT); ++raw_shard) {
            const size_t shard = static_cast<size_t>(raw_shard);
            for (size_t worker = 0; worker < partitions.size(); ++worker) {
                const auto &bucket = partitions[worker][shard];
                for (size_t i = 0; i < bucket.edges.size(); ++i) {
                    edge_miss_counts.addSaturatedExclusiveShard(shard, bucket.edges[i],
                                                                bucket.increments[i]);
                }
            }
        }
        edge_miss_counts.recountSizeAfterExclusiveShardUpdates();
    }

    size_t raw_existing_hit_count = 0;
    for (const auto &local_counts : thread_existing_ngfix_gt_counts) {
        raw_existing_hit_count += local_counts.size();
    }
    std::vector<std::pair<uint64_t, uint32_t>> raw_existing_hits;
    raw_existing_hits.reserve(raw_existing_hit_count);
    for (const auto &local_counts : thread_existing_ngfix_gt_counts) {
        raw_existing_hits.insert(raw_existing_hits.end(), local_counts.begin(), local_counts.end());
    }
    thread_existing_ngfix_gt_counts.clear();
    thread_existing_ngfix_gt_counts.shrink_to_fit();
    radixSortByPrimaryEdge(raw_existing_hits);
    std::vector<std::pair<uint64_t, uint64_t>> batch_existing_ngfix_gt_counts;
    batch_existing_ngfix_gt_counts.reserve(raw_existing_hits.size());
    for (const auto &item : raw_existing_hits) {
        if (batch_existing_ngfix_gt_counts.empty() ||
            batch_existing_ngfix_gt_counts.back().first != item.first) {
            batch_existing_ngfix_gt_counts.push_back({item.first, item.second});
        } else {
            addSaturated(batch_existing_ngfix_gt_counts.back().second, item.second);
        }
    }
    raw_existing_hits.clear();
    raw_existing_hits.shrink_to_fit();
    applyRehitUpdatesParallel(index, batch_existing_ngfix_gt_counts, edge_lifecycle,
                              current_batch, thread_count);

    result.primary_with_index.reserve(result.all_ops.ops.size());
    for (size_t i = 0; i < result.all_ops.ops.size(); ++i) {
        const auto &op = result.all_ops.ops[i];
        if (op.begin >= result.all_ops.candidate_edges.size()) {
            continue;
        }
        result.primary_with_index.push_back({result.all_ops.candidate_edges[op.begin], i});
    }
    auto same_primary_less = [&](const auto &a, const auto &b) {
        const auto &op_a = result.all_ops.ops[a.second];
        const auto &op_b = result.all_ops.ops[b.second];
        if (op_a.query_id != op_b.query_id) {
            return op_a.query_id < op_b.query_id;
        }
        if (op_a.gt_miss != op_b.gt_miss) {
            return op_a.gt_miss < op_b.gt_miss;
        }
        return false;
    };
    radixSortByPrimaryEdge(result.primary_with_index);
    for (size_t group_begin = 0; group_begin < result.primary_with_index.size();) {
        size_t group_end = group_begin + 1;
        while (group_end < result.primary_with_index.size() &&
               result.primary_with_index[group_end].first ==
                   result.primary_with_index[group_begin].first) {
            ++group_end;
        }
        if (group_end - group_begin > 1) {
            std::sort(result.primary_with_index.begin() + group_begin,
                      result.primary_with_index.begin() + group_end, same_primary_less);
        }
        group_begin = group_end;
    }
    return result;
}

size_t commitBatchDeterministically(HNSW_NGFix<float> &index, const IndexHeader &index_header,
                                    uint32_t current_batch,
                                    const FlatEdgeMissCounts &edge_miss_counts,
                                    EdgeLifecycleMap &edge_lifecycle,
                                    const AggregatedBatchOps &batch) {
    size_t added = 0;
    for (size_t group_begin = 0; group_begin < batch.primary_with_index.size();) {
        size_t group_end = group_begin + 1;
        while (group_end < batch.primary_with_index.size() &&
               batch.primary_with_index[group_end].first ==
                   batch.primary_with_index[group_begin].first) {
            ++group_end;
        }
        ExistingNeighborKind proven_origin = ExistingNeighborKind::kNone;
        for (size_t pos = group_begin; pos < group_end; ++pos) {
            const size_t op_idx = batch.primary_with_index[pos].second;
            const auto &op = batch.all_ops.ops[op_idx];
            if (proven_origin != ExistingNeighborKind::kNone) {
                continue;
            }
            addDirectedStageOp(index, index_header, edge_miss_counts, batch.all_ops, op,
                               current_batch, edge_lifecycle, added);
            if (group_end - group_begin > 1) {
                proven_origin = classifyDirectedNeighborNoUpdate(
                    index, batch.primary_with_index[group_begin].first);
            }
        }
        group_begin = group_end;
    }
    return added;
}

} // namespace

int main(int argc, char **argv) {
    try {
        const auto pipeline_begin = std::chrono::steady_clock::now();
        Config config = parseArgs(argc, argv);
        const Metric metric = parseMetric(config.metric_str);
        const IndexHeader index_header = readIndexHeader(config.base_graph_path);
        if (index_header.mex == 0) {
            throw std::runtime_error("Invalid MEX=0 in index header.");
        }
        if (config.delta_t == std::numeric_limits<size_t>::max()) {
            config.delta_t = index_header.m;
        }

        tigerlib::BinaryMatrixReader<float> query_reader_head(config.train_query_path);
        tigerlib::BinaryMatrixReader<int> gt_reader_head(config.train_gt_path);
        const auto query_header = query_reader_head.header();
        const auto gt_header = gt_reader_head.header();
        if (query_header.rows != gt_header.rows) {
            throw std::runtime_error("train_query and train_gt row counts do not match.");
        }
        if (config.gt_topk > gt_header.cols) {
            throw std::runtime_error("gt_topk exceeds GT width.");
        }

        HNSW_NGFix<float> index(metric, config.base_graph_path);
        if (index.n == 0) {
            throw std::runtime_error("Base index is empty.");
        }
        if (index.dim != query_header.cols) {
            throw std::runtime_error("Index dimension does not match training query dimension.");
        }
        if (index.countDeletedElements() != 0) {
            throw std::runtime_error(
                "Alive-only exact build search requires zero deleted base nodes.");
        }

        const size_t thread_count = std::max<size_t>(1, config.threads);
        const uint32_t train_query_count = static_cast<uint32_t>(
            config.max_queries == 0 ? query_header.rows
                                    : std::min<size_t>(config.max_queries, query_header.rows));
        const size_t batch_count =
            (static_cast<size_t>(train_query_count) + config.batch_size - 1) / config.batch_size;
        const size_t max_exact_batch_count =
            static_cast<size_t>(std::numeric_limits<uint8_t>::max()) + 1;
        if (batch_count > max_exact_batch_count) {
            throw std::runtime_error("Too many mini-batches for exact recency metadata");
        }
        omp_set_num_threads(static_cast<int>(thread_count));
        index.visited_list_pool_.reset(
            new VisitedListPool(static_cast<int>(thread_count), index.max_elements));
        const auto compute_begin = std::chrono::steady_clock::now();
        std::cout << "train_query_path: " << config.train_query_path << std::endl;
        std::cout << "train_gt_path: " << config.train_gt_path << std::endl;
        std::cout << "base_graph_path: " << config.base_graph_path << std::endl;
        std::cout << "result_index_path: " << config.result_index_path << std::endl;
        std::cout << "train_queries: " << train_query_count << " (available=" << query_header.rows
                  << ")" << std::endl;
        std::cout << "train_gt_dim: " << gt_header.cols << std::endl;
        std::cout << "Replay entry point: " << index.entry_point << std::endl;
        std::cout << "threads: " << thread_count << std::endl;
        std::cout << "batch_size: " << config.batch_size << std::endl;
        std::cout << "gt_topk: " << config.gt_topk << std::endl;
        std::cout << "ef_high: " << config.ef_high << std::endl;
        std::cout << "k (search result width): " << config.k << std::endl;
        std::cout << "delta_t: " << config.delta_t << std::endl;
        std::cout << "existing_edge_hit_reduce: thread_local_then_reserved_batch_map" << std::endl;
        std::cout << "existing_edge_score_update_locking: "
                     "post_collect_single_thread_lock_free"
                  << std::endl;
        std::cout << "duplicate_lookup: classified_repair_bottom_avx512" << std::endl;
        std::cout << "method: TIGER query-guided graph repair" << std::endl;
        std::cout << "exact_distance_cache_multiplier: " << 2 << std::endl;
        std::cout << "exact_distance_cache_layout: "
                  << (4 == 1 ? "direct_mapped" : "set_associative") << std::endl;
        std::cout << "exact_distance_cache_ways: " << 4 << std::endl;

        size_t total_queries = 0;
        size_t total_escape_edges_added = 0;
        FlatEdgeMissCounts edge_miss_counts;
        size_t same_pass_edge_miss_reserve = EDGE_MISS_RESERVE;
        const size_t edge_miss_reserve = same_pass_edge_miss_reserve;
        const size_t edge_lifecycle_reserve = EDGE_LIFECYCLE_RESERVE;
        edge_miss_counts.reserve(edge_miss_reserve);
        std::pmr::monotonic_buffer_resource edge_lifecycle_memory;
        EdgeLifecycleMap edge_lifecycle{&edge_lifecycle_memory};
        edge_lifecycle.max_load_factor(LARGE_MAP_MAX_LOAD_FACTOR);
        edge_lifecycle.reserve(edge_lifecycle_reserve);
        std::cout << "exact_build_reserve_edge_miss: " << edge_miss_reserve << std::endl;
        std::cout << "exact_build_reserve_edge_lifecycle: " << edge_lifecycle_reserve << std::endl;
        std::vector<tigerlib::QueryDistanceCache<float>>
            worker_distance_caches(thread_count);
#pragma omp parallel for schedule(static)
        for (long long worker = 0; worker < static_cast<long long>(thread_count); ++worker) {
            const size_t distance_cache_base =
                config.ef_high * 64 + 1 + config.gt_topk;
            worker_distance_caches[static_cast<size_t>(worker)].reserve(distance_cache_base *
                                                                        static_cast<size_t>(2));
        }

        for (uint32_t batch_begin = 0; batch_begin < train_query_count;
             batch_begin += static_cast<uint32_t>(config.batch_size)) {
            {
                const uint32_t current_batch =
                    batch_begin / static_cast<uint32_t>(config.batch_size);
                const uint32_t batch_end = std::min<uint32_t>(
                    train_query_count, batch_begin + static_cast<uint32_t>(config.batch_size));
                const size_t batch_query_count = static_cast<size_t>(batch_end - batch_begin);

                std::vector<StageOpsPack> thread_stage_ops(thread_count);
                std::vector<std::vector<std::pair<uint64_t, uint32_t>>>
                    thread_existing_ngfix_gt_counts(thread_count);

#pragma omp parallel
                {
                    const int tid = omp_get_thread_num();
                    tigerlib::BinaryMatrixReader<float> query_reader(config.train_query_path);
                    tigerlib::BinaryMatrixReader<int> gt_reader(config.train_gt_path);
                    std::vector<float> query_buffer(query_header.cols);
                    std::vector<int> gt_buffer(gt_header.cols);
                    std::vector<id_t> top_gt_ids(config.gt_topk);
                    tigerlib::PreparedGTPositions
                        prepared_gt_positions;
                    auto &trace_distance_cache = worker_distance_caches[static_cast<size_t>(tid)];
                    tigerlib::GTVisitRun replay_run;
                    tigerlib::Search_QuadHeap base_search_queue(
                        static_cast<uint32_t>(std::max(config.k, config.ef_high)),
                        index.visited_list_pool_);
                    tigerlib::StageEdgeCollectResult gt_ops;
                    tigerlib::GTEnhanceCollectScratch
                        temporal_collect_scratch;
                    auto &local_ops = thread_stage_ops[static_cast<size_t>(tid)];
                    auto &local_existing_gt_counts =
                        thread_existing_ngfix_gt_counts[static_cast<size_t>(tid)];
                    const size_t expected_thread_queries =
                        (batch_query_count + thread_count - 1) / thread_count;
                    const size_t expected_ops_per_query = config.gt_topk;
                    local_ops.ops.reserve(expected_thread_queries * expected_ops_per_query + 1024);
                    local_ops.candidate_edges.reserve(
                        expected_thread_queries * expected_ops_per_query + 2048);
                    local_existing_gt_counts.reserve(expected_thread_queries * 40 + 1024);

#pragma omp for schedule(dynamic, 256)
                    for (long long order_pos = 0;
                         order_pos < static_cast<long long>(batch_query_count); ++order_pos) {
                        const uint32_t query_id =
                            batch_begin + static_cast<uint32_t>(order_pos);
                        query_reader.readRow(query_id, query_buffer.data());
                        gt_reader.readRow(query_id, gt_buffer.data());
                        for (size_t i = 0; i < config.gt_topk; ++i) {
                            top_gt_ids[i] = static_cast<id_t>(gt_buffer[i]);
                        }
                        prepared_gt_positions.reset(top_gt_ids);
                        const auto *prepared_gt_ptr = &prepared_gt_positions;
                        trace_distance_cache.beginQuery();
                        auto *trace_distance_cache_ptr = &trace_distance_cache;

                        size_t ndc_high = 0;
                        tigerlib::replaySearch(index, query_buffer.data(), config.k, config.ef_high,
                                               top_gt_ids, ndc_high, prepared_gt_ptr,
                                               trace_distance_cache_ptr, replay_run,
                                               &base_search_queue);
                        collectReplayEvidence(index, config, query_id, top_gt_ids, replay_run, gt_ops,
                                              temporal_collect_scratch, local_existing_gt_counts,
                                              local_ops);
                    }
                    base_search_queue.releaseVisitedList();
                }

                AggregatedBatchOps aggregated = aggregateBatchOperations(
                    index, config, thread_count, current_batch, edge_miss_counts, edge_lifecycle,
                    thread_stage_ops, thread_existing_ngfix_gt_counts);
                counts0916.candidates += aggregated.all_ops.candidate_edges.size();
                const size_t batch_escape_edges_added =
                    commitBatchDeterministically(index, index_header, current_batch,
                                                 edge_miss_counts, edge_lifecycle, aggregated);
                total_queries += batch_query_count;
                total_escape_edges_added += batch_escape_edges_added;
                std::cout << "[Batch] " << batch_begin << ":" << batch_end
                          << ", edges_added=" << batch_escape_edges_added
                          << ", total_edges_added=" << total_escape_edges_added << std::endl;
            }
        }

        std::filesystem::path out_path(config.result_index_path);
        if (!out_path.parent_path().empty()) {
            std::filesystem::create_directories(out_path.parent_path());
        }
        const auto store_begin = std::chrono::steady_clock::now();
        index.StoreIndex(config.result_index_path);
        const auto pipeline_end = std::chrono::steady_clock::now();
        std::cout << "[IndexTiming] input_load_ms="
                  << index_storage::ms(pipeline_begin, compute_begin)
                  << " construct_ms=" << index_storage::ms(compute_begin, store_begin)
                  << " store_ms=" << index_storage::ms(store_begin, pipeline_end)
                  << " pipeline_ms=" << index_storage::ms(pipeline_begin, pipeline_end)
                  << std::endl;
        std::cout << "[0916Counts] candidates=" << counts0916.candidates
                  << ", attempts=" << counts0916.attempts << ", duplicate=" << counts0916.duplicates
                  << ", rejected=" << counts0916.rejected << ", invalid=" << counts0916.invalid
                  << ", evictions=" << counts0916.evictions << std::endl;

        std::cout << "[Done] total_queries=" << total_queries
                  << ", edges_added=" << total_escape_edges_added << std::endl;
        std::cout.flush();
        std::cerr.flush();
        std::_Exit(EXIT_SUCCESS);
    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
