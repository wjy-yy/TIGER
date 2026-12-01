#include "index_storage.h"
#include <cstddef>
#include <stdexcept>
#include "builder/metric/ip.h"
#include "query_hnsw.h"
#include <omp.h>
#include <iostream>
#include <unordered_map>
int main(int argc, char **argv) {
    const auto pipeline_begin = std::chrono::steady_clock::now();
    std::unordered_map<std::string, std::string> args;
    for (int i = 1; i + 1 < argc; i += 2)
        args[argv[i]] = argv[i + 1];
    const auto input = args.at("--input"), output = args.at("--output");
    const size_t M = std::stoull(args.at("--M")), efC = std::stoull(args.at("--efC"));
    const int threads = std::stoi(args.at("--threads"));
    std::ifstream f(input, std::ios::binary);
    uint32_t n, d;
    f.read((char *)&n, 4);
    f.read((char *)&d, 4);
    std::vector<float> data(size_t(n) * d);
    f.read((char *)data.data(), data.size() * 4);
    if (!f || n < 2 || !d)
        throw std::runtime_error("Bad input fbin");
    const auto compute_begin = std::chrono::steady_clock::now();
    QueryHNSWSpace space(d);
    hnswlib::HierarchicalNSW<float> index(&space, n, M, efC, 20260910);
    std::default_random_engine rng(20260910);
    std::uniform_real_distribution<double> uniform(0., 1.);
    std::vector<int> levels(n);
    for (auto &level : levels)
        level = int(-std::log(uniform(rng)) / std::log(double(M)));
    index.addPoint(data.data(), hnswlib::labeltype(0), levels[0]);
#pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (size_t i = 1; i < n; ++i)
        index.addPoint(data.data() + i * d, hnswlib::labeltype(i), levels[i]);
    const auto store_begin = std::chrono::steady_clock::now();
    index.saveIndex(output);
    const auto pipeline_end = std::chrono::steady_clock::now();
    std::cout << "[IndexTiming] input_load_ms=" << index_storage::ms(pipeline_begin, compute_begin)
              << " construct_ms=" << index_storage::ms(compute_begin, store_begin)
              << " store_ms=" << index_storage::ms(store_begin, pipeline_end)
              << " pipeline_ms=" << index_storage::ms(pipeline_begin, pipeline_end) << std::endl;
    std::cout << "[QUERY_HNSW] nodes=" << n << " dim=" << d << " M=" << M << " efC=" << efC
              << " maxlevel=" << index.maxlevel_ << " threads=" << threads << "\n";
}
