#include "builder/hnsw_index.h"
#include <fstream>
#include <iostream>
#include <unordered_map>

int main(int argc, char **argv) {
    try {
        std::unordered_map<std::string, std::string> a;
        for (int i = 1; i < argc; i += 2) {
            if (std::string(argv[i]) == "--help") {
                std::cout << "build_bottom --input base.fbin --output bottom.index --M 16 --efC "
                             "500 --MEX 48 --threads 32\n";
                return 0;
            }
            if (i + 1 >= argc)
                throw std::runtime_error("Expected option value");
            std::string key = argv[i];
            if (key != "--input" && key != "--output" && key != "--M" && key != "--efC" &&
                key != "--MEX" && key != "--threads")
                throw std::runtime_error("Unknown option: " + key);
            a[key] = argv[i + 1];
        }
        auto value = [&](const char *k, int def) { return a.count(k) ? std::stoi(a.at(k)) : def; };
        int M = value("--M", 16), C = value("--efC", 500), mex = value("--MEX", 48),
            threads = value("--threads", 32);
        if (M != 16 || mex != 48 || C < 16 || threads < 1)
            throw std::runtime_error("Require M16, MEX48, efC>=16, threads>=1");
        auto begin = std::chrono::steady_clock::now();
        std::ifstream f(a.at("--input"), std::ios::binary | std::ios::ate);
        uint32_t n = 0, d = 0;
        auto bytes = f.tellg();
        f.seekg(0);
        f.read(reinterpret_cast<char *>(&n), 4);
        f.read(reinterpret_cast<char *>(&d), 4);
        if (!f || !n || !d || d % 4 || uint64_t(bytes) != 8 + uint64_t(n) * d * 4)
            throw std::runtime_error("Invalid fbin (dimension must be a multiple of 4)");
        std::vector<float> data(size_t(n) * d);
        f.read(reinterpret_cast<char *>(data.data()), data.size() * 4);
        if (!f)
            throw std::runtime_error("Truncated fbin");
        for (float x : data)
            if (!std::isfinite(x))
                throw std::runtime_error("Non-finite vector");
        auto compute = std::chrono::steady_clock::now();
        tigerlib::HNSW_NGFix<float> index(tigerlib::IP_float, d, n, M, mex);
        index.InsertPoint(0, C, data.data());
#pragma omp parallel for schedule(dynamic) num_threads(threads)
        for (size_t i = 1; i < n; ++i)
            index.InsertPoint(i, C, data.data() + i * d);
        auto save = std::chrono::steady_clock::now();
        index.StoreIndexNative(a.at("--output"));
        auto end = std::chrono::steady_clock::now();
        std::cout << "[IndexTiming] input_load_ms=" << index_storage::ms(begin, compute)
                  << " construct_ms=" << index_storage::ms(compute, save)
                  << " store_ms=" << index_storage::ms(save, end)
                  << " pipeline_ms=" << index_storage::ms(begin, end) << "\n";
        index.printGraphInfo();
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
