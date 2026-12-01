#pragma once

#include <vector>
#include <cstring>
#include <string>
#include <fstream>
#include <iostream>

#define LOG

template <typename T> T *LoadData(std::string data_path, size_t &n, size_t &d) {
    std::ifstream fin;
    fin.open(data_path, std::ios::in | std::ios::binary);
    fin.read((char *)&n, 4);
    fin.read((char *)&d, 4);
    T *data = new T[n * d];
    int sz = sizeof(T);
    for (int i = 0; i < n; ++i) {
        fin.read(((char *)data + i * d * sz), d * sz);
    }
    fin.close();

#ifdef LOG
    std::cout << "load data " << data_path << "\n";
    std::cout << "dimension: " << d << "  number: " << n << "\n";
#endif
    return data;
}
