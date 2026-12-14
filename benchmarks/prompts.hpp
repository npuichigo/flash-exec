#pragma once
#include "flash/engine.hpp"
#include <charconv>
#include <fstream>
#include <sstream>
#include <string_view>

namespace bench {
inline int integer(std::string_view word, int lower = 1) {
    int n;
    auto [end, ec] = std::from_chars(word.begin(), word.end(), n);
    if (ec != std::errc{} || end != word.end() || n < lower)
        throw std::invalid_argument("invalid integer");
    return n;
}

inline std::vector<flash::Tokens> prompts(const char* path, int vocab, int capacity) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open prompts file");
    std::vector<flash::Tokens> rows;
    std::string line;
    while (std::getline(file, line)) {
        auto& ids = rows.emplace_back();
        std::istringstream in(line);
        std::string word;
        while (in >> word) {
            int id = integer(word, 0);
            if (id >= vocab) throw std::invalid_argument("invalid prompt ID");
            if (int(ids.size()) == capacity) throw std::invalid_argument("prompt exceeds context");
            ids.push_back(id);
        }
        if (ids.empty()) throw std::invalid_argument("empty prompt line");
    }
    if (file.bad() || rows.empty()) throw std::runtime_error("cannot read prompts");
    return rows;
}
} // namespace bench
