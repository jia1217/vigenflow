#ifndef READ_DATA_FROM_FILES_HPP
#define READ_DATA_FROM_FILES_HPP

#include <vector>
#include <cstdint>
#include <string>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <type_traits>

inline void read_data_from_files(const char* fname_W, std::vector<uint16_t> &u16_W){
    std::ifstream in_W(fname_W, std::ios::binary|std::ios::ate);
    if(!in_W){
        throw std::runtime_error(std::string("Cannot open ") + fname_W);
    }
    size_t bytes_W = in_W.tellg();
    in_W.seekg(0, std::ios::beg);
    size_t N_W = bytes_W / sizeof(uint16_t);
    u16_W.resize(N_W);
    in_W.read(reinterpret_cast<char*>(u16_W.data()), bytes_W);
    if(!in_W){
        throw std::runtime_error(std::string("Short read from ") + fname_W);
    }
    in_W.close();
}

namespace io {

template<class T>
inline bool load_binary(const std::filesystem::path& file,
                        std::vector<T>& dst,
                        std::size_t expected_elems = 0)
{
    static_assert(std::is_trivially_copyable_v<T>,
                  "T must be trivially copyable");

    std::error_code ec;
    const auto bytes = std::filesystem::file_size(file, ec);
    if (ec) {
        std::cerr << "file_size failed for " << file << ": "
                  << ec.message() << "\n";
        return false;
    }
    if (bytes % sizeof(T) != 0) {
        std::cerr << "Bad element alignment in " << file
                  << " (bytes=" << bytes
                  << ", elem=" << sizeof(T) << ")\n";
        return false;
    }

    std::size_t elems = static_cast<std::size_t>(bytes / sizeof(T));
    if (expected_elems && elems != expected_elems) {
        std::cerr << "Size mismatch for " << file
                  << " (expected " << expected_elems
                  << ", got " << elems << " elements)\n";
        return false;
    }

    dst.resize(expected_elems ? expected_elems : elems);

    std::ifstream in(file, std::ios::binary);
    if (!in) {
        std::cerr << "Cannot open " << file << "\n";
        return false;
    }

    const auto want = static_cast<std::streamsize>(dst.size() * sizeof(T));
    in.read(reinterpret_cast<char*>(dst.data()), want);
    if (!in) {
        std::cerr << "Short read from " << file
                  << " (got " << in.gcount() << " of " << want << " bytes)\n";
        return false;
    }
    return true;
}

inline bool read_data_from_files(const char* fname,
                                 std::vector<uint16_t>& out,
                                 std::size_t expected_elems = 0)
{
    if (!load_binary<uint16_t>(std::filesystem::path(fname), out, expected_elems)) {
        throw std::runtime_error(std::string("Cannot read ") + fname);
    }
    return true;
}

}

#endif
