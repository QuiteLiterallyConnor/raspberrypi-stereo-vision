#pragma once
#include <vector>
#include <cstdint>
#include <stdexcept>

class StereoBM {
public:
    struct Settings {
        int maxDisp = 32;      // smaller disparity range = much faster
        int blockSize = 7;     // must be odd, typically 5–11
    };

    StereoBM(int width, int height, const Settings& settings);
    std::vector<uint8_t> compute(const std::vector<uint8_t>& left,
                                 const std::vector<uint8_t>& right);

private:
    int width;
    int height;
    int maxDisp;
    int blockSize;
};
