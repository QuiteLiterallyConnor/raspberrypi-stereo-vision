#include "StereoBM.h"
#include <algorithm>
#include <immintrin.h>
#include <omp.h>
#include <limits>
#include <cmath>

StereoBM::StereoBM(int width, int height, const Settings& settings)
    : width(width), height(height), maxDisp(settings.maxDisp), blockSize(settings.blockSize) {
    if (blockSize % 2 == 0) {
        throw std::runtime_error("Block size must be odd.");
    }
}

std::vector<uint8_t> StereoBM::compute(const std::vector<uint8_t>& left,
                                       const std::vector<uint8_t>& right) {
    if (left.size() != right.size()) {
        throw std::runtime_error("Input images must be the same size");
    }

    std::vector<uint8_t> disparity(width * height, 0);
    const int halfBlock = blockSize / 2;

    #pragma omp parallel for schedule(dynamic)
    for (int y = halfBlock; y < height - halfBlock; ++y) {
        for (int x = halfBlock; x < width - halfBlock; ++x) {
            int bestDisp = 0;
            int minCost = std::numeric_limits<int>::max();

            for (int d = 0; d < maxDisp; ++d) {
                if (x - d - halfBlock < 0) break;
                int cost = 0;

                for (int ky = -halfBlock; ky <= halfBlock; ++ky) {
                    const uint8_t* L = &left[(y + ky) * width + (x - halfBlock)];
                    const uint8_t* R = &right[(y + ky) * width + (x - d - halfBlock)];

                    int bx = blockSize;
                    __m256i sumVec = _mm256_setzero_si256();

                    // SIMD: process 32 pixels per iteration
                    for (; bx >= 32; bx -= 32, L += 32, R += 32) {
                        __m256i lPix = _mm256_loadu_si256((__m256i*)L);
                        __m256i rPix = _mm256_loadu_si256((__m256i*)R);
                        __m256i diff = _mm256_sad_epu8(lPix, rPix);
                        sumVec = _mm256_add_epi32(sumVec, diff);
                    }

                    // Sum partial results
                    alignas(32) int partial[8];
                    _mm256_store_si256((__m256i*)partial, sumVec);
                    for (int i = 0; i < 8; ++i) cost += partial[i];

                    // Tail loop
                    for (; bx > 0; --bx, ++L, ++R) {
                        cost += std::abs(*L - *R);
                    }
                }

                if (cost < minCost) {
                    minCost = cost;
                    bestDisp = d;
                }
            }

            disparity[y * width + x] = static_cast<uint8_t>(
                std::clamp(bestDisp * (255.0f / maxDisp), 0.0f, 255.0f)
            );
        }
    }

    return disparity;
}
