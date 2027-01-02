#pragma once
#include <cstdlib>

namespace iw {
// Sample RGB24 on a bounded grid. Require broad pixel changes and a shift
// in the color distribution, so moving texture alone doesn't trigger a cut.
inline bool scene_cut(const unsigned char *a, const unsigned char *b, int width, int height) {
    constexpr int cols = 128, rows = 72, samples = cols * rows;
    int global[512] = {};
    int changed = 0, error = 0, regional = 0;
    for (int ty = 0; ty < rows; ty += 24) {
        for (int tx = 0; tx < cols; tx += 32) {
            int local[512] = {};
            for (int y = ty; y < ty + 24; ++y) {
                int row = (2 * y + 1) * height / (2 * rows) * width;
                for (int x = tx; x < tx + 32; ++x) {
                    int i = 3 * (row + (2 * x + 1) * width / (2 * cols));
                    auto bin = [](const unsigned char *p) {
                        return (p[0] >> 5) * 64 + (p[1] >> 5) * 8 + (p[2] >> 5);
                    };
                    ++local[bin(a + i)];
                    --local[bin(b + i)];
                    int delta = std::abs(a[i] - b[i]) + std::abs(a[i+1] - b[i+1]) +
                                std::abs(a[i+2] - b[i+2]);
                    error += delta;
                    changed += delta >= 3 * 32;
                }
            }
            for (int i = 0; i < 512; ++i) {
                global[i] += local[i];
                regional += std::abs(local[i]);
            }
        }
    }
    int distance = 0;
    for (int v : global)
        distance += std::abs(v);
    // Histogram L1 distances range from zero to twice the sample count.
    // Regional disagreement also catches edits with similar overall colors.
    return changed >= samples * 0.45 && error >= samples * 3 * 40 &&
           (distance >= 2 * samples * 0.32 || regional >= 2 * samples * 0.65);
}
} // namespace iw
