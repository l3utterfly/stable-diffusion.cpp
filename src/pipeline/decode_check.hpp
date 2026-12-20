#ifndef __SD_PIPELINE_DECODE_CHECK_HPP__
#define __SD_PIPELINE_DECODE_CHECK_HPP__

// nightmare (dit/159): a VAE decode on the NPU came out as static about twice in fifty (Krea 2, 1024x1024, 2026-12-19; GitHub #202 shows
// the same in rectangles). Static is not a picture: nearly every value is clipped to 0 or 1 AND neighbours jump at random. A cell counts
// when both hold; flat white, black, text and grain have one of the two at most.

#include <cmath>
#include <cstddef>
#include <cstdint>

// planes of [W x H] floats in 0..1, one after the other; returns how many 16x16 cells of all planes are static
static inline size_t nm_static_cells(const float* f, int64_t W, int64_t H, int64_t planes) {
    const int64_t cell = 16;
    if (!f || W < cell || H < cell || planes <= 0 || W > INT64_MAX / H / planes) return 0;
    size_t found       = 0;
    for (int64_t p = 0; p < planes; ++p) {
        const float* plane = f + p * W * H;
        for (int64_t y0 = 0; y0 + cell <= H; y0 += cell) {
            for (int64_t x0 = 0; x0 + cell <= W; x0 += cell) {
                int clipped = 0, invalid = 0;
                float jump  = 0;
                for (int64_t y = y0; y < y0 + cell; ++y) {
                    const float* row = plane + y * W + x0;
                    for (int64_t x = 0; x < cell; ++x) {
                        invalid += !std::isfinite(row[x]);
                        clipped += !(row[x] > 0.f && row[x] < 1.f);
                        if (x > 0) {
                            jump += std::fabs(row[x] - row[x - 1]);
                        }
                    }
                }
                found += invalid > 0 || (clipped * 100 > 85 * cell * cell && jump > 0.25f * cell * (cell - 1));
            }
        }
    }
    return found;
}

static const size_t NM_STATIC_CELLS = 12;  // over the three colour planes: 4 cells of a picture

#endif
