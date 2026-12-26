#pragma once

#include "Bfloat16.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace splash::ops::q6g32 {

// One matrix: two uint2 AB pairs and two uint C words per group in
// separate planes, followed by one FP16 scale per group.
constexpr uint64_t codeBytes(uint64_t groups) { return 24 * groups; }
constexpr uint64_t bytes(uint64_t groups) { return codeBytes(groups) + 2 * groups; }

// first and groups are matrix-wide offsets even when packing one part of
// a concatenated projection or distributing rows across worker threads.
inline void pack(uint8_t *dst, uint64_t groups, uint64_t first, const uint16_t *bf16, uint64_t count) noexcept {
  auto *ab = dst + first * 16;
  auto *c = dst + groups * 16 + first * 8;
  auto *scales = dst + codeBytes(groups) + first * 2;
  for (uint64_t g = 0; g < count; ++g, bf16 += 32) {
    float x[32], low = 0, high = 0;
    for (unsigned i = 0; i < 32; ++i) {
      x[i] = widenBfloat16(bf16[i]);
      low = std::min(low, x[i]);
      high = std::max(high, x[i]);
    }
    const __fp16 scale = static_cast<__fp16>(std::min(std::max(high / 31.0f, -low / 32.0f), 65504.0f));
    std::memcpy(scales + 2 * g, &scale, sizeof(scale));
    uint8_t codes[32]{};
    if (scale > 0) {
      for (unsigned i = 0; i < 32; ++i) {
        const float q = std::clamp(std::round(x[i] / float(scale)), -32.0f, 31.0f);
        codes[i] = static_cast<int>(q) & 63;
      }
    }
    for (unsigned h = 0; h < 32; h += 16, ab += 8, c += 4) {
      for (unsigned i = 0; i < 4; ++i) {
        const unsigned d = codes[h + 12 + i];
        ab[i] = (codes[h + i] << 2) | (d & 3);
        ab[4 + i] = (codes[h + 4 + i] << 2) | ((d >> 2) & 3);
        c[i] = (codes[h + 8 + i] << 2) | (d >> 4);
      }
    }
  }
}

} // namespace splash::ops::q6g32
