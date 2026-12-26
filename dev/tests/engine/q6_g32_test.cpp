#include "TestChecks.hpp"
#include "model/NemoChonk.hpp"
#include "ops/Q6G32.hpp"

#include <array>
#include <bit>
#include <iostream>
#include <random>

namespace {

using namespace splash;
using namespace splash::ops::q6g32;
using splash::test::require;

// Read exactly the words a Metal lane sees, including the boundary between
// half-blocks. A field spilling across bytes corrupts the adjacent lane.
std::array<int8_t, 16> decode(const uint8_t *data, size_t groups, size_t chunk) {
  uint32_t a, b, c;
  std::memcpy(&a, data + chunk * 8, 4);
  std::memcpy(&b, data + chunk * 8 + 4, 4);
  std::memcpy(&c, data + groups * 16 + chunk * 4, 4);
  constexpr uint32_t hi = 0xfcfcfcfcu, lo = 0x03030303u;
  return std::bit_cast<std::array<int8_t, 16>>(std::array{
      a & hi, b & hi, c & hi, ((a & lo) << 2) | ((b & lo) << 4) | ((c & lo) << 6)});
}

void check(std::span<const uint16_t> input) {
  const size_t groups = input.size() / 32;
  require(bytes(groups) == 26 * groups && codeBytes(groups) == 24 * groups, "incorrect plane sizes");
  constexpr size_t pad = 16;
  std::vector<uint8_t> image(bytes(groups) + 2 * pad, 0xa5);
  uint8_t *data = image.data() + pad;
  // Fill pieces out of order like the loader's workers. Each piece uses
  // its local source pointer and the entire destination's plane offsets.
  for (size_t end = groups; end;) {
    const size_t count = std::min(end, size_t{13});
    end -= count;
    pack(data, groups, end, input.data() + 32 * end, count);
  }
  for (size_t i = 0; i < pad; ++i)
    require(image[i] == 0xa5 && data[bytes(groups) + i] == 0xa5, "write outside Q6 image");

  for (size_t g = 0; g < groups; ++g) {
    const auto block = input.subspan(32 * g, 32);
    double peak = 0;
    for (const auto bits : block) {
      const double v = widenBfloat16(bits);
      peak = std::max(peak, v >= 0 ? v / 31 : -v / 32);
    }
    _Float16 stored;
    std::memcpy(&stored, data + 24 * groups + 2 * g, 2);
    require(stored == static_cast<_Float16>(std::min(peak, 65504.0)), "wrong asymmetric FP16 scale");
    for (size_t h = 0; h < 2; ++h) {
      const auto q = decode(data, groups, 2 * g + h);
      for (size_t i = 0; i < q.size(); ++i) {
        const double v = widenBfloat16(block[16 * h + i]);
        const int expected = stored ? int(std::clamp(std::round(v / double(stored)), -32.0, 31.0)) : 0;
        require(q[i] == 4 * expected, "packed code differs from the independently rounded BF16 value");
        require(float(q[i]) * (float(stored) * 0.25f) == expected * float(stored), "incorrect scale fold");
      }
    }
  }
}

void roundTrip() {
  // Every signed code in every byte position at an exact dyadic scale.
  // Pin both asymmetric endpoints in different lanes from the tested one.
  std::vector<uint16_t> input;
  for (int q = -32; q <= 31; ++q) {
    for (int lane = 0; lane < 32; ++lane) {
      for (int i = 0; i < 32; ++i) {
        const int code = i == lane ? q : i == (lane + 1) % 32 ? -32 : i == (lane + 2) % 32 ? 31 : (i * 37) % 64 - 32;
        input.push_back(roundBfloat16(float(code) / 256));
      }
    }
  }
  check(input);

  // Padding, signed half ties, FP16 underflow/subnormals, and saturation.
  // 65 / (130 / 31) is 15.5 but rounds to code 15 after rounding the scale.
  input.clear();
  for (float peak : {0.0f, 130.0f, 31.0f, -32.0f, 0x1p-22f, -0x1p-19f, 0x1p22f}) {
    for (int i = 0; i < 32; ++i) input.push_back(roundBfloat16(i ? (i % 2 ? 0.5f : -0.5f) * peak : peak));
  }
  std::mt19937 random(619);
  for (int g = 0; g < 4096; ++g) {
    const int exponent = int(random() % 36) - 30;
    for (int i = 0; i < 32; ++i)
      input.push_back(roundBfloat16(std::ldexp(float(int(random() % 8193) - 4096), exponent)));
  }
  check(input);
}

void sizing() {
  using model::NemoChonk;
  using model::NemoTrunk;
  const auto plan = [](NemoTrunk trunk, bool nativeQ8 = false) {
    return NemoChonk::nonExpertBytes(4096, 1, {.trunk = trunk, .hasNativeQ8 = nativeQ8});
  };
  const auto q8 = plan(NemoTrunk::Q8);
  require(plan(NemoTrunk::Bf16) - q8 == (11520ull - 6272ull) << 20, "unexpected Q8 savings");
  constexpr uint64_t groups = 3'315'597'312ull / 32; // Target only, with GDP padding.
  constexpr uint64_t index = 8ull * (256 * 2 + 128 * 5) * 3072 / 32;
  const auto q6 = plan(NemoTrunk::Q6);
  require(q8 - q6 == groups * (34 - 26) - index * (64 - 34), "Q6 target or protected index size mismatch");
  require(plan(NemoTrunk::Q6, true) == q8 + index * (64 - 34), "native Q8 codes were priced as Q6");
}

} // namespace

int main() {
  try {
    roundTrip();
    sizing();
    std::cout << "Q6_G32 planes, codes, scales and target sizing passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
