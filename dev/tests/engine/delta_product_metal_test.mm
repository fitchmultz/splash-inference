#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "Bfloat16.hpp"
#include "ops/DeltaProduct.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace splash::ops;
using namespace splash::test;
using splash::roundBfloat16;
using splash::widenBfloat16;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;

struct Fixture {
  MetalBackend &backend;
  std::mt19937 rng{179};
  DeltaProductWeights weights;
  DeltaProductBuffers buffers;
  static constexpr uint32_t rows = 9;

  MetalBuffer values(uint64_t count, float base = 0.0F) {
    auto b = sharedBuffer(backend, count * 2);
    auto *x = static_cast<uint16_t *>(b.contents());
    for (uint64_t i = 0; i < count; ++i) x[i] = roundBfloat16(base + float(int(rng() % 41) - 20) / 32);
    return b;
  }

  explicit Fixture(MetalBackend &device) : backend(device) {
    for (uint32_t i = 0; i < 3; ++i) {
      const auto width = DeltaProduct::widths[i];
      weights.convolution[i] = values(width * GDP_TAPS);
      buffers.projected[i] = values(width * rows);
      buffers.convolved[i] = sharedBuffer(backend, width * rows * 4);
    }
    weights.logA = values(GDP_HEADS);
    weights.bias = values(GDP_HEADS);
    weights.norm = values(GDP_OUTPUT, 1.0F);
    buffers.strength = values(GDP_HEADS * GDP_STEPS * rows);
    buffers.decay = values(GDP_HEADS * rows);
    buffers.gate = values(GDP_OUTPUT * rows);
    buffers.recurrent = sharedBuffer(backend, GDP_OUTPUT * rows * 4);
    buffers.output = sharedBuffer(backend, GDP_OUTPUT * rows * 2);
  }

  DeltaProductState initial(uint32_t slots = 1) {
    DeltaProductState s;
    s.memory = sharedBuffer(backend, slots * DeltaProduct::stateBytes);
    std::memset(s.memory.contents(), 0, s.memory.sizeBytes());
    for (uint32_t i = 0; i < 3; ++i) {
      s.history[i] = sharedBuffer(backend, slots * DeltaProduct::widths[i] * (GDP_TAPS - 1) * 2);
      std::memset(s.history[i].contents(), 0, s.history[i].sizeBytes());
    }
    return s;
  }

  void run(DeltaProductState &state, uint32_t offset, uint32_t count, bool capture = false) {
    auto b = buffers;
    auto part = [&](MetalBuffer &buffer) {
      const uint64_t stride = buffer.sizeBytes() / rows;
      buffer = backend.view(buffer, offset * stride, count * stride);
    };
    for (auto &x : b.projected) part(x);
    part(b.strength);
    part(b.decay);
    part(b.gate);
    part(b.output);
    CommandGraph graph;
    DeltaProduct::add(graph, weights, state, b, count, capture);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }
};

float value(const MetalBuffer &b, uint32_t i) { return widenBfloat16(static_cast<const uint16_t *>(b.contents())[i]); }

// With an identity tap and equal positive columns, every normalized key
// has the same value. Alternating row scales exposes a stale or early sum.
void verifyRowNormalization(Fixture &f) {
  constexpr uint32_t rows = 1024;
  auto state = f.initial();
  auto w = f.weights;
  auto b = f.buffers;
  b.packed = sharedBuffer(f.backend, uint64_t{rows} * GDP_PACKED_WIDTH * 2);
  auto *input = static_cast<uint16_t *>(b.packed.contents());
  for (uint32_t r = 0; r < rows; ++r)
    std::fill_n(input + r * GDP_PACKED_WIDTH, GDP_PACKED_WIDTH, roundBfloat16(r % 2 ? 4.0F : 0.25F));
  for (uint32_t i = 0; i < 3; ++i) {
    const auto width = DeltaProduct::widths[i];
    b.convolved[i] = sharedBuffer(f.backend, uint64_t{rows} * width * 4);
    w.convolution[i] = sharedBuffer(f.backend, width * GDP_TAPS * 2);
    auto *weights = static_cast<uint16_t *>(w.convolution[i].contents());
    for (uint32_t j = 0; j < width * GDP_TAPS; ++j)
      weights[j] = roundBfloat16(j % GDP_TAPS == GDP_TAPS - 1 ? 1.0F : 0.0F);
  }
  b.recurrent = sharedBuffer(f.backend, rows * GDP_OUTPUT * 4);
  b.output = sharedBuffer(f.backend, rows * GDP_OUTPUT * 2);
  for (const auto count : {rows, 8u}) {
    CommandGraph graph;
    if (count == rows) {
      const DeltaConvParams p{count, 0, 0, 1.0F / std::sqrt(float(GDP_KEY)), 1, 0, GDP_PACKED_WIDTH, 0};
      graph.add("delta_conv_qkv",
                {b.packed, state.history[0], state.history[1], state.history[2], w.convolution[0], w.convolution[1],
                 w.convolution[2], b.convolved[0], b.convolved[1], b.convolved[2]},
                p, {GDP_HEADS + 2u * GDP_HEADS * GDP_STEPS, rows / 32u, 1}, {GDP_KEY, 1, 1});
    } else {
      DeltaProduct::add(graph, w, state, b, count);
    }
    static_cast<void>(f.backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *keys = static_cast<const float *>(b.convolved[1].contents());
    const float expected = 1.0F / std::sqrt(float(GDP_KEY));
    for (uint32_t i = 0; i < count * GDP_K; ++i)
      require(std::abs(keys[i] - expected) < 1e-5F, "another row changed key normalization");
  }
}

void verifyPrefill(Fixture &f, uint32_t rows, bool capture) {
  const auto &w = f.weights;
  // A nonzero lane offset and a committed slot exercise both address bases.
  constexpr uint32_t offset = 3, slot = 2;
  const uint32_t snapshots = capture ? rows : 1u;
  auto ref = f.initial(std::max(slot + 1, snapshots)), fused = f.initial(std::max(slot + 1, snapshots));
  auto raw = f.values(uint64_t{offset + rows} * GDP_PACKED_WIDTH);
  auto *in = static_cast<uint16_t *>(raw.contents());
  in[(offset + 1) * GDP_PACKED_WIDTH + GDP_PACKED_DECAY_OFFSET] = roundBfloat16(1000.0F);
  DeltaProductBuffers b;
  b.packed = f.backend.view(raw, uint64_t{offset} * GDP_PACKED_WIDTH * 2, uint64_t{rows} * GDP_PACKED_WIDTH * 2);
  b.recurrent = sharedBuffer(f.backend, uint64_t{rows} * GDP_OUTPUT * 4);
  b.output = sharedBuffer(f.backend, uint64_t{rows} * GDP_OUTPUT * 2);
  auto expected = sharedBuffer(f.backend, b.recurrent.sizeBytes());
  std::array<MetalBuffer, 3> conv;
  for (uint32_t i = 0; i < 3; ++i) {
    const uint32_t width = DeltaProduct::widths[i];
    conv[i] = sharedBuffer(f.backend, uint64_t{rows} * width * 4);
    auto history = f.values((GDP_TAPS - 1) * width);
    for (auto *s : {&ref, &fused}) {
      auto *dst = static_cast<uint8_t *>(s->history[i].contents()) + slot * history.sizeBytes();
      std::memcpy(dst, history.contents(), history.sizeBytes());
    }
  }
  auto *mem = static_cast<float *>(ref.memory.contents()) + slot * GDP_OUTPUT * GDP_KEY;
  for (uint32_t i = 0; i < GDP_OUTPUT * GDP_KEY; ++i) mem[i] = float(int(f.rng() % 41) - 20) / 64;
  std::memcpy(fused.memory.contents(), ref.memory.contents(), ref.memory.sizeBytes());
  DeltaProduct::commit(fused, slot + 1);
  const DeltaConvParams p{rows, 0, 0, 1.0F / std::sqrt(float(GDP_KEY)), snapshots, slot, GDP_PACKED_WIDTH, 0};
  const DeltaScanParams scan{rows, snapshots, slot, GDP_PACKED_WIDTH, GDP_PACKED_BETA_OFFSET, GDP_PACKED_WIDTH,
                             GDP_PACKED_DECAY_OFFSET, GDP_PACKED_WIDTH, GDP_PACKED_GATE_OFFSET};
  CommandGraph graph;
  graph.add("delta_conv_qkv",
            {b.packed, ref.history[0], ref.history[1], ref.history[2], w.convolution[0], w.convolution[1],
             w.convolution[2], conv[0], conv[1], conv[2]},
            p, {GDP_HEADS + 2u * GDP_HEADS * GDP_STEPS, (rows + 31u) / 32u, 1}, {GDP_KEY, 1, 1});
  graph.add("delta_carry_qkv", {b.packed, ref.history[0], ref.history[1], ref.history[2]}, p,
            {(GDP_Q + GDP_K + GDP_V) / 128u, 1, 1}, {128, 1, 1});
  graph.add("delta_product", {conv[0], conv[1], conv[2], b.packed, b.packed, w.logA, w.bias, ref.memory, expected},
            scan, {GDP_HEADS * (GDP_VALUE / 16u), 1, 1}, {128, 1, 1});
  DeltaProduct::add(graph, w, fused, b, rows, capture);
  const auto &dispatches = graph.dispatches();
  require(dispatches.size() == 6 && dispatches[3].pipelineName == "delta_product_a3" &&
              dispatches[3].threadgroups.x == 192 && dispatches[3].threadsPerThreadgroup.x == 128 &&
              dispatches[4].pipelineName == "delta_carry_qkv" && dispatches[5].pipelineName == "delta_gate",
          "packed prefill must scan, publish carry and gate exactly once");
  static_cast<void>(f.backend.submitCommandAsync(graph.dispatches()).wait());
  auto compare = [](const MetalBuffer &a, const MetalBuffer &b, size_t bytes, float tolerance, const char *what) {
    const auto *x = static_cast<const float *>(a.contents()), *y = static_cast<const float *>(b.contents());
    float worst = 0;
    for (size_t i = 0; i < bytes / sizeof(float); ++i) {
      const float error = std::abs(x[i] - y[i]);
      require(std::isfinite(error), "nonfinite A3 result");
      worst = std::max(worst, error);
    }
    if (worst >= tolerance) throw std::runtime_error(std::string(what) + " max error " + std::to_string(worst));
  };
  compare(expected, b.recurrent, expected.sizeBytes(), 1e-6F, "A3 output");
  compare(ref.memory, fused.memory, snapshots * DeltaProduct::stateBytes, 1e-6F, "A3 state");
  constexpr std::array offsets{GDP_PACKED_Q_OFFSET, GDP_PACKED_K_OFFSET, GDP_PACKED_V_OFFSET};
  for (uint32_t i = 0; i < 3; ++i) {
    require(!std::memcmp(ref.history[i].contents(), fused.history[i].contents(), ref.history[i].sizeBytes()),
            "A3 changed carry bytes");
    const auto width = DeltaProduct::widths[i];
    const auto *last = static_cast<const uint16_t *>(fused.history[i].contents()) +
                       (snapshots - 1u) * (GDP_TAPS - 1u) * width;
    for (uint32_t j = 0; j < GDP_TAPS - 1u; ++j) {
      const auto *source = in + (offset + rows - (GDP_TAPS - 1u) + j) * GDP_PACKED_WIDTH + offsets[i];
      require(!std::memcmp(last + j * width, source, width * 2), "A3 carry did not match raw projection");
    }
  }
}

void verify(Fixture &f) {
  auto full = f.initial();
  f.run(full, 0, Fixture::rows);
  const auto &b = f.buffers;
  const auto &w = f.weights;
  const auto *output = static_cast<const uint16_t *>(b.output.contents());
  const std::vector<uint16_t> reference(output, output + GDP_OUTPUT * Fixture::rows);
  // A scalar column of every head, across all three reflections and every token.
  for (uint32_t h = 0; h < GDP_HEADS; ++h) {
    std::array<double, GDP_KEY> memory{};
    const uint32_t col = h * 5 % GDP_VALUE;
    for (uint32_t t = 0; t < Fixture::rows; ++t) {
      const uint32_t r = t * GDP_HEADS + h;
      const double decay = std::exp(-std::exp(double(value(w.logA, h))) *
                                    std::log1p(std::exp(double(value(b.decay, r) + value(w.bias, h)))));
      for (auto &v : memory) v *= decay;
      const auto *keys = static_cast<const float *>(b.convolved[1].contents());
      const auto *values = static_cast<const float *>(b.convolved[2].contents());
      for (uint32_t j = 0; j < GDP_STEPS; ++j) {
        const uint32_t step = r * GDP_STEPS + j;
        const double beta = 1.0 / (1.0 + std::exp(-double(value(b.strength, step))));
        const float *key = keys + step * GDP_KEY;
        double prediction = 0;
        for (uint32_t d = 0; d < GDP_KEY; ++d) prediction += memory[d] * key[d];
        const double update = beta * (values[step * GDP_VALUE + col] - prediction);
        for (uint32_t d = 0; d < GDP_KEY; ++d) memory[d] += key[d] * update;
      }
    }
    const auto *actual = static_cast<const float *>(full.memory.contents()) + (h * GDP_VALUE + col) * GDP_KEY;
    for (uint32_t d = 0; d < GDP_KEY; ++d)
      require(std::abs(actual[d] - memory[d]) < 1e-5, "delta product differs from scalar state");
  }

  auto split = f.initial();
  std::memset(b.output.contents(), 0, b.output.sizeBytes());
  f.run(split, 0, 5);
  f.run(split, 5, 1);
  f.run(split, 6, 3);
  require(std::equal(reference.begin(), reference.end(), output), "chunking changed gated rows");
  require(!std::memcmp(full.memory.contents(), split.memory.contents(), DeltaProduct::stateBytes),
          "chunking changed the recurrent state");
  for (uint32_t i = 0; i < 3; ++i) {
    const auto bytes = split.history[i].sizeBytes();
    const auto *raw = static_cast<const uint8_t *>(b.projected[i].contents());
    require(!std::memcmp(split.history[i].contents(), raw + b.projected[i].sizeBytes() - bytes, bytes),
            "convolution lost the tail");
  }
  for (uint32_t kept = 1; kept <= 4; ++kept) {
    auto speculative = f.initial(4);
    f.run(speculative, 0, 3);
    f.run(speculative, 3, 4, true);
    DeltaProduct::commit(speculative, kept);
    f.run(speculative, 3 + kept, Fixture::rows - 3 - kept);
    require(!std::memcmp(full.memory.contents(), speculative.memory.contents(), DeltaProduct::stateBytes),
            "rejected proposals changed the next recurrent state");
    require(std::equal(reference.begin(), reference.end(), output), "rejected proposals changed the next output");
  }
  // Verify packed GDP input projection layout matches unpacked buffers bit-for-bit.
  {
    auto packedState = f.initial();
    auto packedBuf = sharedBuffer(f.backend, uint64_t{Fixture::rows} * GDP_PACKED_WIDTH * 2);
    std::memset(packedBuf.contents(), 0, packedBuf.sizeBytes());
    auto *dst = static_cast<uint16_t *>(packedBuf.contents());
    auto copyField = [&](const MetalBuffer &srcBuf, uint32_t width, uint32_t offset) {
      const auto *src = static_cast<const uint16_t *>(srcBuf.contents());
      for (uint32_t r = 0; r < Fixture::rows; ++r)
        std::memcpy(dst + uint64_t{r} * GDP_PACKED_WIDTH + offset, src + uint64_t{r} * width, width * 2);
    };
    copyField(b.projected[0], GDP_Q, GDP_PACKED_Q_OFFSET);
    copyField(b.projected[1], GDP_K, GDP_PACKED_K_OFFSET);
    copyField(b.projected[2], GDP_V, GDP_PACKED_V_OFFSET);
    copyField(b.gate, GDP_OUTPUT, GDP_PACKED_GATE_OFFSET);
    copyField(b.strength, GDP_HEADS * GDP_STEPS, GDP_PACKED_BETA_OFFSET);
    copyField(b.decay, GDP_HEADS, GDP_PACKED_DECAY_OFFSET);
    DeltaProductBuffers pb = b;
    pb.packed = packedBuf;
    pb.output = sharedBuffer(f.backend, GDP_OUTPUT * Fixture::rows * 2);
    CommandGraph pg;
    DeltaProduct::add(pg, w, packedState, pb, Fixture::rows);
    static_cast<void>(f.backend.submitCommandAsync(pg.dispatches()).wait());
    const auto *pOut = static_cast<const uint16_t *>(pb.output.contents());
    require(std::equal(reference.begin(), reference.end(), pOut), "packed GDP projection changed output");
    require(!std::memcmp(full.memory.contents(), packedState.memory.contents(), DeltaProduct::stateBytes),
            "packed GDP projection changed state");

    // Verify fused short-batch packed path (delta_conv_carry_qkv + delta_product_gate)
    // across chunking and speculative capture/commit.
    auto runPacked = [&](DeltaProductState &st, uint32_t offset, uint32_t count, bool cap = false) {
      DeltaProductBuffers sub = pb;
      sub.packed = f.backend.view(packedBuf, uint64_t{offset} * GDP_PACKED_WIDTH * 2,
                                  uint64_t{count} * GDP_PACKED_WIDTH * 2);
      sub.output = f.backend.view(pb.output, uint64_t{offset} * GDP_OUTPUT * 2, uint64_t{count} * GDP_OUTPUT * 2);
      CommandGraph g;
      DeltaProduct::add(g, w, st, sub, count, cap);
      static_cast<void>(f.backend.submitCommandAsync(g.dispatches()).wait());
    };
    auto packedSplit = f.initial();
    std::memset(pb.output.contents(), 0, pb.output.sizeBytes());
    runPacked(packedSplit, 0, 4);
    runPacked(packedSplit, 4, 1);
    runPacked(packedSplit, 5, 4);
    require(std::equal(reference.begin(), reference.end(), pOut), "fused packed short-batch changed output");
    require(!std::memcmp(full.memory.contents(), packedSplit.memory.contents(), DeltaProduct::stateBytes),
            "fused packed short-batch changed state");
    for (uint32_t kept = 1; kept <= 4; ++kept) {
      auto ps = f.initial(4);
      std::memset(pb.output.contents(), 0, pb.output.sizeBytes());
      runPacked(ps, 0, 3);
      runPacked(ps, 3, 4, true);
      DeltaProduct::commit(ps, kept);
      runPacked(ps, 3 + kept, Fixture::rows - 3 - kept);
      require(!std::memcmp(full.memory.contents(), ps.memory.contents(), DeltaProduct::stateBytes),
              "fused packed rollback changed state");
      require(std::equal(reference.begin(), reference.end(), pOut), "fused packed rollback changed output");
    }

    // Both subtrees have grandchildren. Row 2 reuses the incoming state
    // slot; its siblings must still see the original carry and their parent.
    {
      constexpr std::array<TreeRow, 8> tree{{
          {1, SPLASH_TREE_ROOT, 0}, {3, 0, 1}, {5, 0, 1}, {11, 1, 2},
          {19, 1, 2}, {37, 2, 2}, {75, 3, 3}, {165, 5, 3},
      }};
      auto branch = f.initial(8), direct = f.initial();
      runPacked(branch, 0, 3, true);
      DeltaProduct::commit(branch, 3);
      auto bb = pb;
      bb.output = sharedBuffer(f.backend, pb.output.sizeBytes());
      for (uint32_t i = 0; i < 3; ++i) bb.convolved[i] = sharedBuffer(f.backend, pb.convolved[i].sizeBytes());
      const std::array<DeltaBatchLane, 2> lanes{{{&direct, 0, 1, false}, {&branch, 1, 8, true, tree}}};
      CommandGraph g;
      DeltaProduct::addBatch(g, w, lanes, bb, Fixture::rows);
      require(g.dispatches().size() == 2 && g.dispatches()[1].pipelineName == "delta_product_gate_batch" &&
                  g.dispatches()[1].threadgroups.x == GDP_HEADS && g.dispatches()[1].threadgroups.y == lanes.size(),
              "tree GDP must scan all chains and branches in one dispatch");
      static_cast<void>(f.backend.submitCommandAsync(g.dispatches()).wait());
      for (uint32_t terminal = 0; terminal < tree.size(); ++terminal) {
        auto ar = f.initial();
        runPacked(ar, 0, 3);
        for (uint32_t r = 0; r <= terminal; ++r)
          if (tree[terminal].ancestors & (1u << r)) runPacked(ar, 1 + r, 1);
        auto equalRow = [](const MetalBuffer &a, uint32_t i, const MetalBuffer &b, uint32_t j, size_t bytes) {
          return !std::memcmp(static_cast<const uint8_t *>(a.contents()) + i * bytes,
                              static_cast<const uint8_t *>(b.contents()) + j * bytes, bytes);
        };
        DeltaProduct::commit(branch, terminal + 1);
        require(branch.slot == terminal && equalRow(branch.memory, branch.slot, ar.memory, 0, DeltaProduct::stateBytes),
                "tree GDP terminal state differs from AR");
        require(equalRow(bb.output, terminal + 1, pb.output, terminal + 1, GDP_OUTPUT * 2),
                "tree GDP gated output differs from AR");
        for (uint32_t i = 0; i < 3; ++i) {
          const uint32_t width = DeltaProduct::widths[i];
          require(equalRow(bb.convolved[i], terminal + 1, pb.convolved[i], 0, width * 4),
                  "tree GDP convolution differs from AR");
          require(equalRow(branch.history[i], branch.slot, ar.history[i], 0, width * (GDP_TAPS - 1) * 2),
                  "tree GDP carry differs from AR");
        }
      }
    }

    // Verify batched multi-lane packed GDP (3 ragged lanes of 1, 4, 4 rows with
    // mixed capture and non-zero read slot) matches single-lane DeltaProduct::add bit-exact.
    {
      constexpr uint32_t laneRows[3] = {1u, 4u, 4u};
      constexpr bool laneCap[3] = {false, true, false};
      std::array<DeltaProductState, 3> refStates = {f.initial(4), f.initial(4), f.initial(4)};
      std::array<DeltaProductState, 3> batchStates = {f.initial(4), f.initial(4), f.initial(4)};
      // Seed lane 1 and lane 2 with prior state (and non-zero read slot on lane 2).
      runPacked(refStates[1], 0, 2);
      runPacked(batchStates[1], 0, 2);
      runPacked(refStates[2], 0, 3, true);
      runPacked(batchStates[2], 0, 3, true);
      DeltaProduct::commit(refStates[2], 2);
      DeltaProduct::commit(batchStates[2], 2);

      auto refOutBuf = sharedBuffer(f.backend, GDP_OUTPUT * Fixture::rows * 2);
      auto batchOutBuf = sharedBuffer(f.backend, GDP_OUTPUT * Fixture::rows * 2);
      uint32_t off = 0;
      std::array<DeltaBatchLane, 3> bl{};
      for (uint32_t l = 0; l < 3; ++l) {
        DeltaProductBuffers sub = pb;
        sub.packed = f.backend.view(packedBuf, uint64_t{off} * GDP_PACKED_WIDTH * 2,
                                    uint64_t{laneRows[l]} * GDP_PACKED_WIDTH * 2);
        sub.output = f.backend.view(refOutBuf, uint64_t{off} * GDP_OUTPUT * 2, uint64_t{laneRows[l]} * GDP_OUTPUT * 2);
        CommandGraph rg;
        DeltaProduct::add(rg, w, refStates[l], sub, laneRows[l], laneCap[l]);
        static_cast<void>(f.backend.submitCommandAsync(rg.dispatches()).wait());
        bl[l] = {&batchStates[l], off, laneRows[l], laneCap[l]};
        off += laneRows[l];
      }
      DeltaProductBuffers bb = pb;
      bb.output = batchOutBuf;
      CommandGraph bg;
      DeltaProduct::addBatch(bg, w, bl, bb, Fixture::rows);
      static_cast<void>(f.backend.submitCommandAsync(bg.dispatches()).wait());
      require(!std::memcmp(refOutBuf.contents(), batchOutBuf.contents(), refOutBuf.sizeBytes()),
              "batched multi-lane GDP output mismatch");
      for (uint32_t l = 0; l < 3; ++l) {
        const uint32_t slots = laneCap[l] ? laneRows[l] : 1u;
        require(!std::memcmp(refStates[l].memory.contents(), batchStates[l].memory.contents(),
                             slots * DeltaProduct::stateBytes),
                "batched multi-lane GDP state memory mismatch");
        for (uint32_t j = 0; j < 3; ++j)
          require(!std::memcmp(refStates[l].history[j].contents(), batchStates[l].history[j].contents(),
                               slots * DeltaProduct::widths[j] * (GDP_TAPS - 1) * 2),
                  "batched multi-lane GDP carry history mismatch");
      }
    }
  }

  CommandGraph refused;
  rejects([&] { DeltaProduct::add(refused, w, split, b, Fixture::rows + 1); }, "delta projection buffer",
          "short projection accepted");
  require(refused.empty(), "invalid inputs left work in the graph");
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: delta-product METALLIB");
    MetalBackend backend(argv[1]);
    Fixture f(backend);
    verify(f);
    verifyRowNormalization(f);
    verifyPrefill(f, DeltaProduct::prefillRows, true);
    verifyPrefill(f, 65, false);
    std::cout << "delta product passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
