#pragma once

#include "model/StepCosts.hpp"
#include "model/VerifyBudget.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace splash::model {

// A depth is tested only when its prefix survived. A rejection at the
// first token says nothing about the second and third tokens.
template <uint32_t Depths> class DraftAcceptance final {
public:
  DraftAcceptance() {
    // Two prior trials at 75% decay along with later observations.
    trials_.fill(2.0);
    kept_.fill(1.5);
  }

  void observe(uint32_t drafted, uint32_t accepted) {
    for (uint32_t j = 0; j < drafted && j <= accepted; ++j) {
      trials_[j] = 0.85 * trials_[j] + 1.0;
      kept_[j] = 0.85 * kept_[j] + (j < accepted);
    }
  }

  [[nodiscard]] double conditional(uint32_t j) const { return kept_[j] / trials_[j]; }

private:
  std::array<double, Depths> trials_, kept_;
};

// A cycle pays for one anchor per lane and one parent-closed prefix of
// either the draft or a lookup chain. Siblings share a predictor pass.
template <uint32_t MaxLanes> class RowCosts final {
public:
  static constexpr uint32_t kBlockRows = StepCosts::kNarrowCap;
  static constexpr uint32_t kDepths = MtpTree::kDepth + 1; // Zero passes for direct or copy-only.
  static constexpr uint32_t kExploreCycles = 16;

  struct Chain {
    uint32_t count = 0;
    double survival = 1.0;
    std::array<double, kBlockRows> expected{};
    std::array<uint32_t, kBlockRows> passes{};

    void offer(const MtpTree &tree) {
      count = tree.count - 1;
      for (uint32_t k = 1; k <= count; ++k) {
        expected[k] = expected[k - 1] + tree.reach[k];
        passes[k] = std::max<uint32_t>(passes[k - 1], tree.rows[k].depth);
      }
    }

    void append(double conditional) {
      survival *= conditional;
      expected[count + 1] = expected[count] + survival;
      ++count;
      passes[count] = count;
    }
  };
  struct Options {
    Chain draftSpine, draftTree, lookup, workspace;
    uint32_t firstBranch = 1;

    void offer(const MtpTree &tree) {
      draftSpine.offer(tree.spine(MtpTree::kDepth));
      offerBranches(tree);
    }
    void offerBranches(const MtpTree &tree) {
      draftTree.offer(tree);
      firstBranch = 1;
      while (firstBranch < tree.count && !tree.ranks[firstBranch]) ++firstBranch;
    }
    [[nodiscard]] bool hasCopy() const noexcept { return lookup.count || workspace.count; }
  };
  enum class Source : uint8_t { Draft, Tree, Local, Workspace };
  struct Pick {
    uint32_t depth = 0;
    Source source = Source::Draft;
  };
  struct Plan {
    std::array<Pick, MaxLanes> picks{};
    uint32_t rows = 0;
    uint32_t maxDepth = 0;
    double milliseconds = 0.0;
    bool branched = false;
  };

  explicit RowCosts(uint32_t lanes, bool externalDraft = false)
      : widths_(lanes), lines_(kShapes, CostLine(lanes, kClasses)), externalDraft_(externalDraft) {}

  // A lane can offer two copied chains and a draft. Sorting individual
  // tokens could splice them together. For each row count and predictor
  // depth keep the best whole prefixes. Descending row order means each
  // lane contributes once; depth zero keeps its anchor.
  [[nodiscard]] Plan choose(std::span<const Options> lanes, uint32_t capacity, bool constrained,
                            double boundMilliseconds = std::numeric_limits<double>::infinity()) {
    if (lanes.empty()) return {};
    const auto n = static_cast<uint32_t>(lanes.size());
    auto &width = widths_[n - 1];
    const bool bounded = std::isfinite(boundMilliseconds);
    const bool canProbe = !bounded && std::ranges::none_of(lanes, &Options::hasCopy);
    const bool explore = !bounded && ++width.cycles % kExploreCycles == 0;
    // Probe predictor depths, not every sibling width. Even a pruned
    // rescore supplies residual labels; a leaf must earn its row on rate.
    if (n == 1 && canProbe && !externalDraft_) {
      for (uint32_t k = lanes[0].draftSpine.count; k > 0; --k) {
        const auto &entry = width.costs[constrained][k][k + 1];
        if (k + 1 > capacity || (!explore && entry.samples)) continue;
        Plan probe{.rows = k + 1, .maxDepth = k, .milliseconds = entry.ms};
        probe.picks[0].depth = k;
        return probe;
      }
    }
    // Measure the anchors themselves before extrapolating back from drafts.
    // A waiting prompt or an available copy chain takes precedence.
    if (canProbe && n >= 4 && !width.costs[constrained][0][n].samples)
      return {.rows = n};

    const uint32_t limit = std::min(capacity, n * kBlockRows);
    struct State {
      double tokens = 0.0;
      std::array<Pick, MaxLanes> picks{};
    };
    std::array<std::array<State, kShapes>, MaxLanes * kBlockRows + 1> best{};
    best[n][0].tokens = n;
    uint32_t most = n;
    for (uint32_t i = 0; i < n; ++i) {
      for (uint32_t rows = most; rows >= n; --rows) {
        for (uint32_t shape = 0; shape < kShapes; ++shape) {
          const auto &from = best[rows][shape];
          if (!from.tokens) continue;
          auto extend = [&](const Chain &chain, Source source, uint32_t first = 1) {
            const bool branched = shape >= kDepths || source == Source::Tree;
            for (uint32_t k = first; k <= chain.count && rows + k <= limit; ++k) {
              // DFlash proposes the whole chain in a single pass.
              const uint32_t passes = source == Source::Local || source == Source::Workspace ? 0u
                                      : externalDraft_ ? 1u : chain.passes[k];
              auto &to = best[rows + k][shapeOf(std::max(shape % kDepths, passes), branched)];
              const double tokens = from.tokens + chain.expected[k];
              if (tokens <= to.tokens) continue;
              to.tokens = tokens;
              to.picks = from.picks;
              to.picks[i] = {k, source};
            }
          };
          extend(lanes[i].lookup, Source::Local);
          extend(lanes[i].workspace, Source::Workspace);
          extend(lanes[i].draftSpine, Source::Draft);
          extend(lanes[i].draftTree, Source::Tree, lanes[i].firstBranch);
        }
      }
      const auto &lane = lanes[i];
      most = std::min(limit, most + std::max({lane.draftSpine.count, lane.draftTree.count, lane.lookup.count,
                                              lane.workspace.count}));
    }

    // Until a depth has its own fit, borrow the next deeper one if priced,
    // otherwise the deepest measured one. Never mix their observations.
    std::array<std::optional<std::pair<double, double>>, kShapes> fits;
    for (uint32_t d = 0; d < kDepths; ++d) fits[d] = lines_[d].line(n, constrained);
    for (uint32_t d = kDepths - 1; d > 0; --d)
      if (!fits[d - 1]) fits[d - 1] = fits[d];
    for (uint32_t d = 1; d < kDepths; ++d)
      if (!fits[d]) fits[d] = fits[d - 1];
    // A cold tree may borrow a contiguous price, never the other way around.
    for (uint32_t d = 1; d < kDepths; ++d) {
      auto &tree = fits[shapeOf(d, true)];
      tree = lines_[shapeOf(d, true)].line(n, constrained);
      if (!tree) tree = fits[d];
    }
    Plan plan;
    double bestRate = -1.0;
    uint32_t fewest = UINT32_MAX;
    for (uint32_t rows = n; rows <= most; ++rows) {
      for (uint32_t shape = 0; shape < kShapes; ++shape) {
        const auto &state = best[rows][shape];
        if (!state.tokens) continue;
        const auto &entry = width.costs[constrained][shape][rows];
        const auto &fit = fits[shape];
        const double ms = entry.samples ? entry.ms : fit ? fit->first + fit->second * rows : 0.0;
        // A kernel change can make a later row count cheaper. Skip, don't
        // stop. Anchors always run, even before the first bounded sample.
        if (bounded && rows > n && (ms <= 0.0 || ms > boundMilliseconds)) continue;
        // On copy cycles periodically waive the seed's row penalty. This
        // measures the full useful copy instead of probing anchors first.
        const double rate = explore && !canProbe ? state.tokens
                                                  : state.tokens / (ms > 0.0 ? ms : CostLine::seed(n, rows));
        if (explore && canProbe ? entry.samples >= fewest : rate <= bestRate) continue;
        bestRate = rate;
        fewest = entry.samples;
        plan = {state.picks, rows, shape % kDepths, ms, shape >= kDepths};
      }
    }
    return plan;
  }

  void observe(uint32_t lanes, bool constrained, const Plan &plan, uint32_t tokens, double milliseconds) {
    if (!(milliseconds > 0.0) || !std::isfinite(milliseconds)) return;
    const uint32_t shape = shapeOf(plan.maxDepth, plan.branched);
    lines_[shape].observe(lanes, constrained, plan.rows, tokens, milliseconds);
    auto &entry = widths_[lanes - 1].costs[constrained][shape][plan.rows];
    entry.ms = entry.samples ? entry.ms + 0.25 * (milliseconds - entry.ms) : milliseconds;
    ++entry.samples;
  }

private:
  static constexpr uint32_t kShapes = 2 * kDepths;
  static constexpr uint32_t shapeOf(uint32_t depth, bool branched) { return depth + branched * kDepths; }
  static constexpr std::array<uint32_t, 4> kClasses{1, 2, 5, 9};
  struct Entry {
    double ms = 0.0;
    uint32_t samples = 0;
  };
  struct Width {
    Entry costs[2][kShapes][MaxLanes * kBlockRows + 1]{};
    uint32_t cycles = 0;
  };
  std::vector<Width> widths_;
  std::vector<CostLine> lines_;
  bool externalDraft_;
};

} // namespace splash::model
