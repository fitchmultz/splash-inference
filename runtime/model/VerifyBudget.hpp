#pragma once

// Each lane's chances that the target accepts its tree's rows. A row's own chance, given its parent is accepted, is
// logit(p) = slope * logit(q) + intercepts[position] for its draft probability q, at most its cap.
#include "metal/abi/ExecutionGeometry.h"
#include "ops/LaneRows.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace splash::model {

class VerifyBudget final {
public:
  static constexpr uint32_t kPositions = SPLASH_DRAFT_PROPOSAL_TOKENS;
  static constexpr uint32_t kLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
  static constexpr uint32_t kRefitCycles = 64;
  static constexpr uint32_t kLabels = 4096;
  // The prior's precision on the slope and on each intercept.
  static constexpr double kSlopePrecision = 50.0;
  static constexpr double kInterceptPrecision = 4.0;
  [[nodiscard]] static constexpr double priorPrecision(uint32_t parameter, double slopePrecision = kSlopePrecision) noexcept {
    return parameter ? kInterceptPrecision : slopePrecision;
  }

  struct Acceptance final {
    float slope = 0.0F;
    std::array<float, kPositions> intercepts{};
    bool operator==(const Acceptance &) const = default;
  };
  static constexpr Acceptance kPrior{0.7F, {0.0F, -0.35F, -0.8F, -0.75F, -0.75F, -0.85F, -0.45F}};

  VerifyBudget() = default;
  VerifyBudget(Acceptance prior, double slopePrecision)
      : prior_(prior), slopePrecision_(slopePrecision), acceptance_{prior, prior} {}

  // A draft row whose parent the lane's walk accepted: `position` is its depth less one, at most the last, `feature`
  // the logit of its draft probability, and `cap` the bound on its chance.
  struct Label final {
    uint32_t position = 0;
    float feature = 0.0F;
    bool accepted = false;
    float cap = 1.0F;
    bool operator==(const Label &) const = default;
  };

  struct Lane final {
    bool samples = false;
    std::vector<Label> labels;
  };

  // Labels each row whose parent lies on the target's path by whether the parent's selection is its token. `scores` are
  // pairs of draft probability and estimate; a row without a valid probability or cap is left out.
  [[nodiscard]] static std::vector<Label> treeLabels(std::span<const uint32_t> tokens,
                                                     std::span<const ops::TreeRow> rows,
                                                     std::span<const float> scores, std::span<const float> caps,
                                                     std::span<const uint32_t> selections);

  [[nodiscard]] const Acceptance &acceptance(bool samples) const noexcept { return acceptance_[samples]; }
  void observe(std::span<const Lane> lanes);

  // Oldest first.
  [[nodiscard]] std::vector<Label> labels(bool samples) const;
  // The maximum a posteriori model of `labels` under the prior, by damped Newton steps from `start`.
  [[nodiscard]] static Acceptance fit(std::span<const Label> labels, const Acceptance &start,
                                      const Acceptance &prior = kPrior, double slopePrecision = kSlopePrecision);
  // The chances of the rows past a lane's anchor, best first, at most `depth`: its latest `tree`'s merged with this
  // cycle's host `chain`'s.
  [[nodiscard]] static std::vector<float> laneChances(std::span<const float> tree, std::span<const float> chain,
                                                      uint32_t depth);

private:
  Acceptance prior_ = kPrior;
  double slopePrecision_ = kSlopePrecision;
  // The greedy lanes', then the sampled ones'.
  std::array<Acceptance, 2> acceptance_{kPrior, kPrior};
  std::array<std::vector<Label>, 2> labels_;
  std::array<size_t, 2> next_{};
  uint64_t cycles_ = 0;
};

// Physical verify rows shared by MTP and DFlash. Only the best child
// continues an MTP spine; DFlash can extend either child in one pass.
struct MtpTree final {
  static constexpr uint32_t kDepth = 3, kRanks = 3, kRows = ops::kNarrowLaneRows;
  using Probabilities = std::array<std::array<float, kRanks>, kDepth>;
  std::array<ops::TreeRow, kRows> rows{};
  std::array<uint32_t, kRows> ranks{};
  std::array<float, kRows> reach{};
  uint32_t count = 0;

  static MtpTree build(const Probabilities &conditional, uint32_t depth);
  // Compact the primary path even when siblings precede deeper primaries.
  [[nodiscard]] MtpTree spine(uint32_t depth) const;
  [[nodiscard]] std::span<const ops::TreeRow> nodes() const { return std::span(rows).first(count); }
  [[nodiscard]] uint32_t passes() const {
    uint32_t depth = 0;
    for (const auto &node : nodes())
      if (node.depth > depth) depth = node.depth;
    return depth;
  }

  [[nodiscard]] uint32_t child(uint32_t parent, uint32_t rank) const {
    for (uint32_t r = parent + 1; r < count; ++r)
      if (rows[r].parent == parent && ranks[r] == rank) return r;
    return count;
  }

  struct Walk {
    uint32_t terminal;
    std::optional<uint32_t> bonus;
  };
  // A rejected spine produces one residual draw. A matching sibling already
  // has a verified continuation, so advance to it without redrawing.
  template <class Draw, class Proposal, class Accept>
  Walk walk(Draw draw, Proposal proposal, Accept accept) const {
    uint32_t u = 0;
    for (;;) {
      const auto next = draw(u);
      if (!next) return {u, {}};
      uint32_t child = u + 1;
      while (child < count && (rows[child].parent != u || proposal(child) != *next)) ++child;
      if (child == count || !accept(*next)) return {u, next};
      u = child;
    }
  }
};

// The selector can score either child's descendants in the same draft pass.
// Choose the topology before sampling: pruning by a noisy score would bias the
// proposal distribution at a parent near the verify cutoff.
class DFlashBudget final {
public:
  static constexpr uint32_t kChildren = 2;
  static constexpr uint32_t cap(uint32_t lanes) {
    return lanes == 1 ? MtpTree::kRows - 1 : lanes <= 3 ? 8 - lanes : 4;
  }
  [[nodiscard]] float primary(uint32_t depth) const { return rates_[depth].primary; }
  [[nodiscard]] MtpTree tree(uint32_t proposals) const;
  void observe(uint32_t depth, bool primaryHit, std::optional<bool> siblingHit = {});

private:
  struct Rate {
    float primary = 0.7F;
    float residual = 0.4F; // Chance of a sibling hit given a primary miss.
  };
  std::array<Rate, MtpTree::kRows - 1> rates_{};
};

// Plan both parts of a step before submitting the draft. Leaves can add a
// token only after the primary misses, and only reached parents supply evidence.
class MtpBudget final {
public:
  struct Forecast {
    std::array<float, MtpTree::kDepth> spine{0.8F, 0.8F, 0.8F};
  };
  [[nodiscard]] MtpTree plan(const Forecast &lane, bool samples, uint32_t depth) const;
  void observe(Forecast &lane, bool samples, const MtpTree &tree, uint32_t parent, uint32_t target,
               std::span<const uint32_t> ids, std::span<const float> probabilities);

private:
  static constexpr double kDecay = 0.985;
  struct Sampled {
    // Two prior trials at 75%. Acceptance depends on the overlap of p and q,
    // not on how much mass q placed on the particular token drawn.
    double trials = 2.0, kept = 1.5;
  };
  struct Residual {
    // Four prior rejections. These are conditional hits, not sibling reach.
    double rejected = 4.0;
    std::array<double, MtpTree::kRanks - 1> hits{0.08 * rejected, 0.04 * rejected};
  };
  VerifyBudget greedy_{{0.7F, {}}, 6.0};
  std::array<Sampled, MtpTree::kDepth> sampled_{};
  std::array<std::array<Residual, MtpTree::kDepth>, 2> residual_{};
};

} // namespace splash::model
