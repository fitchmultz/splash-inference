#include "model/VerifyBudget.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>

namespace splash::model {
namespace {

constexpr uint32_t kParameters = 1 + VerifyBudget::kPositions;
constexpr uint32_t kIterations = 16;

using Parameters = std::array<double, kParameters>;

// x with h x = g for a positive definite h, by Gaussian elimination with partial pivoting.
Parameters solve(std::array<Parameters, kParameters> h, Parameters g) noexcept {
  for (size_t column = 0; column < kParameters; ++column) {
    size_t pivot = column;
    for (size_t row = column + 1; row < kParameters; ++row)
      if (std::fabs(h[row][column]) > std::fabs(h[pivot][column]))
        pivot = row;
    std::swap(h[column], h[pivot]);
    std::swap(g[column], g[pivot]);
    for (size_t row = column + 1; row < kParameters; ++row) {
      const double factor = h[row][column] / h[column][column];
      for (size_t k = column; k < kParameters; ++k)
        h[row][k] -= factor * h[column][k];
      g[row] -= factor * g[column];
    }
  }
  Parameters x{};
  for (size_t row = kParameters; row-- > 0;) {
    double sum = g[row];
    for (size_t k = row + 1; k < kParameters; ++k)
      sum -= h[row][k] * x[k];
    x[row] = sum / h[row][row];
  }
  return x;
}

double logit(double p) {
  p = std::clamp(p, 1.0e-6, 1.0 - 1.0e-6);
  return std::log(p / (1.0 - p));
}

bool valid(const VerifyBudget::Label &label) {
  return label.position < VerifyBudget::kPositions && std::isfinite(label.feature) && label.cap >= 0.0F &&
         label.cap <= 1.0F;
}

Parameters parametersOf(const VerifyBudget::Acceptance &acceptance) {
  Parameters parameters{acceptance.slope};
  for (uint32_t position = 0; position < VerifyBudget::kPositions; ++position)
    parameters[1 + position] = acceptance.intercepts[position];
  return parameters;
}

bool capped(const VerifyBudget::Label &label, double z) { return label.cap < 1.0F && z > logit(label.cap); }

// The negative log posterior, up to a constant.
double objective(std::span<const VerifyBudget::Label> labels, const Parameters &theta,
                 const Parameters &prior, double slopePrecision) {
  double value = 0.0;
  for (const VerifyBudget::Label &label : labels) {
    const double z = theta[0] * label.feature + theta[1 + label.position];
    if (capped(label, z)) {
      const double cap = std::clamp(double(label.cap), 1.0e-6, 1.0 - 1.0e-6);
      value -= label.accepted ? std::log(cap) : std::log1p(-cap);
      continue;
    }
    // log(1 + e^-margin), the label's negative log-likelihood, stably.
    const double margin = label.accepted ? z : -z;
    value += margin > 0.0 ? std::log1p(std::exp(-margin)) : -margin + std::log1p(std::exp(margin));
  }
  for (uint32_t i = 0; i < kParameters; ++i)
    value += 0.5 * VerifyBudget::priorPrecision(i, slopePrecision) * (theta[i] - prior[i]) * (theta[i] - prior[i]);
  return value;
}

} // namespace

std::vector<VerifyBudget::Label> VerifyBudget::treeLabels(std::span<const uint32_t> tokens,
                                                         std::span<const ops::TreeRow> rows,
                                                         std::span<const float> scores, std::span<const float> caps,
                                                         std::span<const uint32_t> selections) {
  if (rows.empty() || tokens.size() != rows.size() || scores.size() != 2 * rows.size() || caps.size() != rows.size())
    throw std::invalid_argument("invalid verify budget tree");
  // Each row's index on the walk's path, which is also its children's proposal position.
  constexpr uint32_t kOff = UINT32_MAX;
  std::vector<uint32_t> place(rows.size(), kOff);
  place[0] = 0;
  std::vector<Label> labels;
  for (size_t row = 1; row < rows.size(); ++row) {
    const uint32_t parent = rows[row].parent;
    if (parent >= row)
      throw std::invalid_argument("invalid verify budget tree");
    const uint32_t at = place[parent];
    if (at == kOff || at >= selections.size())
      continue;
    const bool accepted = tokens[row] == selections[at];
    if (accepted)
      place[row] = at + 1;
    if (const float probability = scores[2 * row], cap = caps[row];
        probability >= 0.0F && probability <= 1.0F && cap >= 0.0F && cap <= 1.0F)
      labels.push_back({std::min(at, kPositions - 1), static_cast<float>(logit(probability)), accepted, cap});
  }
  return labels;
}

void VerifyBudget::observe(std::span<const Lane> lanes) {
  if (lanes.empty() || lanes.size() > kLanes)
    throw std::invalid_argument("invalid verify budget cycle");
  for (const Lane &lane : lanes)
    for (const Label &label : lane.labels)
      if (!valid(label))
        throw std::invalid_argument("invalid verify budget label");
  for (const Lane &lane : lanes) {
    std::vector<Label> &kept = labels_[lane.samples];
    size_t &next = next_[lane.samples];
    for (const Label &label : lane.labels) {
      if (kept.size() < kLabels) {
        kept.push_back(label);
      } else {
        kept[next] = label;
        next = (next + 1) % kLabels;
      }
    }
  }
  if (++cycles_ % kRefitCycles == 0)
    for (const bool samples : {false, true})
      if (!labels_[samples].empty())
        acceptance_[samples] = fit(labels(samples), acceptance_[samples], prior_, slopePrecision_);
}

std::vector<VerifyBudget::Label> VerifyBudget::labels(bool samples) const {
  const std::vector<Label> &kept = labels_[samples];
  const auto split = kept.begin() + static_cast<std::ptrdiff_t>(next_[samples]);
  std::vector<Label> ordered(split, kept.end());
  ordered.insert(ordered.end(), kept.begin(), split);
  return ordered;
}

VerifyBudget::Acceptance VerifyBudget::fit(std::span<const Label> labels, const Acceptance &start,
                                           const Acceptance &center, double slopePrecision) {
  for (const Label &label : labels)
    if (!valid(label))
      throw std::invalid_argument("invalid verify budget label");
  const Parameters prior = parametersOf(center);
  Parameters theta = parametersOf(start);
  double current = objective(labels, theta, prior, slopePrecision);
  for (uint32_t iteration = 0; iteration < kIterations; ++iteration) {
    Parameters gradient{};
    std::array<Parameters, kParameters> hessian{};
    for (const Label &label : labels) {
      const uint32_t b = 1 + label.position;
      const double z = theta[0] * label.feature + theta[b];
      if (capped(label, z))
        continue;
      const double p = 1.0 / (1.0 + std::exp(-z));
      const double residual = p - (label.accepted ? 1.0 : 0.0);
      const double weight = p * (1.0 - p);
      gradient[0] += residual * label.feature;
      gradient[b] += residual;
      hessian[0][0] += weight * label.feature * label.feature;
      hessian[0][b] += weight * label.feature;
      hessian[b][0] += weight * label.feature;
      hessian[b][b] += weight;
    }
    for (uint32_t i = 0; i < kParameters; ++i) {
      const double precision = priorPrecision(i, slopePrecision);
      gradient[i] += precision * (theta[i] - prior[i]);
      hessian[i][i] += precision;
    }
    const Parameters step = solve(hessian, gradient);
    // The Newton step, halved until the objective does not grow.
    Parameters next{};
    double value = current, scale = 1.0;
    bool moved = false;
    for (uint32_t halving = 0; halving < 30 && !moved; ++halving, scale *= 0.5) {
      for (uint32_t i = 0; i < kParameters; ++i)
        next[i] = theta[i] - scale * step[i];
      value = objective(labels, next, prior, slopePrecision);
      moved = value <= current;
    }
    if (!moved)
      break;
    double largest = 0.0;
    for (uint32_t i = 0; i < kParameters; ++i)
      largest = std::max(largest, std::fabs(next[i] - theta[i]));
    theta = next;
    current = value;
    if (largest < 1.0e-9)
      break;
  }
  Acceptance result{static_cast<float>(theta[0]), {}};
  for (uint32_t position = 0; position < kPositions; ++position)
    result.intercepts[position] = static_cast<float>(theta[1 + position]);
  return result;
}

std::vector<float> VerifyBudget::laneChances(std::span<const float> tree, std::span<const float> chain,
                                             uint32_t depth) {
  std::vector<float> chances(tree.size() + chain.size());
  std::merge(tree.begin(), tree.end(), chain.begin(), chain.end(), chances.begin(), std::greater<>());
  chances.resize(std::min<size_t>({chances.size(), depth, SPLASH_TARGET_VERIFY_ROWS - 1}));
  return chances;
}

MtpTree MtpTree::build(const Probabilities &conditional, uint32_t depth) {
  if (depth > kDepth) throw std::invalid_argument("invalid MTP depth");
  struct Candidate {
    uint16_t depth, rank;
    float reach, priority;
  };
  std::array<Candidate, kDepth * kRanks> candidates{};
  uint32_t n = 0;
  float spine = 1.0F;
  for (uint16_t d = 0; d < depth; ++d) {
    const float primary = spine * conditional[d][0];
    for (uint16_t r = 0; r < kRanks; ++r) {
      // A sibling can be more likely than its primary, but never precede it.
      const float reach = spine * conditional[d][r];
      candidates[n++] = {static_cast<uint16_t>(d + 1), r, reach, std::min(reach, primary)};
    }
    spine = primary;
  }
  // Parents always have at least their children's reach. Break ties by
  // depth so even a certain child follows its parent.
  std::sort(candidates.begin(), candidates.begin() + n, [](Candidate a, Candidate b) {
    if (a.priority != b.priority) return a.priority > b.priority;
    return a.depth != b.depth ? a.depth < b.depth : a.rank < b.rank;
  });
  MtpTree tree;
  tree.rows[0] = {1, SPLASH_TREE_ROOT, 0};
  tree.reach[0] = 1.0F;
  tree.count = 1;
  std::array<uint16_t, kDepth + 1> primary{};
  uint32_t leaves = 0;
  for (const auto &c : std::span(candidates).first(n)) {
    if (c.rank && leaves == kRows - 1 - kDepth) continue;
    const uint16_t parent = primary[c.depth - 1];
    const uint32_t row = tree.count++;
    tree.rows[row] = {tree.rows[parent].ancestors | (1u << row), parent, c.depth};
    tree.ranks[row] = c.rank;
    tree.reach[row] = c.reach;
    if (c.rank) ++leaves;
    else primary[c.depth] = static_cast<uint16_t>(row);
  }
  return tree;
}

MtpTree MtpTree::spine(uint32_t depth) const {
  MtpTree chain;
  for (uint32_t row = 0; row < count && chain.count <= depth; ++row) {
    if (ranks[row]) continue;
    const auto i = static_cast<uint16_t>(chain.count++);
    chain.rows[i] = {(1u << (i + 1)) - 1, static_cast<uint16_t>(i ? i - 1 : SPLASH_TREE_ROOT), i};
    chain.reach[i] = reach[row];
  }
  return chain;
}

MtpTree DFlashBudget::tree(uint32_t proposals) const {
  if (proposals >= MtpTree::kRows) throw std::invalid_argument("invalid DFlash verify width");
  MtpTree tree;
  tree.rows[0] = {1, SPLASH_TREE_ROOT, 0};
  tree.reach[0] = 1;
  tree.count = 1;
  std::array<uint32_t, MtpTree::kRows> children{};
  bool branched = false;
  for (uint32_t row = 1; row <= proposals; ++row) {
    // RowCosts separately prices the full spine. Offer at least one
    // alternative even if the last primary is still more likely.
    const bool needBranch = row == proposals && row > 1 && !branched;
    float best = -1;
    uint16_t parent = 0;
    for (uint16_t p = 0; p < row; ++p) {
      if (children[p] == kChildren || (needBranch && !children[p])) continue;
      const auto &rate = rates_[tree.rows[p].depth];
      const float reach = tree.reach[p] * (children[p] ? (1 - rate.primary) * rate.residual : rate.primary);
      if (reach > best) {
        best = reach;
        parent = p;
      }
    }
    const auto &node = tree.rows[parent];
    tree.rows[row] = {node.ancestors | (1u << row), parent, static_cast<uint16_t>(node.depth + 1)};
    tree.reach[row] = best;
    tree.ranks[row] = children[parent]++;
    branched |= tree.ranks[row] != 0;
    ++tree.count;
  }
  return tree;
}

void DFlashBudget::observe(uint32_t depth, bool primaryHit, std::optional<bool> siblingHit) {
  auto &rate = rates_.at(depth);
  rate.primary += 0.15F * (float(primaryHit) - rate.primary);
  if (!primaryHit && siblingHit) rate.residual += 0.15F * (float(*siblingHit) - rate.residual);
}

MtpTree MtpBudget::plan(const Forecast &lane, bool samples, uint32_t depth) const {
  MtpTree::Probabilities probabilities{};
  const auto &fit = greedy_.acceptance(false);
  for (uint32_t d = 0; d < MtpTree::kDepth; ++d) {
    const double primary = samples ? sampled_[d].kept / sampled_[d].trials
                                   : 1.0 / (1.0 + std::exp(-fit.slope * logit(lane.spine[d]) - fit.intercepts[d]));
    probabilities[d][0] = static_cast<float>(primary);
    const auto &leaves = residual_[samples][d];
    for (uint32_t r = 1; r < MtpTree::kRanks; ++r)
      probabilities[d][r] = static_cast<float>((1.0 - primary) * leaves.hits[r - 1] / leaves.rejected);
  }
  return MtpTree::build(probabilities, depth);
}

void MtpBudget::observe(Forecast &lane, bool samples, const MtpTree &tree, uint32_t parent, uint32_t target,
                        std::span<const uint32_t> ids, std::span<const float> probabilities) {
  const uint32_t d = tree.rows[parent].depth;
  if (tree.ranks[parent] || d >= tree.passes() || ids.empty()) return;
  const bool accepted = ids.front() == target;
  if (samples) {
    auto &rate = sampled_[d];
    rate.trials = rate.trials * kDecay + 1;
    rate.kept = rate.kept * kDecay + accepted;
  } else {
    const float q = probabilities.front();
    lane.spine[d] += 0.25F * (q - lane.spine[d]);
    const VerifyBudget::Lane sample{false, {{d, static_cast<float>(logit(q)), accepted}}};
    greedy_.observe({&sample, 1});
  }
  if (accepted) return;

  // The rescore tells us whether an omitted sibling would have caught this
  // miss. No extra verification rows are needed to learn its value.
  auto &leaves = residual_[samples][d];
  leaves.rejected = leaves.rejected * kDecay + 1;
  for (uint32_t r = 1; r < MtpTree::kRanks; ++r)
    leaves.hits[r - 1] = leaves.hits[r - 1] * kDecay + (r < ids.size() && ids[r] == target);
}

} // namespace splash::model
