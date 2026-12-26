#include "model/ResidentDecoder.hpp"

#include "AwakeClock.hpp"
#include "metal/abi/LatentExperts.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <random>

namespace splash::model {
namespace {

constexpr uint32_t kRows = 4096;
constexpr uint32_t kStreamedRows = 4096;
constexpr uint32_t kEnd = 2, kTools = 5, kCall = 9, kArgs = 32, kThink = 34, kEndThink = 35;
constexpr uint32_t kText = NemoChonk::firstTextToken;
constexpr uint32_t kLookupMatch = SwarmLookup::kKey;
using DecodeCosts = RowCosts<NemoChonk::maximumLanes>;
static_assert(DecodeCosts::kBlockRows == 1 + NemoChonk::maxExternalProposals);
static_assert(DecodeCosts::kDepths == 1 + NemoChonk::predictionDepth);

uint32_t prefillChunkRows(uint32_t context, bool streamedExperts) noexcept {
  return std::clamp(context, 32u, streamedExperts ? kStreamedRows : kRows);
}

uint32_t prefillGroupChunks(uint32_t context, bool streamedExperts) noexcept {
  if (!streamedExperts) return 1u;
  const uint32_t chunk = prefillChunkRows(context, true);
  return std::max<uint32_t>(
      1u, std::min<uint32_t>(NemoChonk::streamedPrefillGroupChunks, (context + chunk - 1u) / chunk));
}

uint32_t prefillCommandRows(uint32_t context, bool streamedExperts) noexcept {
  const uint32_t chunk = prefillChunkRows(context, streamedExperts);
  const uint32_t groups = prefillGroupChunks(context, streamedExperts);
  return std::max(chunk, std::min<uint32_t>(context, chunk * groups));
}

class Step final : public ModelBatchTicket {
public:
  struct Stage final {
    std::function<metal::CommandTicket(metal::CommandCompletion)> start;
    std::function<void(std::vector<ModelStepResult> &)> complete;
  };

  explicit Step(size_t count, ModelTelemetry &metrics, std::function<void()> completion = {})
      : telemetry(metrics), results(count), wake(std::move(completion)) {}

  void startNextStage() {
    if (stages.empty()) return;
    Stage next = std::move(stages.front());
    stages.pop_front();
    activeComplete = std::move(next.complete);
    auto notifier = stages.empty() ? std::move(wake) : wake;
    command = next.start(std::move(notifier));
  }

  void advance() override {
    while (command && command->ready() && !stages.empty()) {
      extraGpuSeconds += command->wait().gpuSeconds;
      command.reset();
      if (activeComplete) {
        auto fn = std::move(activeComplete);
        activeComplete = {};
        fn(results);
      }
      startNextStage();
    }
  }

  bool ready() const noexcept override { return stages.empty() && (!command || command->ready()); }

  std::vector<ModelStepResult> wait() override {
    while (!stages.empty()) {
      if (command) {
        extraGpuSeconds += command->wait().gpuSeconds;
        command.reset();
      }
      if (activeComplete) {
        auto fn = std::move(activeComplete);
        activeComplete = {};
        fn(results);
      }
      startNextStage();
    }
    const bool hadCommand = hadAnyCommand || command.has_value();
    const double gpu = extraGpuSeconds + (command ? command->wait().gpuSeconds : 0);
    command.reset();
    if (activeComplete) {
      auto fn = std::move(activeComplete);
      activeComplete = {};
      fn(results);
    }
    if (finish) finish(results);
    timing.wallMilliseconds = awakeMilliseconds() - started;
    uint64_t consumed = 0;
    for (const auto &r : results) consumed += r.consumedPromptTokens;
    if (consumed) {
      telemetry.targetPrefillRows += consumed;
      telemetry.totalPrefillGpuSeconds += telemetry.lastPrefillGpuSeconds = gpu;
      telemetry.totalPrefillWallSeconds += telemetry.lastPrefillWallSeconds = timing.wallMilliseconds / 1000;
    } else if (hadCommand) {
      telemetry.totalDecodeGpuSeconds += telemetry.lastDecodeGpuSeconds = gpu;
      telemetry.totalDecodeWallSeconds += telemetry.lastDecodeWallSeconds = timing.wallMilliseconds / 1000;
    }
    return std::move(results);
  }
  CommandSample sample() const noexcept override { return timing; }

  ModelTelemetry &telemetry;
  double started = awakeMilliseconds();
  double extraGpuSeconds = 0;
  bool hadAnyCommand = false;
  CommandSample timing;
  std::vector<ModelStepResult> results;
  std::function<void()> wake;
  std::deque<Stage> stages;
  std::function<void(std::vector<ModelStepResult> &)> activeComplete;
  std::function<void(std::vector<ModelStepResult> &)> finish;
  // Declared last so dropping an unconsumed ticket waits for Metal before
  // releasing stage closures, captured slots, or results.
  std::optional<metal::CommandTicket> command;
};

struct NemoStateSlot final {
  NemoStateSlot(uint64_t size, std::shared_ptr<std::atomic<uint32_t>> counter)
      : bytes(size), live(std::move(counter)) {
    live->fetch_add(1, std::memory_order_relaxed);
  }
  ~NemoStateSlot() { live->fetch_sub(1, std::memory_order_relaxed); }
  NemoStateSlot(const NemoStateSlot &) = delete;
  NemoStateSlot &operator=(const NemoStateSlot &) = delete;

  std::vector<uint8_t> bytes;
  std::shared_ptr<std::atomic<uint32_t>> live;
};

class NemoStateReservation final : public StateReservation {
public:
  explicit NemoStateReservation(std::shared_ptr<NemoStateSlot> s) : slot(std::move(s)) {}
  std::shared_ptr<NemoStateSlot> slot;
};

class NemoCompositeState final : public CompositeState {
public:
  explicit NemoCompositeState(std::shared_ptr<NemoStateSlot> s) : slot(std::move(s)) {}
  [[nodiscard]] uint64_t bytes() const noexcept override { return slot->bytes.size(); }
  [[nodiscard]] uint64_t residentBytes() const noexcept override { return slot->bytes.size(); }
  std::shared_ptr<NemoStateSlot> slot;
};

} // namespace

bool NemoProposalDist::acceptOrResidual(std::vector<Entry> &target, double uniform) const {
  auto q = [&](uint32_t id) -> double {
    for (size_t i = 0; i < candidates.size(); ++i)
      if (candidates[i] == id) return probs[i];
    return 0.0;
  };
  const double proposal = q(token);
  for (const auto &e : target)
    if (e.id == token && proposal > 0 && uniform * proposal < e.prob) return true;

  // Compact in place. The target may include tokens outside the rescore;
  // every rescored token contributes to q, even if its row was pruned.
  size_t kept = 0;
  double mass = 0;
  for (const auto &e : target) {
    const double diff = e.prob - q(e.id);
    if (diff > 0) {
      mass += diff;
      target[kept++] = {e.id, diff};
    }
  }
  if (kept) {
    target.resize(kept);
    const double inverse = 1.0 / mass;
    for (auto &e : target) e.prob *= inverse;
  }
  return false;
}

struct ResidentDecoder::Sequence final {
  explicit Sequence(const ModelRequest &request)
      : sampling(request.sampling), random(sampling.seed), constrained(request.constraint == ConstraintMode::TokenMask),
        ignoreEos(request.flags & RequestIgnoreEndOfSequence),
        tools(std::ranges::find(request.prompt, kTools) != request.prompt.end()),
        thinking(!request.prompt.empty() && request.prompt.back() == kThink),
        scoreTokens(request.scoreTokens.begin(), request.scoreTokens.end()) {
    if (request.thinkingBudget) budget = *request.thinkingBudget;
  }

  SamplingParameters sampling;
  std::mt19937_64 random;
  bool constrained, ignoreEos, tools, thinking;
  std::optional<ThinkingBudget> budget;
  uint32_t prefill = 0, limit = 0, generated = 0;
  MtpBudget::Forecast mtp;
  DFlashBudget dflash;
  LookupIndex lookup;
  std::vector<uint32_t> mask, scoreTokens;
  std::unordered_map<uint32_t, uint32_t> counts;
  std::optional<uint32_t> pendingToken;
  std::optional<uint32_t> lane;

  bool hasPenalties() const {
    return sampling.presencePenalty || sampling.frequencyPenalty || sampling.repetitionPenalty != 1;
  }

  // Only the first draw may open a block. It runs on the host before
  // any draft rows, so the GPU always sees the post-opening mask.
  bool canOpenThinking() const {
    return !generated && !thinking && budget && budget->tokens && budget->start.size() == 1 &&
           budget->start.front() == kThink;
  }

  uint32_t allowMask() const {
    uint32_t m = TEXT_ALLOW_MASKED;
    if (!ignoreEos) m |= TEXT_ALLOW_END;
    if (thinking) m |= TEXT_ALLOW_END_THINK;
    if (tools && !thinking) m |= TEXT_ALLOW_CALL | TEXT_ALLOW_ARGS;
    return m;
  }

  bool budgetNear(uint32_t lookahead = 0) const {
    return thinking && budget && generated + lookahead >= budget->tokens;
  }

  bool stopsThinking(uint32_t token) const {
    return thinking && (token == kEndThink || (budget && (token == budget->end.back() || token == budget->alsoEnds)));
  }

  bool predicts(uint32_t lookahead = NemoChonk::predictionDepth + 1) const {
    if (constrained || limit <= 1) return false;
    if (budgetNear(lookahead)) return false;
    if (!sampling.temperature) return true;
    return !hasPenalties();
  }

  uint32_t externalProposals(uint32_t activeLanes, uint32_t room) const {
    if (!predicts(2u)) return 0;
    if (thinking && budget) room = std::min(room, budget->tokens - generated - 2);
    return std::min(room, DFlashBudget::cap(activeLanes));
  }

  bool usesGpuVerifyArgmax(uint32_t lookahead = NemoChonk::predictionDepth + 1) const {
    return !sampling.temperature && !constrained && !hasPenalties() && !budgetNear(lookahead);
  }

  bool usesGpuLogitFilter(uint32_t lookahead = NemoChonk::predictionDepth + 1) const {
    return sampling.temperature > 0.0f && !constrained && !hasPenalties() && !budgetNear(lookahead);
  }

  // Candidate filtering may over-include at the boundary; the normalized
  // target below checks the exact weight. Zero min-p keeps the full vocab.
  float cutoffOffset() const {
    return std::nextafter(static_cast<float>(sampling.minPLogitOffset()), -INFINITY);
  }

  void accept(uint32_t token, ModelStepResult &result) {
    if (token == kThink && canOpenThinking()) {
      // The cutoff uses output positions, but the opening spends no budget.
      thinking = true;
      if (budget->tokens < limit) ++budget->tokens;
    } else if (stopsThinking(token)) {
      thinking = false;
    }
    if (hasPenalties()) ++counts[token];
    result.outputTokens.push_back(token);
    lookup.append(std::span<const uint32_t>(&token, 1));
    ++generated;
  }

  using DistEntry = NemoProposalDist::Entry;

  bool tokenAllowed(uint32_t id) const {
    if (id < kText && !(id == kEnd && !ignoreEos) && !(id == kEndThink && thinking) &&
        !(id == kThink && canOpenThinking()) && !(tools && !thinking && (id == kCall || id == kArgs)))
      return false;
    return !constrained || (mask[id / 32] & (1u << (id % 32)));
  }

  double adjustedScore(uint32_t id, float raw) const {
    double score = raw;
    if (!std::isfinite(score)) throw std::runtime_error("nonfinite target logits");
    if (!counts.empty()) {
      if (auto it = counts.find(id); it != counts.end()) {
        score = score > 0 ? score / sampling.repetitionPenalty : score * sampling.repetitionPenalty;
        score -= sampling.presencePenalty + it->second * sampling.frequencyPenalty;
      }
    }
    return score;
  }

  // Build normalized sparse target distribution after temperature, topK, minP, topP.
  std::vector<DistEntry> targetDistribution(std::span<const float> logits) const {
    double bestScore = -INFINITY;
    for (uint32_t id = 0; id < logits.size(); ++id) {
      if (!tokenAllowed(id)) continue;
      bestScore = std::max(bestScore, adjustedScore(id, logits[id]));
    }
    if (!std::isfinite(bestScore)) return {};
    const double cutoff = bestScore + cutoffOffset();
    std::vector<DistEntry> candidates;
    candidates.reserve(sampling.minP ? 256 : logits.size());
    for (uint32_t id = 0; id < logits.size(); ++id) {
      if (!tokenAllowed(id)) continue;
      const double score = adjustedScore(id, logits[id]);
      if (score >= cutoff) candidates.push_back({id, score});
    }
    return normalize(std::move(candidates), bestScore);
  }

  std::vector<DistEntry> normalize(std::vector<DistEntry> candidates, double bestScore) const {
    const auto &p = sampling;
    auto higher = [](DistEntry a, DistEntry b) { return a.prob == b.prob ? a.id < b.id : a.prob > b.prob; };
    if (p.topK && p.topK < candidates.size()) {
      std::partial_sort(candidates.begin(), candidates.begin() + p.topK, candidates.end(), higher);
      candidates.resize(p.topK);
    } else {
      std::sort(candidates.begin(), candidates.end(), higher);
    }
    double total = 0;
    std::vector<DistEntry> dist;
    dist.reserve(candidates.size());
    for (const auto &c : candidates) {
      const double weight = std::exp((c.prob - bestScore) / p.temperature);
      if (weight >= p.minP) {
        total += weight;
        dist.push_back({c.id, weight});
      }
    }
    if (dist.empty()) return {{candidates.front().id, 1.0}};
    double kept = 0;
    size_t keepCount = 0;
    const double topCutoff = total * p.topP;
    for (size_t i = 0; i < dist.size(); ++i) {
      kept += dist[i].prob;
      keepCount = i + 1;
      if (kept >= topCutoff) break;
    }
    dist.resize(keepCount);
    const double inv = 1.0 / kept;
    for (auto &e : dist) e.prob *= inv;
    return dist;
  }

  // Fast target distribution using GPU-filtered candidates (falls back to full
  // CPU scan if the candidate buffer overflowed).
  std::vector<DistEntry> targetDistributionFast(const std::optional<NemoFilteredLogits> &filtered,
                                                std::span<const float> fallbackLogits) const {
    if (!filtered || filtered->overflow) return targetDistribution(fallbackLogits);
    if (filtered->nonfinite) throw std::runtime_error("nonfinite target logits");
    const double bestScore = filtered->maxVal;
    if (!std::isfinite(bestScore)) return {};
    std::vector<DistEntry> candidates;
    candidates.reserve(filtered->candidates.size());
    for (const auto &c : filtered->candidates) candidates.push_back({c.id, double(c.score)});
    if (candidates.empty()) return targetDistribution(fallbackLogits);
    return normalize(std::move(candidates), bestScore);
  }

  std::optional<uint32_t> sampleFast(const std::optional<NemoFilteredLogits> &filtered,
                                     std::span<const float> fallbackLogits) {
    auto dist = targetDistributionFast(filtered, fallbackLogits);
    if (dist.empty()) return std::nullopt;
    return drawFrom(dist);
  }

  uint32_t drawFrom(std::span<const DistEntry> dist) {
    double draw = std::generate_canonical<double, 53>(random);
    double acc = 0;
    for (const auto &e : dist) {
      acc += e.prob;
      if (draw <= acc) return e.id;
    }
    return dist.back().id;
  }

  std::optional<uint32_t> sample(std::span<const float> logits) {
    if (thinking && budget && generated >= budget->tokens) {
      const auto token = budget->end.at(generated - budget->tokens);
      return tokenAllowed(token) ? std::optional{token} : std::nullopt;
    }
    if (!sampling.temperature) {
      double bestScore = -INFINITY;
      uint32_t bestId = 0;
      for (uint32_t id = 0; id < logits.size(); ++id) {
        if (!tokenAllowed(id)) continue;
        const double score = adjustedScore(id, logits[id]);
        if (score > bestScore) {
          bestScore = score;
          bestId = id;
        }
      }
      if (!std::isfinite(bestScore)) return std::nullopt;
      return bestId;
    }
    auto dist = targetDistribution(logits);
    if (dist.empty()) return std::nullopt;
    return drawFrom(dist);
  }

  // Exact lossless speculative rejection sampling against any sparse proposal distribution.
  struct VerifySampledResult {
    bool accepted = false;
    std::optional<uint32_t> token;
  };

  VerifySampledResult verifySparseSampled(std::span<const float> targetLogits,
                                          const std::optional<NemoFilteredLogits> &targetFiltered,
                                          const NemoProposalDist &draft) {
    auto target = targetDistributionFast(targetFiltered, targetLogits);
    if (target.empty()) return {false, std::nullopt};
    if (draft.acceptOrResidual(target, std::generate_canonical<double, 53>(random))) return {true, draft.token};
    return {false, drawFrom(target)};
  }

  VerifySampledResult verifyLookupSampled(std::span<const float> targetLogits, uint32_t proposal,
                                          const std::optional<NemoFilteredLogits> &targetFiltered) {
    constexpr float certain = 1.0F;
    return verifySparseSampled(targetLogits, targetFiltered, {proposal, {&proposal, 1}, {&certain, 1}});
  }
};

uint64_t ResidentDecoder::requiredBytes(uint32_t context, uint32_t lanes, NemoLayout layout,
                                        uint64_t expertMemoryBytes, bool externalDraft, uint32_t imagePatches) {
  return NemoChonk::requiredBytes(context, lanes, layout, expertMemoryBytes, externalDraft, imagePatches);
}

ResidentDecoder::ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                                 uint32_t imagePatches, uint32_t lanes, NemoTrunk trunk,
                                 NemoExpertStreaming expertStreaming,
                                 std::optional<std::filesystem::path> draftDirectory,
                                 metal::AllocationAdmission admit, bool int8Activations)
    : lanes_(lanes),
      commandRows_(prefillCommandRows(context, expertStreaming.memoryBytes != 0)),
      pages_(NemoChonk::poolPageCount(context, lanes)),
      maxCachedStates_(std::max<uint32_t>(8u, lanes * 2u)),
      liveStates_(std::make_shared<std::atomic<uint32_t>>(0)),
      admit_(std::move(admit)),
      model_(backend, directory, context, prefillChunkRows(context, expertStreaming.memoryBytes != 0), imagePatches,
             lanes, trunk, expertStreaming, std::move(draftDirectory),
             prefillGroupChunks(context, expertStreaming.memoryBytes != 0), int8Activations),
      rowCosts_(lanes, model_.hasExternalDraft()),
      dflashTree_(model_.hasExternalDraft() && NemoChonk::dflashTreesEnabled()), laneOwner_(lanes) {
  telemetry_.visionArenaBytes = model_.visionArenaBytes();
}

ResidentDecoder::~ResidentDecoder() = default;

uint64_t ResidentDecoder::bytesPerPage(kv::PageForm form) const noexcept {
  return form == kv::PageForm::Full ? model_.kvPageBytes() : 0;
}

metal::AllocationResult ResidentDecoder::allocateExtent(uint32_t extent, kv::PageForm form) {
  if (extent || allocated_ || form != kv::PageForm::Full) throw std::logic_error("invalid target extent");
  if (model_.kvHistoryReleased()) {
    try {
      model_.restoreKvHistory(admit_);
    } catch (const metal::MetalAllocationError &error) {
      return error.failure();
    }
  }
  allocated_ = true;
  return {};
}

void ResidentDecoder::releaseExtent(uint32_t extent) {
  if (extent || !allocated_) throw std::logic_error("invalid target extent");
  model_.releaseKvHistory();
  workspace_.clear();
  allocated_ = false;
}

void ResidentDecoder::copyPages(std::span<const kv::PageCopy> copies) {
  if (!allocated_) throw std::logic_error("copy of a released target page");
  for (const auto &copy : copies) model_.copyPage(copy.from, copy.to);
}

void ResidentDecoder::clearPages(std::span<const uint32_t> pages) {
  if (!allocated_) throw std::logic_error("clear of a released target page");
  for (const auto page : pages) model_.clearPage(page);
}

CommandLimits ResidentDecoder::commandLimits() const noexcept {
  return {.commandRows = commandRows_,
          .lanes = lanes_,
          .streamsWeights = model_.streamsExperts(),
          .residentRows = commandRows_};
}

StateAdmission ResidentDecoder::begin(const ModelRequest &request) {
  const auto freeIt = std::ranges::find_if(laneOwner_, [](const auto &owner) { return !owner.has_value(); });
  if (freeIt == laneOwner_.end()) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  sequences_.emplace(request.id, std::make_unique<Sequence>(request));
  return resume(request);
}

void ResidentDecoder::suspend(uint64_t id) {
  auto it = sequences_.find(id);
  if (it == sequences_.end() || !it->second->lane || laneOwner_[*it->second->lane] != id)
    throw std::logic_error("unknown resident sequence");
  const uint32_t lane = *it->second->lane;
  workspace_.close(lane);
  model_.dropImages(lane);
  laneOwner_[lane].reset();
  it->second->lane.reset();
}

StateAdmission ResidentDecoder::resume(const ModelRequest &request) {
  auto &sequence = *sequences_.at(request.id);
  if (sequence.lane) throw std::logic_error("resident sequence already holds a lane");
  const auto freeIt = std::ranges::find_if(laneOwner_, [](const auto &owner) { return !owner.has_value(); });
  if (freeIt == laneOwner_.end()) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  const uint32_t lane = static_cast<uint32_t>(freeIt - laneOwner_.begin());
  sequence.prefill = static_cast<uint32_t>(request.prompt.size());
  sequence.limit = request.maxNewTokens;
  sequence.pendingToken.reset();
  sequence.dflash = {};
  sequence.lookup = LookupIndex();
  sequence.lookup.append(request.prompt);
  // Always keep predictor KV and prevReadout current when a predictor is
  // loaded so cached prefixes can be restored regardless of decoding mode.
  model_.reset(model_.hasPredictor(), lane);
  model_.prepareImages(request, lane);
  workspace_.reset(lane, request);
  laneOwner_[lane] = request.id;
  sequence.lane = lane;
  return {.lane = lane};
}

void ResidentDecoder::end(uint64_t id) {
  if (auto it = sequences_.find(id); it != sequences_.end()) {
    if (it->second->lane) suspend(id);
    sequences_.erase(it);
  }
}

std::unique_ptr<StateRestore> ResidentDecoder::beginRestore(uint64_t id, uint32_t boundary,
                                                            std::shared_ptr<const CompositeState> state, bool,
                                                            std::function<void()>) {
  auto it = sequences_.find(id);
  const auto *nemo = dynamic_cast<const NemoCompositeState *>(state.get());
  if (it == sequences_.end() || !it->second->lane || laneOwner_[*it->second->lane] != id || !nemo ||
      boundary > it->second->lookup.tokens().size())
    throw std::logic_error("invalid resident composite state restore");
  model_.restoreState(*it->second->lane, it->second->lookup.tokens().first(boundary), nemo->slot->bytes,
                      model_.hasPredictor());
  return {};
}

std::shared_ptr<StateReservation> ResidentDecoder::reserveState(uint64_t id, uint32_t,
                                                                metal::AllocationFailure &refusal) {
  auto it = sequences_.find(id);
  if (it == sequences_.end() || !it->second->lane || laneOwner_[*it->second->lane] != id)
    throw std::logic_error("unknown resident sequence");
  if (liveStates_->load(std::memory_order_relaxed) >= maxCachedStates_) {
    refusal = metal::AllocationFailure::EngineBudget;
    return {};
  }
  return std::make_shared<NemoStateReservation>(
      std::make_shared<NemoStateSlot>(model_.snapshotBytes(), liveStates_));
}

std::shared_ptr<const CompositeState> ResidentDecoder::snapshot(uint64_t id) {
  auto it = sequences_.find(id);
  if (it == sequences_.end() || !it->second->lane || laneOwner_[*it->second->lane] != id)
    throw std::logic_error("unknown resident sequence");
  if (liveStates_->load(std::memory_order_relaxed) >= maxCachedStates_) return {};
  auto slot = std::make_shared<NemoStateSlot>(model_.snapshotBytes(), liveStates_);
  model_.captureState(*it->second->lane, slot->bytes);
  return std::make_shared<NemoCompositeState>(std::move(slot));
}

std::optional<std::string> ResidentDecoder::provideMask(uint64_t id, std::span<const uint32_t> words,
                                                        std::span<const uint32_t>) {
  auto it = sequences_.find(id);
  if (it == sequences_.end() || !it->second->lane || !it->second->constrained ||
      words.size() != NemoChonk::vocabulary / 32)
    return "invalid mask for one target row";
  it->second->mask.assign(words.begin(), words.end());
  return {};
}

std::unique_ptr<ModelBatchTicket> ResidentDecoder::submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                                           std::function<void()> completion) {
  if (items.empty() || items.size() > lanes_) throw std::logic_error("invalid resident batch width");
  uint32_t seenLanes = 0;
  for (const auto &item : items) {
    auto it = sequences_.find(item.requestId);
    if (it == sequences_.end() || !it->second->lane || laneOwner_[*it->second->lane] != item.requestId ||
        (seenLanes & (1u << *it->second->lane)) || item.logicalPosition != model_.length(*it->second->lane))
      throw std::logic_error("unexpected target sequence position");
    seenLanes |= 1u << *it->second->lane;
  }
  auto step = std::make_unique<Step>(items.size(), telemetry_, completion);
  for (size_t i = 0; i < items.size(); ++i) step->results[i].requestId = items[i].requestId;

  if (plan.kind == WorkKind::Prefill) {
    struct StageLane {
      size_t resultIndex;
      uint64_t requestId;
      uint32_t lane;
      std::vector<uint32_t> tokens;
      std::vector<uint32_t> pages;
      uint64_t pageTableRevision;
      uint32_t pageTableFirstChanged;
      bool last;
      std::shared_ptr<NemoStateSlot> captureSlot;
    };
    std::vector<PrefillLane> workLanes;
    workLanes.reserve(items.size());
    std::vector<uint32_t> cursor(items.size(), 0);
    std::vector<size_t> capIdx(items.size(), 0);
    for (size_t i = 0; i < items.size(); ++i) {
      const auto &item = items[i];
      auto &s = *sequences_.at(item.requestId);
      const uint32_t lane = *s.lane;
      step->results[i].consumedPromptTokens = item.tokenCount;
      step->results[i].capturedStates.reserve(item.stateCaptures.size());
      workLanes.push_back({model_.length(lane), item.tokenCount});
    }
    step->timing.work = prefillWork(workLanes);

    for (const auto &item : items) {
      const uint32_t lane = *sequences_.at(item.requestId)->lane;
      const uint32_t images = model_.stagedImages(lane, item.logicalPosition + item.tokenCount);
      for (uint32_t i = 0; i < images; ++i) {
        auto began = std::make_shared<double>(0.0);
        step->stages.push_back(Step::Stage{
            .start =
                [this, lane, began](metal::CommandCompletion stageCompletion) {
                  *began = awakeMilliseconds();
                  return model_.encodeImage(lane, std::move(stageCompletion));
                },
            .complete =
                [this, lane, began, raw = step.get()](std::vector<ModelStepResult> &) {
                  model_.finishImage(lane);
                  ++telemetry_.imageEncodes;
                  raw->timing.imageEncodeMilliseconds += awakeMilliseconds() - *began;
                },
        });
      }
    }

    auto enqueueStage = [&](std::vector<StageLane> lanesInStage, bool finalStage) {
      auto sharedLanes = std::make_shared<std::vector<StageLane>>(std::move(lanesInStage));
      step->stages.push_back(Step::Stage{
          .start =
              [this, sharedLanes](metal::CommandCompletion stageCompletion) {
                std::vector<NemoChonk::LaneSubmit> batch;
                batch.reserve(sharedLanes->size());
                for (const auto &entry : *sharedLanes) {
                  batch.push_back({entry.lane, entry.tokens, entry.last, entry.pages, 0u, {}, 0u, entry.requestId,
                                   entry.pageTableRevision, entry.pageTableFirstChanged});
                }
                return model_.submitBatch(batch, std::move(stageCompletion), NemoChonk::Phase::Prefill);
              },
          .complete =
              [this, sharedLanes, finalStage](std::vector<ModelStepResult> &results) {
                for (auto &entry : *sharedLanes) {
                  model_.finishStep(entry.lane);
                  auto &r = results[entry.resultIndex];
                  if (entry.captureSlot) {
                    model_.captureState(entry.lane, entry.captureSlot->bytes);
                    r.capturedStates.push_back(std::make_shared<NemoCompositeState>(std::move(entry.captureSlot)));
                  }
                  if (finalStage && entry.last) {
                    auto &s = *sequences_.at(entry.requestId);
                    if (!s.scoreTokens.empty()) {
                      const auto rowLogits = model_.logits(entry.lane);
                      for (auto token : s.scoreTokens) r.scoreLogits.push_back(rowLogits[token]);
                      r.finished = true;
                    }
                  }
                }
              },
      });
    };

    // Enqueue any mid-command state capture boundaries as async stages so the
    // native event loop stays responsive to status probes throughout long
    // streamed prefill commands.
    for (;;) {
      std::vector<StageLane> subLanes;
      for (size_t i = 0; i < items.size(); ++i) {
        const auto &item = items[i];
        const uint32_t endPos = item.logicalPosition + item.tokenCount;
        if (capIdx[i] >= item.stateCaptures.size() || item.stateCaptures[capIdx[i]].tokens >= endPos) continue;
        const auto &cap = item.stateCaptures[capIdx[i]];
        const uint32_t targetOff = cap.tokens - item.logicalPosition;
        if (targetOff <= cursor[i]) throw std::logic_error("unordered prefill state capture boundary");
        const auto *res = dynamic_cast<const NemoStateReservation *>(cap.reservation.get());
        if (!res) throw std::logic_error("invalid resident state reservation");
        const uint32_t lane = *sequences_.at(item.requestId)->lane;
        const auto slice = item.inputTokens.subspan(cursor[i], targetOff - cursor[i]);
        subLanes.push_back({i, item.requestId, lane, std::vector<uint32_t>(slice.begin(), slice.end()),
                            std::vector<uint32_t>(item.pageTable.begin(), item.pageTable.end()), item.pageTableRevision,
                            item.pageTableFirstChanged, false, res->slot});
        cursor[i] = targetOff;
        ++capIdx[i];
      }
      if (subLanes.empty()) break;
      enqueueStage(std::move(subLanes), false);
    }

    std::vector<StageLane> finalLanes;
    finalLanes.reserve(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      const auto &item = items[i];
      auto &s = *sequences_.at(item.requestId);
      const uint32_t lane = *s.lane;
      const uint32_t remaining = item.tokenCount - cursor[i];
      const bool last = item.logicalPosition + item.tokenCount == s.prefill;
      std::shared_ptr<NemoStateSlot> endSlot;
      if (capIdx[i] < item.stateCaptures.size()) {
        const auto &cap = item.stateCaptures[capIdx[i]];
        if (cap.tokens != item.logicalPosition + item.tokenCount || capIdx[i] + 1 != item.stateCaptures.size())
          throw std::logic_error("unexpected trailing prefill state capture");
        const auto *res = dynamic_cast<const NemoStateReservation *>(cap.reservation.get());
        if (!res) throw std::logic_error("invalid resident state reservation");
        endSlot = res->slot;
      }
      const auto slice = item.inputTokens.subspan(cursor[i], remaining);
      finalLanes.push_back({i, item.requestId, lane, std::vector<uint32_t>(slice.begin(), slice.end()),
                            std::vector<uint32_t>(item.pageTable.begin(), item.pageTable.end()), item.pageTableRevision,
                            item.pageTableFirstChanged, last, std::move(endSlot)});
      if (last && s.scoreTokens.empty() && s.constrained && s.mask.empty())
        step->results[i].nextDecodeStage = DecodeStage::ApplyInitialMask;
    }
    enqueueStage(std::move(finalLanes), true);
    step->hadAnyCommand = true;
    step->startNextStage();
    return step;
  }

  struct ContinuingLane {
    size_t itemIndex;
    uint64_t requestId;
    uint32_t lane;
  };
  struct DecodeEntry {
    size_t resultIndex;
    uint64_t requestId;
    uint32_t lane;
    uint32_t count;
    bool gpuArgmax;
    bool gpuFilter;
    bool sampled;
    uint32_t matchLength;
    bool workspace;
    bool isDFlash;
    MtpTree tree;
  };
  std::vector<ContinuingLane> continuing;
  continuing.reserve(items.size());
  for (size_t i = 0; i < items.size(); ++i) {
    const auto &item = items[i];
    auto &s = *sequences_.at(item.requestId);
    const uint32_t lane = *s.lane;
    auto &result = step->results[i];
    if (s.constrained && s.mask.empty()) throw std::logic_error("target decode without a mask");
    std::optional<uint32_t> token;
    if (s.pendingToken) {
      token = *s.pendingToken;
      s.pendingToken.reset();
    } else {
      token = s.sample(model_.logits(lane));
    }
    s.mask.clear();
    if (!token) {
      result.failure = "no token satisfies the output constraint";
    } else if (*token == kEnd) {
      result.finished = true;
    } else {
      s.accept(*token, result);
      if (s.generated == s.limit) {
        result.outputTokensWithoutKv = 1;
      } else {
        continuing.push_back({i, item.requestId, lane});
        if (s.constrained) result.nextDecodeStage = DecodeStage::ApplyInitialMask;
      }
    }
  }
  const uint32_t activeLanes = static_cast<uint32_t>(continuing.size());
  const bool externalDraft = model_.hasExternalDraft();
  bool constrained = false;
  std::array<DecodeCosts::Options, maximumLanes> options{};
  std::array<SwarmLookup::Match, maximumLanes> matches{};
  std::array<MtpTree, maximumLanes> trees{};
  std::array<std::array<uint32_t, DecodeCosts::kBlockRows>, maximumLanes> lookupTokens;
  for (uint32_t i = 0; i < activeLanes; ++i) {
    const auto &c = continuing[i];
    const auto &item = items[c.itemIndex];
    auto &s = *sequences_.at(c.requestId);
    constrained |= s.constrained;
    const uint32_t usedNow = model_.length(c.lane);
    const uint32_t pageCap = std::min<uint32_t>(
        static_cast<uint32_t>(item.pageTable.size()) * kv::kPageTokens, model_.context());
    if (pageCap <= usedNow + 1 || s.limit <= s.generated) continue;
    const uint32_t room = std::min(pageCap - usedNow - 1, s.limit - s.generated);
    if (externalDraft) {
      const uint32_t cap = s.externalProposals(activeLanes, room);
      for (uint32_t j = 0; j < cap; ++j) options[i].draftSpine.append(s.dflash.primary(j));
      if (dflashTree_ && cap > 1) {
        trees[i] = s.dflash.tree(cap);
        options[i].offerBranches(trees[i]);
      }
    } else if (model_.hasPredictor() && s.predicts()) {
      const uint32_t cap = std::min(room, NemoChonk::predictionDepth);
      trees[i] = mtpBudget_.plan(s.mtp, s.sampling.temperature > 0, cap);
      options[i].offer(trees[i]);
    }
    if (!s.predicts(DecodeCosts::kBlockRows) || s.hasPenalties()) continue;
    const uint32_t cap = std::min(room, NemoChonk::maxExternalProposals);
    const auto price = [&](DecodeCosts::Chain &chain, const LookupAcceptance &acceptance, uint32_t length,
                           std::span<const uint32_t> tokens) {
      if (length < kLookupMatch) return;
      for (const uint32_t token : tokens) {
        if (token == kEnd || s.stopsThinking(token) || !s.tokenAllowed(token)) break;
        chain.append(acceptance.rate(s.sampling.temperature > 0, length, chain.count, LookupAgreement::Unknown));
      }
    };
    const auto local = s.lookup.proposals(cap);
    price(options[i].lookup, lookupAcceptance_, s.lookup.match().length, local);
    auto &match = matches[i];
    match = workspace_.lookup(c.lane, s.lookup.tokens(), item.lookupPage, [this](uint32_t lane) {
      return sequences_.at(*laneOwner_[lane])->lookup.tokens();
    });
    const auto shared = match.proposals().first(std::min(cap, match.count));
    if (!options[i].lookup.count || !std::ranges::equal(local, shared))
      price(options[i].workspace, workspaceAcceptance_, match.length, shared);
  }
  const auto choice = rowCosts_.choose({options.data(), activeLanes}, commandRows_, constrained,
                                       plan.cycleBoundMilliseconds);
  std::vector<NemoChonk::LaneSubmit> batch;
  std::vector<DecodeEntry> active;
  batch.reserve(activeLanes);
  active.reserve(activeLanes);
  for (uint32_t i = 0; i < activeLanes; ++i) {
    const auto &c = continuing[i];
    const auto &item = items[c.itemIndex];
    auto &s = *sequences_.at(c.requestId);
    const auto [totalProps, source] = choice.picks[i];
    const bool workspace = source == DecodeCosts::Source::Workspace;
    const bool lookup = workspace || source == DecodeCosts::Source::Local;
    const uint32_t count = lookup ? 0u : totalProps;
    const uint32_t extCount = lookup ? totalProps : 0u;
    std::span<const uint32_t> submitTokens = step->results[c.itemIndex].outputTokens;
    if (lookup) {
      const auto copy = workspace ? matches[i].proposals() : s.lookup.proposals(extCount);
      lookupTokens[i][0] = submitTokens.front();
      std::copy_n(copy.begin(), extCount, lookupTokens[i].begin() + 1);
      submitTokens = std::span(lookupTokens[i]).first(1u + extCount);
    }
    NemoChonk::DraftOptions draftOptions{};
    if (count && (!externalDraft || source == DecodeCosts::Source::Tree)) {
      // Keep the compact walk for sampling. All-primary ranks use contiguous KV and scans.
      draftOptions.tree = source == DecodeCosts::Source::Tree ? trees[i] : trees[i].spine(count);
      draftOptions.tree.count = count + 1;
    }
    const auto &tree = draftOptions.tree;
    const uint32_t lookahead = (tree.count ? tree.passes() : totalProps) + 1;
    const bool gpuArgmax = s.usesGpuVerifyArgmax(lookahead);
    const bool gpuFilter = s.usesGpuLogitFilter(lookahead);
    const bool sampled = totalProps > 0 && s.sampling.temperature > 0.0;
    if (gpuArgmax || gpuFilter || sampled) draftOptions.allowMask = s.allowMask();
    if (gpuFilter || sampled) draftOptions.invTemperature = static_cast<float>(1.0 / s.sampling.temperature);
    if (gpuFilter) {
      draftOptions.filterCutoffOffset = s.cutoffOffset();
      // With no cutoff the whole vocabulary would overflow the GPU candidate
      // list. Sample directly from the verify logits, without copying them.
      draftOptions.gpuFilterLogits = s.sampling.minP > 0;
    }
    if (sampled && !lookup) {
      draftOptions.seed = s.random();
      draftOptions.minP = s.sampling.minP;
    }
    batch.push_back({c.lane, submitTokens, true, item.pageTable, count, draftOptions, extCount, item.requestId,
                     item.pageTableRevision, item.pageTableFirstChanged});
    const uint32_t matchLength = workspace ? matches[i].length : lookup ? s.lookup.match().length : 0u;
    active.push_back({c.itemIndex, c.requestId, c.lane, totalProps, gpuArgmax, gpuFilter, sampled, matchLength,
                      workspace, externalDraft && count > 0, tree});
  }
  if (!batch.empty()) {
    step->command = model_.submitBatch(batch, std::move(completion), NemoChonk::Phase::Decode);
    step->finish = [this, active = std::move(active), choice, constrained,
                    started = step->started](std::vector<ModelStepResult> &results) {
      const auto lanes = static_cast<uint32_t>(active.size());
      uint32_t tokens = lanes;
      bool failed = false;
      for (const auto &e : active) {
        auto &s = *sequences_.at(e.requestId);
        auto &r = results[e.resultIndex];
        if (!e.count) {
          if (e.gpuArgmax) {
            model_.finishStep(e.lane, false);
            const uint32_t next = model_.verifiedArgmax(0, e.lane);
            if (next == UINT32_MAX) r.failure = "no finite verification token";
            else s.pendingToken = next;
          } else if (e.gpuFilter) {
            const auto next = s.sampleFast(model_.verifiedFiltered(0, e.lane), model_.verifiedLogits(0, e.lane));
            if (!next) r.failure = "no token satisfies the output constraint";
            else s.pendingToken = *next;
            model_.finishStep(e.lane, false);
          } else {
            model_.finishStep(e.lane, true);
          }
          failed |= !r.failure.empty();
          continue;
        }
        const uint32_t verifyLimit = e.isDFlash ? model_.dflashProposalCount(e.lane) : e.count;
        r.draftedTokens = verifyLimit;
        if (e.tree.count) {
          auto draw = [&](uint32_t row) -> std::optional<uint32_t> {
            if (s.generated == s.limit) return {};
            const uint32_t depth = e.tree.rows[row].depth;
            const uint32_t primary = e.tree.child(row, 0);
            const bool hasPrimary = primary < e.tree.count;
            const auto dist = hasPrimary && (!e.isDFlash || e.sampled)
                                  ? model_.proposalDist(e.isDFlash ? primary - 1 : depth, e.lane)
                                  : NemoProposalDist{};
            std::optional<uint32_t> next;
            if (e.sampled && hasPrimary)
              next = s.verifySparseSampled(model_.verifiedLogits(row, e.lane), model_.verifiedFiltered(row, e.lane),
                                           dist).token;
            else if (e.gpuArgmax) next = model_.verifiedArgmax(row, e.lane);
            else if (e.gpuFilter)
              next = s.sampleFast(model_.verifiedFiltered(row, e.lane), model_.verifiedLogits(row, e.lane));
            else next = s.sample(model_.verifiedLogits(row, e.lane));
            if (!next || *next == UINT32_MAX) {
              r.failure = "no finite verification token";
              return {};
            }
            if (hasPrimary && e.isDFlash) {
              const uint32_t sibling = e.tree.child(row, 1);
              std::optional<bool> siblingHit;
              if (sibling < e.tree.count) siblingHit = *next == model_.proposal(sibling - 1, e.lane);
              s.dflash.observe(depth, *next == model_.proposal(primary - 1, e.lane), siblingHit);
            } else if (hasPrimary) {
              mtpBudget_.observe(s.mtp, e.sampled, e.tree, row, *next, dist.candidates, dist.probs);
            }
            return next;
          };
          auto proposal = [&](uint32_t row) { return model_.proposal(row - 1, e.lane); };
          const auto walk = e.tree.walk(draw, proposal, [&](uint32_t next) {
            if (next == kEnd || s.stopsThinking(next)) return false;
            s.accept(next, r);
            ++r.acceptedDraftTokens;
            return true;
          });
          if (walk.bonus == kEnd) r.finished = true;
          else s.pendingToken = walk.bonus;
          model_.commit(walk.terminal, e.lane, false);
          tokens += r.acceptedDraftTokens;
          failed |= !r.failure.empty();
          continue;
        }
        bool copyBonusLogits = true;
        if (e.gpuArgmax) {
          copyBonusLogits = false;
          uint32_t j = 0;
          for (; j < verifyLimit; ++j) {
            const uint32_t next = model_.verifiedArgmax(j, e.lane);
            if (next == UINT32_MAX) {
              r.failure = "no finite verification token";
              break;
            }
            if (next == kEnd) {
              r.finished = true;
              break;
            }
            // Stop speculation at </think> so the next step runs with the
            // updated non-thinking allowMask (disabling </think>, enabling tools).
            const uint32_t propToken = model_.proposal(j, e.lane);
            if (s.stopsThinking(next) || next != propToken) {
              s.pendingToken = next;
              break;
            }
            s.accept(next, r);
            ++r.acceptedDraftTokens;
          }
          if (j == verifyLimit) {
            const uint32_t bonus = model_.verifiedArgmax(verifyLimit, e.lane);
            if (bonus == UINT32_MAX) r.failure = "no finite verification token";
            else s.pendingToken = bonus;
          }
        } else if (e.sampled) {
          uint32_t j = 0;
          for (; j < verifyLimit; ++j) {
            const auto ver =
                e.matchLength
                    ? s.verifyLookupSampled(model_.verifiedLogits(j, e.lane), model_.proposal(j, e.lane),
                                            model_.verifiedFiltered(j, e.lane))
                    : s.verifySparseSampled(model_.verifiedLogits(j, e.lane), model_.verifiedFiltered(j, e.lane),
                                            model_.proposalDist(j, e.lane));
            if (!ver.token) {
              r.failure = "no finite verification token";
              break;
            }
            if (!ver.accepted) {
              s.pendingToken = *ver.token;
              copyBonusLogits = false;
              break;
            }
            if (*ver.token == kEnd) {
              r.finished = true;
              copyBonusLogits = false;
              break;
            }
            if (s.stopsThinking(*ver.token)) {
              s.pendingToken = *ver.token;
              copyBonusLogits = false;
              break;
            }
            s.accept(*ver.token, r);
            ++r.acceptedDraftTokens;
          }
          if (j == verifyLimit && e.gpuFilter) {
            const auto bonus = s.sampleFast(model_.verifiedFiltered(verifyLimit, e.lane),
                                            model_.verifiedLogits(verifyLimit, e.lane));
            if (!bonus) r.failure = "no finite verification token";
            else s.pendingToken = *bonus;
            copyBonusLogits = false;
          }
        } else {
          for (uint32_t j = 0; j < verifyLimit; ++j) {
            const auto next = s.sample(model_.verifiedLogits(j, e.lane));
            if (!next) {
              r.failure = "no finite verification token";
              break;
            }
            if (*next == kEnd) {
              r.finished = true;
              break;
            }
            if (*next != model_.proposal(j, e.lane)) break;
            s.accept(*next, r);
            ++r.acceptedDraftTokens;
          }
        }
        if (r.failure.empty() && !r.finished) {
          const uint32_t kept = r.acceptedDraftTokens;
          if (e.matchLength) {
            std::array<LookupAgreement, NemoChonk::maxExternalProposals> agreement;
            agreement.fill(LookupAgreement::Unknown);
            auto &acceptance = e.workspace ? workspaceAcceptance_ : lookupAcceptance_;
            acceptance.observe(e.sampled, e.matchLength, std::span(agreement).first(verifyLimit), kept);
          } else if (e.isDFlash && verifyLimit) {
            for (uint32_t j = 0; j < verifyLimit && j <= kept; ++j) s.dflash.observe(j, j < kept);
          }
        }
        model_.commit(r.acceptedDraftTokens, e.lane, copyBonusLogits);
        tokens += r.acceptedDraftTokens;
        failed |= !r.failure.empty();
      }
      if (!failed) {
        const double ms = awakeMilliseconds() - started;
        rowCosts_.observe(lanes, constrained, choice, tokens, ms);
        if (choice.milliseconds > 0.0) {
          auto &residual = telemetry_.stepResidualMilliseconds[lanes - 1];
          const double error = ms - choice.milliseconds;
          residual = residual ? *residual + 0.25 * (error - *residual) : error;
        }
      }
    };
  }
  return step;
}

} // namespace splash::model
