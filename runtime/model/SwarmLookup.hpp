#pragma once

#include "model/LookupProposals.hpp"
#include "model/Model.hpp"
#include "model/NemoChonk.hpp"

#include <array>
#include <functional>
#include <memory>
#include <span>

namespace splash::model {

// Owned by the engine thread. Neither a cache page nor a live lane's growing token vector is held across calls.
class SwarmLookup final {
public:
  static constexpr uint32_t kKey = 6;
  static constexpr uint32_t kCopy = NemoChonk::maxExternalProposals;
  struct Match {
    uint32_t length = 0, count = 0;
    std::array<uint32_t, kCopy> tokens{};
    [[nodiscard]] std::span<const uint32_t> proposals() const noexcept { return std::span(tokens).first(count); }
  };
  using LiveReader = std::function<std::span<const uint32_t>(uint32_t lane)>;

  SwarmLookup();
  ~SwarmLookup();
  void reset(uint32_t lane, const ModelRequest &request);
  void close(uint32_t lane) noexcept;
  void clear() noexcept;
  // Root-first block IDs cover the complete pages of committed. Revisit only the suffix that gained text.
  void publish(uint32_t lane, std::span<const uint32_t> committed, std::span<const uint64_t> blocks,
               std::span<const ImageSpan> images);
  [[nodiscard]] Match lookup(uint32_t lane, std::span<const uint32_t> query, const LookupPageReader &page,
                             const LiveReader &live);

private:
  struct Lane {
    CacheSalt salt;
    uint64_t handle = 0;
    uint32_t committed = 0, imageEnd = 0;
  };
  struct Tables;
  std::unique_ptr<Tables> tables_;
  std::array<Lane, NemoChonk::maximumLanes> lanes_{};
  uint64_t generation_ = 0;
};

} // namespace splash::model
