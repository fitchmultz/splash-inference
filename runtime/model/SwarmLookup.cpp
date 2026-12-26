#include "model/SwarmLookup.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace splash::model {
namespace {

constexpr uint32_t kPage = kv::kPageTokens, kHistory = LookupIndex::kLongestMatch;
constexpr uint32_t kCachedSets = 57344, kLiveSets = 512, kWays = 8;
constexpr uint32_t kLanes = NemoChonk::maximumLanes;
static_assert(kPage == 32 && kHistory == 64 && SwarmLookup::kCopy == 7 && NemoChonk::maximumContext <= 1u << 20);
static_assert((kHistory + SwarmLookup::kCopy + 2 * (kPage - 1)) / kPage <= 4);

bool text(uint32_t token) noexcept {
  return token >= NemoChonk::firstTextToken && token < NemoChonk::vocabulary;
}

// Hashes select a set, never a match. Include both halves of the salt to keep unrelated tenants out of hot sets.
uint32_t fingerprint(CacheSalt salt, std::span<const uint32_t> key) noexcept {
  uint64_t hash = salt.lo ^ std::rotl(salt.hi, 29) ^ 0x9e3779b97f4a7c15ULL;
  for (uint32_t token : key) hash = (hash ^ token) * 0xbf58476d1ce4e5b9ULL;
  hash = (hash ^ (hash >> 30)) * 0x94d049bb133111ebULL;
  return static_cast<uint32_t>(hash ^ (hash >> 32)) & 0x7fffffff;
}

// Cached: owner is the block of the LAST continuation token, offset its position in the page. Thus even copies
// spanning a page need only parent links. Live: owner is the lane generation, offset the absolute FIRST copy token.
struct Record {
  CacheSalt salt;
  uint64_t owner;
  uint64_t hash : 31;
  uint64_t offset : 20;
  uint64_t count : 3;
  uint64_t history : 6; // contiguous text before the copy, minus one
  uint64_t rank : 4;    // insertion order across both sets, independent of LRU

  [[nodiscard]] bool matches(uint32_t tag, CacheSalt scope) const noexcept {
    return owner && hash == tag && salt == scope;
  }
};
using Set = std::array<Record, kWays>;
static_assert(sizeof(Record) == 32 && sizeof(Set) == 256);

void promote(Set &set, size_t way) {
  std::rotate(set.begin(), set.begin() + way, set.begin() + way + 1);
}

} // namespace

struct SwarmLookup::Tables {
  std::array<Set, kCachedSets> cached;
  std::array<Set, kLiveSets> live;

  void insert(Record record, bool tail) {
    auto &pages = cached[record.hash % kCachedSets];
    auto &tails = live[record.hash % kLiveSets];
    auto &set = tail ? tails : pages;
    size_t way = kWays - 1;
    for (size_t i = 0; i < kWays; ++i) {
      const auto &old = set[i];
      if (!old.owner) way = i;
      if (old.owner == record.owner && old.offset == record.offset && (tail || old.count == record.count)) {
        way = i;
        break;
      }
    }
    set[way] = record;
    promote(set, way);
    // Compress gaps left by evictions. Only equal tags share an order across the two sets.
    unsigned ranks = 0;
    const auto peers = [&](auto visit) {
      for (auto *bucket : {&pages, &tails})
        for (auto &other : *bucket)
          if (&other != &set.front() && other.matches(record.hash, record.salt)) visit(other);
    };
    peers([&](const Record &other) { ranks |= 1u << other.rank; });
    if (ranks) peers([&](Record &other) { other.rank = 1 + std::popcount(ranks & ((1u << other.rank) - 1)); });
  }
};

SwarmLookup::SwarmLookup() {
  static_assert(sizeof(Tables::cached) == 14u << 20 && sizeof(Tables::live) == 128u << 10);
  static_assert(sizeof(Tables) + sizeof(SwarmLookup) <= 15u << 20);
}
SwarmLookup::~SwarmLookup() = default;

void SwarmLookup::reset(uint32_t lane, const ModelRequest &request) {
  const uint32_t imageEnd = request.images.empty() ? 0 : static_cast<uint32_t>(request.images.back().end());
  lanes_[lane] = {request.cacheSalt, ++generation_ * kLanes + lane, request.restoredTokens, imageEnd};
}

void SwarmLookup::close(uint32_t lane) noexcept { lanes_[lane] = {}; }

void SwarmLookup::clear() noexcept {
  tables_.reset();
  lanes_ = {};
}

void SwarmLookup::publish(uint32_t lane, std::span<const uint32_t> tokens, std::span<const uint64_t> blocks,
                          std::span<const ImageSpan> images) {
  auto &source = lanes_[lane];
  if (!source.handle || tokens.size() < source.committed || tokens.size() > NemoChonk::maximumContext ||
      blocks.size() != tokens.size() / kPage)
    throw std::logic_error("invalid committed lookup history");
  const auto size = static_cast<uint32_t>(tokens.size());
  const uint32_t before = std::exchange(source.committed, size);
  if (size == before || size <= kKey) return;
  if (!tables_) tables_ = std::make_unique<Tables>();
  const uint32_t oldSeal = before / kPage * kPage, seal = size / kPage * kPage;
  // Sealing a page retires its live keys in O(1). Keep copies that now extend from it into the new tail.
  if (seal != oldSeal) source.handle = ++generation_ * kLanes + lane;
  const uint32_t changed = seal != oldSeal ? oldSeal : before;
  // The first changed token could be the last of a seven-token copy.
  const uint32_t first = changed >= kCopy ? changed + 1 - kCopy : 0;
  uint32_t at = first > kHistory ? first - kHistory : 0;
  auto image = std::lower_bound(images.begin(), images.end(), at,
                                [](const ImageSpan &span, uint32_t pos) { return span.end() <= pos; });
  while (at < size) {
    if (image != images.end() && image->offset <= at) {
      at = static_cast<uint32_t>(image->end());
      ++image;
      continue;
    }
    if (!text(tokens[at])) {
      ++at;
      continue;
    }
    const uint32_t start = at, limit = image == images.end() ? size : std::min(size, image->offset);
    while (at < limit && text(tokens[at])) ++at;
    for (uint32_t i = std::max(first, start + kKey); i < at; ++i) {
      const uint32_t end = std::min(at, i + kCopy);
      if (end <= changed) continue;
      const uint32_t hash = fingerprint(source.salt, tokens.subspan(i - kKey, kKey));
      const uint32_t history = std::min(kHistory, i - start) - 1;
      if (seal != oldSeal && i < seal) {
        const uint32_t last = std::min(end, seal) - 1;
        tables_->insert({source.salt, blocks[last / kPage], hash, last % kPage, last + 1 - i, history, 0}, false);
      }
      if (end > seal)
        tables_->insert({source.salt, source.handle, hash, i, end - i, history, 0}, true);
    }
  }
}

SwarmLookup::Match SwarmLookup::lookup(uint32_t lane, std::span<const uint32_t> query, const LookupPageReader &page,
                                       const LiveReader &live) {
  const auto &target = lanes_[lane];
  if (!tables_ || !target.handle || query.size() < target.imageEnd + kKey) return {};
  uint32_t length = 0;
  while (length < kHistory && length < query.size() - target.imageEnd && text(query[query.size() - length - 1]))
    ++length;
  if (length < kKey) return {};
  const uint32_t hash = fingerprint(target.salt, query.last(kKey));
  Match best;
  std::tuple<uint32_t, uint32_t, int> bestScore{};
  size_t winner = 0;
  auto &pages = tables_->cached[hash % kCachedSets];
  auto &tails = tables_->live[hash % kLiveSets];
  for (size_t way = 0; way < 2 * kWays; ++way) {
    const bool tail = way >= kWays;
    auto &record = (tail ? tails : pages)[way % kWays];
    if (!record.matches(hash, target.salt)) continue;
    const uint32_t history = std::min(length, static_cast<uint32_t>(record.history) + 1u);
    const uint32_t count = record.count;
    std::array<uint32_t, kHistory + kCopy> buffer;
    std::span<const uint32_t> window;
    if (tail) {
      const uint32_t id = record.owner % kLanes;
      const auto &source = lanes_[id];
      if (source.handle != record.owner) {
        record.owner = 0;
        continue;
      }
      if (id == lane || record.offset + count > source.committed) continue;
      const auto tokens = live(id);
      if (tokens.size() < source.committed) continue;
      window = tokens.subspan(record.offset - history, history + count);
    } else {
      if (!page) continue;
      uint64_t block = record.owner;
      uint32_t remaining = history + count, end = record.offset + 1;
      while (remaining && block) {
        const auto key = page(block);
        if (key.tokens.size() != kPage) break;
        const uint32_t take = std::min(remaining, end);
        remaining -= take;
        std::copy_n(key.tokens.data() + end - take, take, buffer.data() + remaining);
        block = key.parent;
        end = kPage;
      }
      if (remaining) {
        record.owner = 0;
        continue;
      }
      window = std::span(buffer).first(history + count);
    }
    uint32_t matched = 0;
    while (matched < history && query[query.size() - 1 - matched] == window[history - 1 - matched]) ++matched;
    // Reduce to one whole chain, so duplicate continuations can never add votes or extra verification rows.
    const auto score = std::tuple{matched, count, -static_cast<int>(record.rank)};
    if (matched < kKey || score <= bestScore) continue;
    best.length = matched;
    best.count = count;
    std::ranges::copy(window.last(count), best.tokens.begin());
    bestScore = score;
    winner = way;
  }
  if (best.count) promote(winner < kWays ? pages : tails, winner % kWays);
  return best;
}

} // namespace splash::model
