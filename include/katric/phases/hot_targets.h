// Hot-target replication (`--replicate-hot-targets F`, DiTriC without
// contraction): a rank whose handling work in the global phase is above F times
// the average sends the out-neighborhoods N+(u) of its heaviest targets u to
// the ranks of u's remote in-neighbors. There, the intersection N+(v) ∩ N+(u)
// for each in-neighbor v runs at v's rank (in the send loop), and u is left out
// of v's messages; u's rank skips it when handling. Each triangle (v, u, w) is
// still found once: at u's rank if u is not replicated, at v's rank otherwise.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <mpi.h>
#include <dstl/sparse_alltoall.hpp>
#include <kamping/v2/p2p/mrecv.hpp>
#include <kassert/kassert.hpp>

#include "katric/caliper.h"
#include "katric/config.h"
#include "katric/graph/graph.h"
#include "katric/message_tags.h"

namespace katric {

/// The targets this rank replicates: a flag per local vertex, and for each
/// replicated vertex the ranks of its remote in-neighbors. Empty when off.
struct HotTargets {
  std::vector<bool> replicated;  // per local index; empty when off
  std::vector<std::pair<std::size_t, std::vector<int>>> destinations;

  [[nodiscard]] auto is_replicated(std::size_t local_index) const -> bool {
    return !replicated.empty() && replicated[local_index];
  }
};

/// Selection (region `hot_targets`), on the undirected graph after the degree
/// exchange, before the orientation by `key` (the in-edges are dropped then).
/// A local vertex u's handling work is (remote in-neighbors) x d+(u): the
/// elements of N+(u) intersected per message that targets u (`wedge_checks` of
/// the global phase). A rank above `factor` x the average replicates its
/// targets by decreasing work until it is not. Collective. Counters:
/// `hot_target_rank_work` (before), `hot_targets`, `hot_target_moved_work`,
/// `hot_target_destinations` (replicas to send).
template <typename Key>
auto select_hot_targets(graph::Graph const& G, Config const& conf,
                        Key const& key) -> HotTargets {
  HotTargets hot;
  if (conf.hot_target_factor <= 0.0) {
    return hot;
  }
  if (conf.contraction) {
    throw std::invalid_argument(
        "--replicate-hot-targets needs DiTriC (no --contraction)");
  }
  CALI_CXX_MARK_SCOPE("hot_targets");
  std::size_t const n = G.num_local_vertices();
  std::vector<std::uint64_t> work(n, 0);
  std::uint64_t rank_work = 0;
  for (graph::VertexHandle const u : G.local_vertices()) {
    auto const key_u = key(u);
    std::uint64_t out = 0;
    std::uint64_t remote_in = 0;
    for (graph::VertexHandle const x : G.local_neighbors(u)) {
      if (key_u < key(x)) {
        ++out;
      } else if (G.is_ghost(x)) {
        ++remote_in;
      }
    }
    work[G.to_local_index(u)] = remote_in * out;
    rank_work += remote_in * out;
  }
  std::uint64_t total_work = 0;
  MPI_Allreduce(&rank_work, &total_work, 1, MPI_UINT64_T, MPI_SUM,
                G.comm().mpi_handle());
  double const limit = conf.hot_target_factor *
                       static_cast<double>(total_work) /
                       static_cast<double>(G.comm().size());
  hot.replicated.assign(n, false);
  std::uint64_t moved_work = 0;
  std::uint64_t num_destinations = 0;
  if (static_cast<double>(rank_work) > limit) {
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::sort(order, [&](std::size_t a, std::size_t b) {
      return work[a] > work[b];
    });
    std::uint64_t remaining = rank_work;
    for (std::size_t const index : order) {
      if (static_cast<double>(remaining) <= limit || work[index] == 0) {
        break;
      }
      remaining -= work[index];
      moved_work += work[index];
      hot.replicated[index] = true;
      graph::VertexHandle const u = G.numbering().local_handle(index);
      auto const key_u = key(u);
      std::vector<int> ranks;
      for (graph::VertexHandle const x : G.local_neighbors(u)) {
        if (G.is_ghost(x) && key(x) < key_u) {
          ranks.push_back(G.owner(x));
        }
      }
      std::ranges::sort(ranks);
      ranks.erase(std::unique(ranks.begin(), ranks.end()), ranks.end());
      num_destinations += ranks.size();
      hot.destinations.emplace_back(index, std::move(ranks));
    }
  }
  profiling::counter_add("hot_target_rank_work",
                         static_cast<std::int64_t>(rank_work));
  profiling::counter_add("hot_targets",
                         static_cast<std::int64_t>(hot.destinations.size()));
  profiling::counter_add("hot_target_moved_work",
                         static_cast<std::int64_t>(moved_work));
  profiling::counter_add("hot_target_destinations",
                         static_cast<std::int64_t>(num_destinations));
  return hot;
}

/// The out-neighborhoods of other ranks' hot targets that this rank's vertices
/// point to, by target id: N+(u) as global ids, ascending.
class Replicas {
public:
  [[nodiscard]] auto empty() const -> bool { return ids_.empty(); }
  /// N+(u) if `gid` is a replicated target, else nothing.
  [[nodiscard]] auto find(graph::VertexId gid) const
      -> std::optional<std::span<graph::VertexId const>> {
    auto const it = std::ranges::lower_bound(ids_, gid);
    if (it == ids_.end() || *it != gid) {
      return std::nullopt;
    }
    auto const i = static_cast<std::size_t>(it - ids_.begin());
    return std::span<graph::VertexId const>(entries_)
        .subspan(offsets_[i], offsets_[i + 1] - offsets_[i]);
  }
  [[nodiscard]] auto contains(graph::VertexId gid) const -> bool {
    return std::ranges::binary_search(ids_, gid);
  }
  [[nodiscard]] auto size() const -> std::size_t { return ids_.size(); }
  [[nodiscard]] auto num_entries() const -> std::size_t {
    return entries_.size();
  }

  /// From the received records [u, d, N+(u)...].
  void build(std::vector<graph::VertexId> const& records) {
    std::vector<std::pair<graph::VertexId, std::size_t>> index;  // (u, pos)
    for (std::size_t pos = 0; pos < records.size();
         pos += 2 + records[pos + 1]) {
      index.emplace_back(records[pos], pos);
    }
    std::ranges::sort(index);
    ids_.reserve(index.size());
    offsets_.reserve(index.size() + 1);
    offsets_.push_back(0);
    entries_.reserve(records.size() - 2 * index.size());
    for (auto const [u, pos] : index) {
      ids_.push_back(u);
      auto const first = records.begin() + static_cast<std::ptrdiff_t>(pos + 2);
      entries_.insert(entries_.end(), first,
                      first + static_cast<std::ptrdiff_t>(records[pos + 1]));
      offsets_.push_back(entries_.size());
    }
  }

private:
  std::vector<graph::VertexId> ids_;
  std::vector<std::size_t> offsets_;
  std::vector<graph::VertexId> entries_;
};

/// After global_ids(): sends each hot target's N+(u) to its destinations (one
/// sparse all-to-all; region `replicate_hot_targets`, counters
/// `replica_entries_sent`, `replicas_received`, `replica_entries_received`).
/// Collective when `--replicate-hot-targets` is on.
inline auto replicate_hot_targets(graph::Graph const& G,
                                  Config const& conf,
                                  HotTargets const& hot) -> Replicas {
  Replicas replicas;
  if (conf.hot_target_factor <= 0.0) {
    return replicas;
  }
  CALI_CXX_MARK_SCOPE("replicate_hot_targets");
  auto const size = static_cast<std::size_t>(G.comm().size());
  std::vector<std::vector<graph::VertexId>> buffers(size);
  std::size_t sent = 0;
  for (auto const& [index, ranks] : hot.destinations) {
    graph::VertexHandle const u = G.numbering().local_handle(index);
    auto const neighbors = G.global_neighbors(u);
    for (int const rank : ranks) {
      auto& buffer = buffers[static_cast<std::size_t>(rank)];
      buffer.push_back(G.global_id(u));
      buffer.push_back(neighbors.size());
      buffer.insert(buffer.end(), neighbors.begin(), neighbors.end());
      sent += neighbors.size();
    }
  }
  std::vector<std::pair<int, std::span<graph::VertexId const>>> messages;
  for (std::size_t rank = 0; rank < size; ++rank) {
    if (!buffers[rank].empty()) {
      messages.emplace_back(static_cast<int>(rank),
                            std::span<graph::VertexId const>(buffers[rank]));
    }
  }
  std::vector<graph::VertexId> records;
  std::vector<graph::VertexId> part;
  dstl::sparse_alltoall(
      dstl::sparse_alltoall_algorithm::nbx, messages,
      [&](kamping::v2::probe_result probe) {
        part.resize(static_cast<std::size_t>(probe.count<graph::VertexId>().value()));
        kamping::v2::mrecv(std::span<graph::VertexId>(part), std::move(probe));
        records.insert(records.end(), part.begin(), part.end());
      },
      MessageTag::HotTargetReplicas, G.comm());
  replicas.build(records);
  profiling::counter_add("replica_entries_sent", static_cast<std::int64_t>(sent));
  profiling::counter_add("replicas_received",
                         static_cast<std::int64_t>(replicas.size()));
  profiling::counter_add("replica_entries_received",
                         static_cast<std::int64_t>(replicas.num_entries()));
  return replicas;
}

}  // namespace katric
