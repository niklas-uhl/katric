// Hot-target replication (`--replicate-hot-targets F`, DiTriC without
// contraction), per pair of a target u and a sender rank A: a rank whose load
// is above F times the average offers its targets' handling to the ranks of
// their remote in-neighbors, the pairs with the most in-neighbors on A first;
// A accepts up to its spare capacity. For an accepted pair, u's rank sends
// N+(u) to A, A intersects N+(v) ∩ N+(u) for its in-neighbors v of u in the
// send loop and leaves u out of v's messages, and u's rank skips u in messages
// from A (the owner of v). Each triangle (v, u, w) is still found once: at v's
// rank if the pair (u, owner(v)) is accepted, at u's rank otherwise.
// `--hot-target-selection hubs` selects the vertices of highest in-degree
// instead, for all sender ranks: every rank gets their out-neighborhoods, so no
// rank needs to know where a hub's in-neighbors are, and none can decline. Also
// with contraction (CETRIC): the local phases find every triangle with two
// vertices on one rank, so a hub's replica then leaves out the heads on the
// hub's own rank.
#pragma once

#include <algorithm>
#include <array>
#include <functional>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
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

/// Whether targets are replicated, on every rank alike.
inline auto replicates_hot_targets(Config const& conf) -> bool {
  return conf.hot_target_selection == HotTargetSelection::hubs ||
         conf.hot_target_factor > 0.0;
}

/// The pairs this rank hands off as a target's rank: per replicated local
/// vertex u the sender ranks that intersect for it (ascending), or for a hub
/// all ranks. Empty when off.
class HotTargets {
public:
  static constexpr std::uint32_t none =
      std::numeric_limits<std::uint32_t>::max();

  [[nodiscard]] auto empty() const -> bool { return destinations_.empty(); }
  /// Whether u's rank leaves the edge (v, u) to v's rank `sender`.
  [[nodiscard]] auto skips(std::size_t local_index, int sender) const -> bool {
    if (destinations_.empty() || slot_[local_index] == none) {
      return false;
    }
    return all_senders_ ||
           std::ranges::binary_search(destinations_[slot_[local_index]].second,
                                         sender);
  }
  [[nodiscard]] auto destinations() const
      -> std::vector<std::pair<std::size_t, std::vector<int>>> const& {
    return destinations_;
  }
  /// Adds sender `rank` for local vertex `local_index` (any order).
  void add(std::size_t num_local_vertices, std::size_t local_index, int rank) {
    add_target(num_local_vertices, local_index);
    destinations_[slot_[local_index]].second.push_back(rank);
  }
  /// Adds local vertex `local_index` for all senders (its list of ranks stays
  /// empty); not together with add().
  void add_hub(std::size_t num_local_vertices, std::size_t local_index) {
    add_target(num_local_vertices, local_index);
    all_senders_ = true;
  }
  void finish() {
    for (auto& [index, ranks] : destinations_) {
      std::ranges::sort(ranks);
    }
  }

private:
  void add_target(std::size_t num_local_vertices, std::size_t local_index) {
    if (slot_.empty()) {
      slot_.assign(num_local_vertices, none);
    }
    if (slot_[local_index] == none) {
      slot_[local_index] = static_cast<std::uint32_t>(destinations_.size());
      destinations_.emplace_back(local_index, std::vector<int>{});
    }
  }

  bool all_senders_ = false;
  std::vector<std::uint32_t> slot_;  // per local index; empty when none
  std::vector<std::pair<std::size_t, std::vector<int>>> destinations_;
};

/// One sparse all-to-all of a buffer per rank (empty: nothing sent); calls
/// `on_part(source, part)` for each received part.
template <typename OnPart>
void exchange_buffers(graph::Graph const& G,
                      std::vector<std::vector<std::uint64_t>> const& buffers,
                      MessageTag tag,
                      OnPart&& on_part) {
  std::vector<std::pair<int, std::span<std::uint64_t const>>> messages;
  for (std::size_t rank = 0; rank < buffers.size(); ++rank) {
    if (!buffers[rank].empty()) {
      messages.emplace_back(static_cast<int>(rank),
                            std::span<std::uint64_t const>(buffers[rank]));
    }
  }
  std::vector<std::uint64_t> part;
  dstl::sparse_alltoall(
      dstl::sparse_alltoall_algorithm::nbx, messages,
      [&](kamping::v2::probe_result probe) {
        int const source = probe.source();
        part.resize(static_cast<std::size_t>(probe.count<std::uint64_t>().value()));
        kamping::v2::mrecv(std::span<std::uint64_t>(part), std::move(probe));
        on_part(source, std::span<std::uint64_t const>(part));
      },
      tag, G.comm());
}

/// Selection (region `hot_targets`), on the undirected graph after the degree
/// exchange, before the orientation by `key` (the in-edges are dropped then).
/// Collective. A rank's load is target_unit x its handling work (sum over its
/// targets u of remote in-neighbors x d+(u)) + sent_element x its untrimmed
/// send volume (sum over its vertices v of d+(v) x destination ranks); units
/// as in model_cost (load_balancing.h). A rank above F x the average offers
/// pairs (u, A) with at least `--hot-target-min-in` in-neighbors of u on A,
/// most in-neighbors first, up to twice its excess; A accepts by the same order
/// while its load stays at most the average; the offering rank takes accepted
/// pairs until its excess is covered. Counters: `hot_target_load`,
/// `hot_target_offers` (sent), `hot_target_accepted` (as sender),
/// `hot_target_pairs` and `hot_target_moved_work` (as target).
template <typename Key>
auto select_hot_targets(graph::Graph const& G, Config const& conf,
                        Key const& key) -> HotTargets {
  HotTargets hot;
  if (conf.hot_target_selection != HotTargetSelection::load ||
      conf.hot_target_factor <= 0.0) {
    return hot;
  }
  if (conf.contraction) {
    throw std::invalid_argument(
        "--replicate-hot-targets needs DiTriC (no --contraction)");
  }
  CALI_CXX_MARK_SCOPE("hot_targets");
  constexpr double target_unit = 5.0;    // model_cost::target_unit
  constexpr double sent_element = 15.0;  // model_cost::sent_element
  std::size_t const n = G.num_local_vertices();
  auto const size = static_cast<std::size_t>(G.comm().size());
  std::vector<std::uint64_t> out_degree(n, 0);
  std::uint64_t handle_work = 0;
  std::uint64_t send_volume = 0;
  std::vector<int> ranks;
  for (graph::VertexHandle const u : G.local_vertices()) {
    auto const key_u = key(u);
    std::uint64_t out = 0;
    std::uint64_t remote_in = 0;
    ranks.clear();
    for (graph::VertexHandle const x : G.local_neighbors(u)) {
      if (key_u < key(x)) {
        ++out;
        if (G.is_ghost(x)) {
          ranks.push_back(G.owner(x));
        }
      } else if (G.is_ghost(x)) {
        ++remote_in;
      }
    }
    std::ranges::sort(ranks);
    auto const destinations = static_cast<std::uint64_t>(
        std::unique(ranks.begin(), ranks.end()) - ranks.begin());
    out_degree[G.to_local_index(u)] = out;
    handle_work += remote_in * out;
    send_volume += out * destinations;
  }
  double const load = target_unit * static_cast<double>(handle_work) +
                      sent_element * static_cast<double>(send_volume);
  double total_load = 0.0;
  MPI_Allreduce(&load, &total_load, 1, MPI_DOUBLE, MPI_SUM,
                G.comm().mpi_handle());
  double const average = total_load / static_cast<double>(size);
  double const excess = load - conf.hot_target_factor * average;
  // offers (u, A, in-neighbors of u on A, work), most in-neighbors first
  std::vector<std::tuple<std::size_t, int, std::uint64_t, double>> offers;
  if (excess > 0.0) {
    for (graph::VertexHandle const u : G.local_vertices()) {
      std::uint64_t const out = out_degree[G.to_local_index(u)];
      if (out == 0) {
        continue;
      }
      auto const key_u = key(u);
      ranks.clear();
      for (graph::VertexHandle const x : G.local_neighbors(u)) {
        if (G.is_ghost(x) && key(x) < key_u) {
          ranks.push_back(G.owner(x));
        }
      }
      std::ranges::sort(ranks);
      for (std::size_t i = 0; i < ranks.size();) {
        std::size_t j = i;
        while (j < ranks.size() && ranks[j] == ranks[i]) {
          ++j;
        }
        if (j - i >= conf.hot_target_min_in) {
          offers.emplace_back(G.to_local_index(u), ranks[i], j - i,
                              target_unit * static_cast<double>((j - i) * out));
        }
        i = j;
      }
    }
    std::ranges::sort(offers, [](auto const& a, auto const& b) {
      return std::pair(std::get<2>(a), std::get<3>(a)) >
             std::pair(std::get<2>(b), std::get<3>(b));
    });
    double offered = 0.0;
    std::size_t count = 0;
    while (count < offers.size() && offered < 2.0 * excess) {
      offered += std::get<3>(offers[count++]);
    }
    offers.resize(count);
  }
  // round 1: offers [u, in-neighbors, d+(u)] to the senders
  std::vector<std::vector<std::uint64_t>> buffers(size);
  for (auto const& [index, rank, in, work] : offers) {
    auto& buffer = buffers[static_cast<std::size_t>(rank)];
    buffer.push_back(G.global_id(G.numbering().local_handle(index)));
    buffer.push_back(in);
    buffer.push_back(out_degree[index]);
  }
  // received offers (in-neighbors, work, source, u)
  std::vector<std::tuple<std::uint64_t, double, int, std::uint64_t>> received;
  exchange_buffers(G, buffers, MessageTag::HotTargetOffers,
                   [&](int source, std::span<std::uint64_t const> part) {
                     for (std::size_t i = 0; i < part.size(); i += 3) {
                       received.emplace_back(
                           part[i + 1],
                           target_unit *
                               static_cast<double>(part[i + 1] * part[i + 2]),
                           source, part[i]);
                     }
                   });
  std::ranges::sort(received, std::greater<>{});
  // round 2: accepts [u] back, while this rank stays at most at the average
  for (auto& buffer : buffers) {
    buffer.clear();
  }
  double accepted_work = 0.0;
  std::size_t accepted = 0;
  for (auto const& [in, work, source, u] : received) {
    if (load + accepted_work + work > average) {
      continue;
    }
    accepted_work += work;
    ++accepted;
    buffers[static_cast<std::size_t>(source)].push_back(u);
  }
  // accepted pairs (local index, sender) of this rank's offers
  std::vector<std::pair<std::size_t, int>> taken;
  exchange_buffers(G, buffers, MessageTag::HotTargetAccepts,
                   [&](int source, std::span<std::uint64_t const> part) {
                     for (std::uint64_t const u : part) {
                       taken.emplace_back(G.to_local_index(G.handle(u)),
                                          source);
                     }
                   });
  std::ranges::sort(taken);
  double moved = 0.0;
  std::size_t pairs = 0;
  for (auto const& [index, rank, in, work] : offers) {
    if (moved >= excess) {
      break;
    }
    if (std::ranges::binary_search(taken, std::pair(index, rank))) {
      hot.add(n, index, rank);
      moved += work;
      ++pairs;
    }
  }
  hot.finish();
  profiling::counter_add("hot_target_load", static_cast<std::int64_t>(load));
  profiling::counter_add("hot_target_offers",
                         static_cast<std::int64_t>(offers.size()));
  profiling::counter_add("hot_target_accepted",
                         static_cast<std::int64_t>(accepted));
  profiling::counter_add("hot_target_pairs", static_cast<std::int64_t>(pairs));
  profiling::counter_add("hot_target_moved_work",
                         static_cast<std::int64_t>(moved));
  return hot;
}

/// The out-neighborhoods of all ranks' hubs, the same on every rank: records
/// [u, d+(u), N+(u)...] in global ids, N+(u) ascending. They do not depend on
/// the distribution, so they stay valid when the vertices move.
struct HubLists {
  bool gathered = false;
  std::vector<graph::VertexId> records;

  /// Calls `f(u, N+(u))` for every hub.
  template <typename F>
  void for_each(F&& f) const {
    for (std::size_t pos = 0; pos < records.size(); pos += 2 + records[pos + 1]) {
      f(records[pos], std::span<graph::VertexId const>(records).subspan(
                          pos + 2, records[pos + 1]));
    }
  }
};

/// `--hot-target-selection hubs` (region `hot_targets`): selects the hubs and
/// gathers their lists on every rank. `G` has its degrees; `is_out_edge(i)`
/// tells whether the i-th edge in adjacency order is an out-edge (the cost
/// function's orientation, or all of an oriented graph's). Collective. The
/// primary load balancing calls it where its ranks synchronize anyway, so no
/// rank waits for another one's graph build or local phase.
/// The hubs are all vertices of in-degree >= t, for the smallest t
/// with which the replicated lists (d+(u) entries plus a header of 2 words
/// each) fit `--hub-budget` x the average number of out-edges per rank (or
/// `--hub-budget-words` words, if set); t by
/// binary search, one allreduce per step. Counters: `hubs`, `hub_entries`
/// (their d+) and `hub_in_edges` (their in-edges) of this rank.
template <typename IsOutEdge>
auto gather_hubs(graph::Graph const& G, Config const& conf,
                 IsOutEdge const& is_out_edge) -> HubLists {
  CALI_CXX_MARK_SCOPE("hot_targets");
  MPI_Comm const comm = G.comm().mpi_handle();
  // the local vertices with in-edges, highest in-degree first
  struct Candidate {
    std::uint64_t in_degree;
    std::uint64_t out_degree;
    graph::VertexHandle vertex;
    std::size_t first_edge;  // in adjacency order
  };
  std::vector<Candidate> candidates;
  std::uint64_t num_edges = 0;
  std::size_t edge = 0;
  for (graph::VertexHandle const u : G.local_vertices()) {
    std::size_t const first_edge = edge;
    std::uint64_t out_degree = 0;
    for (std::size_t i = 0; i < G.local_neighbors(u).size(); ++i) {
      out_degree += is_out_edge(edge++) ? 1 : 0;
    }
    num_edges += out_degree;
    if (std::uint64_t const in_degree = G.undirected_degree(u) - out_degree;
        in_degree > 0) {
      candidates.push_back({in_degree, out_degree, u, first_edge});
    }
  }
  std::ranges::stable_sort(candidates, std::greater<>{}, &Candidate::in_degree);
  // volume[i]: words to replicate the first i candidates
  std::vector<std::uint64_t> volume(candidates.size() + 1, 0);
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    volume[i + 1] = volume[i] + candidates[i].out_degree + 2;
  }
  auto const num_with = [&](std::uint64_t min_in_degree) -> std::size_t {
    return static_cast<std::size_t>(
        std::ranges::partition_point(
            candidates,
            [&](auto const& c) { return c.in_degree >= min_in_degree; }) -
        candidates.begin());
  };
  std::uint64_t max_in_degree =
      candidates.empty() ? 0 : candidates[0].in_degree;
  MPI_Allreduce(MPI_IN_PLACE, &num_edges, 1, MPI_UINT64_T, MPI_SUM, comm);
  MPI_Allreduce(MPI_IN_PLACE, &max_in_degree, 1, MPI_UINT64_T, MPI_MAX, comm);
  double const budget =
      conf.hub_budget_words > 0
          ? static_cast<double>(conf.hub_budget_words)
          : conf.hub_budget * static_cast<double>(num_edges) /
                static_cast<double>(G.comm().size());
  // the smallest threshold that fits: `high` always does (no vertex)
  std::uint64_t low = 1;
  std::uint64_t high = max_in_degree + 1;
  std::uint64_t total = 0;  // the words of all ranks with threshold `high`
  while (low < high) {
    std::uint64_t const middle = low + (high - low) / 2;
    std::uint64_t words = volume[num_with(middle)];
    MPI_Allreduce(MPI_IN_PLACE, &words, 1, MPI_UINT64_T, MPI_SUM, comm);
    if (static_cast<double>(words) <= budget) {
      high = middle;
      total = words;
    } else {
      low = middle + 1;
    }
  }
  if (total > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(
        "--hub-budget: the hubs' lists exceed the 2^31 - 1 words of one "
        "allgather");
  }
  std::size_t const num_hubs = num_with(high);
  std::uint64_t in_edges = 0;
  std::vector<graph::VertexId> local;
  local.reserve(volume[num_hubs]);
  for (Candidate const& hub : std::span(candidates).first(num_hubs)) {
    in_edges += hub.in_degree;
    local.push_back(G.global_id(hub.vertex));
    local.push_back(hub.out_degree);
    auto const neighbors = G.local_neighbors(hub.vertex);
    for (std::size_t i = 0; i < neighbors.size(); ++i) {
      if (is_out_edge(hub.first_edge + i)) {
        local.push_back(G.global_id(neighbors[i]));
      }
    }
    std::ranges::sort(std::span(local).last(hub.out_degree));
  }
  int const count = static_cast<int>(local.size());
  auto const size = static_cast<std::size_t>(G.comm().size());
  std::vector<int> counts(size);
  MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
  std::vector<int> displs(size);
  std::exclusive_scan(counts.begin(), counts.end(), displs.begin(), 0);
  HubLists hubs{.gathered = true,
                .records = std::vector<graph::VertexId>(total)};
  MPI_Allgatherv(local.data(), count, MPI_UINT64_T, hubs.records.data(),
                 counts.data(), displs.data(), MPI_UINT64_T, comm);
  profiling::counter_add("hubs", static_cast<std::int64_t>(num_hubs));
  profiling::counter_add(
      "hub_entries", static_cast<std::int64_t>(volume[num_hubs] - 2 * num_hubs));
  profiling::counter_add("hub_in_edges", static_cast<std::int64_t>(in_edges));
  return hubs;
}

/// The handle of global id `gid` if it is a vertex of `G` (local or ghost).
inline auto find_handle(graph::Graph const& G, graph::VertexId gid)
    -> std::optional<graph::VertexHandle> {
  if (G.is_local_id(gid)) {
    return G.handle(gid);
  }
  auto const ghosts = G.ghosts();
  auto const ghost = std::ranges::lower_bound(
      ghosts, gid, {}, [&](graph::VertexHandle g) { return G.global_id(g); });
  if (ghost == ghosts.end() || G.global_id(*ghost) != gid) {
    return std::nullopt;
  }
  return *ghost;
}

/// This rank's hubs as hot targets: left to all senders.
inline auto own_hubs(graph::Graph const& G, HubLists const& hubs)
    -> HotTargets {
  HotTargets hot;
  hubs.for_each([&](graph::VertexId u, auto) {
    if (G.is_local_id(u)) {
      hot.add_hub(G.num_local_vertices(), G.to_local_index(G.handle(u)));
    }
  });
  return hot;
}

/// `--hot-target-diagnostics` (region `hot_target_diagnostics`, DiTriC): how
/// much of this rank's handling work replication could move, on the undirected
/// graph before the orientation by `key`, as in select_hot_targets(). A target
/// u's work is (remote in-neighbors) x d+(u); a pair (u, A) is u with its
/// in-neighbors on rank A, work c x d+(u) for c of them, volume d+(u) (N+(u)
/// sent to A once). Counters per rank: `htd_handle_work`, `htd_send_volume`
/// (untrimmed: d+(v) x destination ranks), `htd_top{1,10,100}` (work of the
/// heaviest targets), `htd_pairs_ge{2,4,16}_work` / `_volume` (pairs with at
/// least that many in-neighbors on one rank; all pairs: the handling work),
/// `htd_pairs_volume` (all pairs), `htd_max_pair_work`, `htd_targets` (with
/// remote in-neighbors).
template <typename Key>
void hot_target_diagnostics(graph::Graph const& G, Config const& conf,
                            Key const& key) {
  if (conf.contraction) {
    throw std::invalid_argument(
        "--hot-target-diagnostics needs DiTriC (no --contraction)");
  }
  CALI_CXX_MARK_SCOPE("hot_target_diagnostics");
  std::vector<std::uint64_t> target_work;
  std::uint64_t handle_work = 0;
  std::uint64_t send_volume = 0;
  std::uint64_t pairs_volume = 0;
  std::uint64_t max_pair_work = 0;
  constexpr std::array<std::uint64_t, 3> thresholds{2, 4, 16};
  std::array<std::uint64_t, 3> pair_work{};
  std::array<std::uint64_t, 3> pair_volume{};
  std::vector<int> in_ranks;
  std::vector<int> out_ranks;
  for (graph::VertexHandle const u : G.local_vertices()) {
    auto const key_u = key(u);
    std::uint64_t out = 0;
    in_ranks.clear();
    out_ranks.clear();
    for (graph::VertexHandle const x : G.local_neighbors(u)) {
      if (key_u < key(x)) {
        ++out;
        if (G.is_ghost(x)) {
          out_ranks.push_back(G.owner(x));
        }
      } else if (G.is_ghost(x)) {
        in_ranks.push_back(G.owner(x));
      }
    }
    std::ranges::sort(out_ranks);
    send_volume += out * static_cast<std::uint64_t>(
                             std::unique(out_ranks.begin(), out_ranks.end()) -
                             out_ranks.begin());
    if (in_ranks.empty() || out == 0) {
      continue;
    }
    target_work.push_back(in_ranks.size() * out);
    handle_work += in_ranks.size() * out;
    std::ranges::sort(in_ranks);
    for (std::size_t i = 0; i < in_ranks.size();) {
      std::size_t j = i;
      while (j < in_ranks.size() && in_ranks[j] == in_ranks[i]) {
        ++j;
      }
      std::uint64_t const c = j - i;
      pairs_volume += out;
      max_pair_work = std::max(max_pair_work, c * out);
      for (std::size_t t = 0; t < thresholds.size(); ++t) {
        if (c >= thresholds[t]) {
          pair_work[t] += c * out;
          pair_volume[t] += out;
        }
      }
      i = j;
    }
  }
  std::ranges::sort(target_work, std::greater<>{});
  auto const top = [&](std::size_t k) {
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < std::min(k, target_work.size()); ++i) {
      sum += target_work[i];
    }
    return static_cast<std::int64_t>(sum);
  };
  auto const add = [](char const* name, std::uint64_t value) {
    profiling::counter_add(name, static_cast<std::int64_t>(value));
  };
  add("htd_handle_work", handle_work);
  add("htd_send_volume", send_volume);
  profiling::counter_add("htd_top1", top(1));
  profiling::counter_add("htd_top10", top(10));
  profiling::counter_add("htd_top100", top(100));
  add("htd_pairs_ge2_work", pair_work[0]);
  add("htd_pairs_ge4_work", pair_work[1]);
  add("htd_pairs_ge16_work", pair_work[2]);
  add("htd_pairs_ge2_volume", pair_volume[0]);
  add("htd_pairs_ge4_volume", pair_volume[1]);
  add("htd_pairs_ge16_volume", pair_volume[2]);
  add("htd_pairs_volume", pairs_volume);
  add("htd_max_pair_work", max_pair_work);
  add("htd_targets", target_work.size());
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

/// After global_ids(): sends each hot target's N+(u) to its accepting senders
/// (one sparse all-to-all). The hubs' lists are here already (`hubs`): of them,
/// keeps those of ghosts, which this rank's vertices may point to, without
/// communication. Region `replicate_hot_targets`, counters
/// `replica_entries_sent`, `replicas_received`, `replica_entries_received`.
/// Collective with `--replicate-hot-targets` (selection load).
inline auto replicate_hot_targets(graph::Graph const& G,
                                  Config const& conf,
                                  HotTargets const& hot,
                                  HubLists const& hubs) -> Replicas {
  Replicas replicas;
  if (!replicates_hot_targets(conf)) {
    return replicas;
  }
  CALI_CXX_MARK_SCOPE("replicate_hot_targets");
  std::size_t sent = 0;
  if (conf.hot_target_selection == HotTargetSelection::hubs) {
    std::vector<graph::VertexId> records;
    hubs.for_each([&](graph::VertexId u, auto neighbors) {
      if (G.is_local_id(u) || !find_handle(G, u)) {
        return;
      }
      // with contraction, N+(u) without the heads on u's rank (a contiguous
      // part of the ascending list)
      auto skip_first = neighbors.end();
      auto skip_last = neighbors.end();
      if (conf.contraction) {
        auto const [first, last] = G.range_of(G.owner_of_id(u));
        skip_first = std::ranges::lower_bound(neighbors, first);
        skip_last = std::ranges::lower_bound(neighbors, last);
      }
      records.push_back(u);
      records.push_back(neighbors.size() -
                        static_cast<std::size_t>(skip_last - skip_first));
      records.insert(records.end(), neighbors.begin(), skip_first);
      records.insert(records.end(), skip_last, neighbors.end());
    });
    replicas.build(records);
  } else {
    auto const size = static_cast<std::size_t>(G.comm().size());
    std::vector<std::vector<graph::VertexId>> buffers(size);
    for (auto const& [index, ranks] : hot.destinations()) {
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
    std::vector<graph::VertexId> records;
    exchange_buffers(G, buffers, MessageTag::HotTargetReplicas,
                     [&](int /*source*/, std::span<std::uint64_t const> part) {
                       records.insert(records.end(), part.begin(), part.end());
                     });
    replicas.build(records);
  }
  profiling::counter_add("replica_entries_sent", static_cast<std::int64_t>(sent));
  profiling::counter_add("replicas_received",
                         static_cast<std::int64_t>(replicas.size()));
  profiling::counter_add("replica_entries_received",
                         static_cast<std::int64_t>(replicas.num_entries()));
  return replicas;
}

}  // namespace katric
