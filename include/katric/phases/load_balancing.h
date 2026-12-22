/*
 * Copyright (c) 2020-2023 Tim Niklas Uhl
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of
 * this software and associated documentation files (the "Software"), to deal in
 * the Software without restriction, including without limitation the rights to
 * use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
 * the Software, and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
 * FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
 * IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
 * CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

// Primary load balancing: repartitions the graph into contiguous vertex ranges of about equal cost
// (`--primary-cost-function`). Region `primary_load_balancing`.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <caliper/cali.h>
#include <dstl/redistribute.hpp>
#include <kamping/v2/collectives/allreduce.hpp>
#include <kamping/v2/collectives/bcast.hpp>
#include <kamping/v2/collectives/scan.hpp>
#include <kamping/v2/comm.hpp>
#include <kamping/v2/ops.hpp>
#include <kamping/v2/sentinels.hpp>
#include <kamping/v2/views/ref_single_view.hpp>
#include <kagen.h>
#include <kassert/kassert.hpp>
#include <mpi.h>

#include "katric/caliper.h"
#include "katric/config.h"
#include "katric/ghost_exchange.h"
#include "katric/graph/graph.h"
#include "katric/message_tags.h"
#include "katric/phases/preprocessing.h"
#include "katric/message_statistics.h"

namespace katric {

/// What this rank gets in a move of the vertices (plan_move()).
struct Move {
    std::uint64_t                                 num_edges;
    std::pair<graph::VertexId, graph::VertexId> vertex_range;
};

/// The move of redistribute(): vertex v (with `degrees[i]` edges, i its local index) goes to the rank whose share
/// [r C/p, (r+1) C/p) of the total cost C contains the cost before v (`cost[i]` is its cost). The vertices stay in
/// global-id order. Reports the message counters of the move, with `arrays` words per vertex and per edge, each in a
/// message of its own. Collective.
template <typename Degrees>
auto plan_move(Degrees const& degrees, std::span<std::size_t const> cost, std::size_t arrays,
               kamping::v2::comm_view comm) -> Move {
    auto const        size = static_cast<std::size_t>(comm.size());
    auto const        rank = static_cast<std::size_t>(comm.rank());
    std::size_t const n    = degrees.size();
    KASSERT(cost.size() == n);

    // the cost before each vertex, globally: the ranks before (one scan), then the vertices before on this rank; the
    // last rank's sum is the total
    namespace views                = kamping::v2::views;
    std::uint64_t const local_cost = std::reduce(cost.begin(), cost.end(), std::uint64_t{0});
    std::uint64_t       total      = local_cost; // inclusive prefix here, the total after the broadcast
    kamping::v2::scan(kamping::v2::inplace, views::ref_single(total), comm);
    std::vector<std::size_t> cost_before(n);
    std::exclusive_scan(cost.begin(), cost.end(), cost_before.begin(), total - local_cost);
    kamping::v2::bcast(views::ref_single(total), static_cast<int>(size) - 1, comm);
    std::size_t const per_pe_cost = std::max<std::size_t>((total + size - 1) / size, 1);

    // vertices and edges this rank sends to each rank, interleaved; and what it receives
    std::vector<std::uint64_t> send(2 * size, 0);
    for (std::size_t i = 0; i < n; ++i) {
        auto const dest = std::min(cost_before[i] / per_pe_cost, size - 1);
        send[2 * dest]++;
        send[2 * dest + 1] += degrees[i];
    }
    // kamping-v2 has no reduce-scatter yet
    std::array<std::uint64_t, 2> recv{};
    MPI_Reduce_scatter_block(send.data(), recv.data(), 2, MPI_UINT64_T, MPI_SUM, kamping::v2::handle(comm));
    std::uint64_t const recv_nodes = recv[0];
    std::uint64_t const recv_edges = recv[1];
    KASSERT(recv_edges <= static_cast<std::uint64_t>(std::numeric_limits<int>::max()));

    profiling::MessageStatistics stats;
    for (std::size_t r = 0; r < size; ++r) {
        if (r == rank) {
            stats.receive_volume = arrays * (recv_nodes + recv_edges - send[2 * r] - send[2 * r + 1]);
            continue;
        }
        stats.sent_messages += arrays * ((send[2 * r] > 0) + (send[2 * r + 1] > 0));
        stats.send_volume += arrays * (send[2 * r] + send[2 * r + 1]);
    }
    stats.report();

    // the new range starts after the vertices of the ranks before
    std::uint64_t last = recv_nodes;
    kamping::v2::scan(kamping::v2::inplace, views::ref_single(last), comm);
    return {recv_edges, {last - recv_nodes, last}};
}

/// Moves the vertices of `G` (KaGen's CSR, with their adjacency lists) so that each rank gets a contiguous range of
/// about C/p of the total cost C (plan_move()). The vertices stay in global-id order, so the move is a
/// dstl::redistribute of the degrees and of the heads. Region `redistribution`.
inline auto redistribute(kagen::Graph&& G, std::span<std::size_t const> cost, kamping::v2::comm_view comm) -> kagen::Graph {
    CALI_CXX_MARK_SCOPE("redistribution");
    std::vector<kagen::SInt> degrees(G.vertex_range.second - G.vertex_range.first);
    for (std::size_t i = 0; i < degrees.size(); ++i) {
        degrees[i] = G.xadj[i + 1] - G.xadj[i];
    }
    auto const move = plan_move(degrees, cost, 1, comm);
    kagen::Graph balanced;
    balanced.representation = kagen::GraphRepresentation::CSR;
    balanced.vertex_range   = move.vertex_range;
    std::vector<kagen::SInt> balanced_degrees(move.vertex_range.second - move.vertex_range.first);
    balanced.adjncy.resize(move.num_edges);
    auto const tag = MessageTag::LoadBalancing;
    dstl::redistribute(degrees, balanced_degrees, comm, tag);
    dstl::redistribute(G.adjncy, balanced.adjncy, comm, tag);
    balanced.xadj.resize(balanced_degrees.size() + 1, 0);
    std::inclusive_scan(balanced_degrees.begin(), balanced_degrees.end(), balanced.xadj.begin() + 1);
    return balanced;
}

/// redistribute() for `--move-out-edges`: each vertex moves with its degree and its out-edges, each out-edge with its
/// head's degree, and with its in-neighbors if `edges` has them (the message counters then count the degrees of the
/// in-neighbors, which are not sent, too). Consumes `edges`. Region `redistribution`.
inline auto redistribute(graph::OutEdges&& edges, std::span<std::size_t const> cost, kamping::v2::comm_view comm)
    -> graph::OutEdges {
    CALI_CXX_MARK_SCOPE("redistribution");
    graph::OutEdges   G         = std::move(edges);
    auto const        move      = plan_move(G.num_neighbors(), cost, 2, comm);
    std::size_t const num_nodes = move.vertex_range.second - move.vertex_range.first;
    auto const        tag       = MessageTag::LoadBalancing;
    graph::OutEdges   balanced;
    balanced.vertex_range      = move.vertex_range;
    balanced.with_in_neighbors = G.with_in_neighbors;
    balanced.degrees.resize(num_nodes);
    balanced.out_degrees.resize(num_nodes);
    dstl::redistribute(G.degrees, balanced.degrees, comm, tag);
    dstl::redistribute(G.out_degrees, balanced.out_degrees, comm, tag);
    // one array after the other, each freed once sent: less memory at the peak
    balanced.neighbors.resize(move.num_edges);
    dstl::redistribute(G.neighbors, balanced.neighbors, comm, tag);
    G.neighbors = {};
    balanced.head_degrees.resize(
        std::reduce(balanced.out_degrees.begin(), balanced.out_degrees.end(), std::size_t{0}));
    dstl::redistribute(G.head_degrees, balanced.head_degrees, comm, tag);
    return balanced;
}

/// `--primary-edge-weight` β: the split cost (1 - β) cost[i]/C + β degrees[i]/M of each local vertex (C, M: the global
/// sums of `cost` and of the degrees), scaled to integers summing to about 2^60. redistribute() by it gives each rank
/// at most about 1/p of both terms together, so at most avg/β edges and avg/(1 - β) cost (up to one vertex). If C or M
/// is 0, only the other term counts. Collective (one allreduce).
inline auto mix_in_degrees(std::span<std::size_t const> cost, std::span<graph::Degree const> degrees,
                           double edge_weight, kamping::v2::comm_view comm) -> std::vector<std::size_t> {
    std::size_t const n = degrees.size();
    KASSERT(cost.size() == n);
    std::array<std::uint64_t, 2> totals{std::reduce(cost.begin(), cost.end(), std::uint64_t{0}),
                                        std::reduce(degrees.begin(), degrees.end(), std::uint64_t{0})};
    MPI_Allreduce(MPI_IN_PLACE, totals.data(), 2, MPI_UINT64_T, MPI_SUM, kamping::v2::handle(comm));
    double const scale       = 0x1p60;
    double       cost_weight = 1.0 - edge_weight;
    if (totals[0] == 0) {
        cost_weight = 0.0;
        edge_weight = 1.0;
    } else if (totals[1] == 0) {
        cost_weight = 1.0;
        edge_weight = 0.0;
    }
    double const per_cost = totals[0] == 0 ? 0.0 : scale * cost_weight / static_cast<double>(totals[0]);
    double const per_edge = totals[1] == 0 ? 0.0 : scale * edge_weight / static_cast<double>(totals[1]);
    std::vector<std::size_t> mixed(n);
    for (std::size_t i = 0; i < n; ++i) {
        mixed[i] = static_cast<std::size_t>(per_cost * static_cast<double>(cost[i])
                                            + per_edge * static_cast<double>(degrees[i]));
    }
    return mixed;
}
/// The same with the degrees of the undirected graph `G`.
inline auto mix_in_degrees(std::span<std::size_t const> cost, kagen::Graph const& G, double edge_weight,
                           kamping::v2::comm_view comm) -> std::vector<std::size_t> {
    std::vector<graph::Degree> degrees(G.vertex_range.second - G.vertex_range.first);
    for (std::size_t i = 0; i < degrees.size(); ++i) {
        degrees[i] = G.xadj[i + 1] - G.xadj[i];
    }
    return mix_in_degrees(cost, degrees, edge_weight, comm);
}

/// The orientation by (degree, global id) of the undirected graph `G`, decided
/// once for the cost functions: whether each edge (in adjacency order) is an
/// out-edge, and each local vertex's out-degree. Needs the ghosts' degrees.
struct CostOrientation {
  std::vector<bool> is_out_edge;
  std::vector<std::uint64_t> local_out_degree;
};

inline auto cost_orientation(graph::Graph const& G) -> CostOrientation {
  using graph::VertexHandle;
  CALI_CXX_MARK_SCOPE("cost_function_evaluation");
  auto const& numbering = G.numbering();
  CostOrientation o{std::vector<bool>(G.num_local_edges()),
                    std::vector<std::uint64_t>(G.num_local_vertices(), 0)};
  auto const key = degree_key(G);
  std::size_t edge = 0;
  for (VertexHandle const v : G.local_vertices()) {
    auto const key_v = key(v);
    std::uint64_t out_degree_v = 0;
    for (VertexHandle const u : G.local_neighbors(v)) {
      bool const out = key_v < key(u);
      o.is_out_edge[edge++] = out;
      if (out) {
        ++out_degree_v;
      }
    }
    o.local_out_degree[numbering.to_local_index(v)] = out_degree_v;
  }
  return o;
}

/// The primary load balancing's cost of every local vertex
/// (`--primary-cost-function` DPD or IDPD, PATRIC's cost functions): DPD = Σ
/// over out-neighbors u of d+(v) + d+(u) (the tail-compute work), IDPD = the
/// same over in-neighbors (push), both with the orientation `o`. IOD = d-(v)
/// d+(v), the push work at the head when each message is hashed once
/// (intersection kernels hash, hash-multi: Σ over in-neighbors of d+(v));
/// it needs only the vertex's own degrees, not the ghosts' out-degrees, and
/// does not change when vertices move. `ghost_out_degree(ghost)` gives a ghost's out-degree: exchanged, or bounded
/// by its degree (for IDPD that is IDD, which needs only the degree exchange
/// and is an upper bound of IDPD per vertex). Region
/// `cost_function_evaluation`.
template <typename GhostOutDegree>
auto vertex_costs(graph::Graph const& G,
                  Config const& conf,
                  CostOrientation const& o,
                  GhostOutDegree const& ghost_out_degree)
    -> std::vector<std::size_t> {
  using graph::VertexHandle;
  CALI_CXX_MARK_SCOPE("cost_function_evaluation");
  auto const& numbering = G.numbering();
  auto const out_degree = [&](VertexHandle vertex) -> std::uint64_t {
    return numbering.is_local(vertex)
               ? o.local_out_degree[numbering.to_local_index(vertex)]
               : ghost_out_degree(vertex);
  };
  bool const over_out_edges = conf.primary_cost_function == CostFunction::DPD;
  std::vector<std::size_t> cost(G.num_local_vertices(), 0);
  std::size_t edge = 0;
  if (conf.primary_cost_function == CostFunction::IOD) {
    for (VertexHandle const v : G.local_vertices()) {
      std::size_t const index = numbering.to_local_index(v);
      std::uint64_t in_degree = 0;
      for ([[maybe_unused]] VertexHandle const u : G.local_neighbors(v)) {
        in_degree += o.is_out_edge[edge++] ? 0 : 1;
      }
      cost[index] = in_degree * o.local_out_degree[index];
    }
    return cost;
  }
  for (VertexHandle const v : G.local_vertices()) {
    std::size_t& cost_v = cost[numbering.to_local_index(v)];
    for (VertexHandle const u : G.local_neighbors(v)) {
      if (o.is_out_edge[edge++] == over_out_edges) {
        cost_v += out_degree(v) + out_degree(u);
      }
    }
  }
  return cost;
}

/// d+(u) of every hub u among this rank's vertices, else 0; by local index,
/// the ghosts after the local vertices.
inline auto hub_out_degrees(graph::Graph const& G, HubLists const& hubs)
    -> std::vector<std::uint64_t> {
  auto const& numbering = G.numbering();
  std::size_t const n = G.num_local_vertices();
  std::vector<std::uint64_t> out_degrees(n + G.num_ghosts(), 0);
  hubs.for_each([&](graph::VertexId u, auto neighbors) {
    if (auto const vertex = find_handle(G, u)) {
      std::size_t const index = numbering.is_local(*vertex)
                                    ? numbering.to_local_index(*vertex)
                                    : n + numbering.to_ghost_index(*vertex);
      out_degrees[index] = neighbors.size();
    }
  });
  return out_degrees;
}

/// Moves the hubs' handling work in the IOD costs `cost` to where it is done
/// with replicated hubs: a hub u costs nothing, each in-neighbor v of u costs
/// d+(u) more. The total stays the same. Region `cost_function_evaluation`.
inline void charge_hubs_to_senders(graph::Graph const& G,
                                   CostOrientation const& o,
                                   HubLists const& hubs,
                                   std::vector<std::size_t>& cost) {
  using graph::VertexHandle;
  CALI_CXX_MARK_SCOPE("cost_function_evaluation");
  auto const& numbering = G.numbering();
  std::size_t const n = G.num_local_vertices();
  auto const hub_out_degree = hub_out_degrees(G, hubs);
  hubs.for_each([&](graph::VertexId u, auto) {
    if (G.is_local_id(u)) {
      cost[G.to_local_index(G.handle(u))] = 0;
    }
  });
  std::size_t edge = 0;
  for (VertexHandle const v : G.local_vertices()) {
    for (VertexHandle const u : G.local_neighbors(v)) {
      if (o.is_out_edge[edge++]) {
        cost[numbering.to_local_index(v)] +=
            hub_out_degree[numbering.is_local(u)
                               ? numbering.to_local_index(u)
                               : n + numbering.to_ghost_index(u)];
      }
    }
  }
}

/// What the replicated hubs save of the global phase's volume, on the current
/// distribution (region `hub_saving`): v sends d+(v) entries to each rank with
/// a target of v (untrimmed), except, with the hubs replicated, to ranks whose
/// targets of v are all hubs. Counters `hub_send_volume` (without hubs) and
/// `hub_saved_volume`.
inline void count_hub_saving(graph::Graph const& G,
                             CostOrientation const& o,
                             HubLists const& hubs) {
  using graph::VertexHandle;
  CALI_CXX_MARK_SCOPE("hub_saving");
  auto const& numbering = G.numbering();
  std::size_t const n = G.num_local_vertices();
  auto const hub_out_degree = hub_out_degrees(G, hubs);
  auto const size = static_cast<std::size_t>(G.comm().size());
  constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
  std::vector<std::size_t> seen(size, none);       // last v with a target there
  std::vector<std::size_t> seen_other(size, none);  // ... that is no hub
  std::uint64_t volume = 0;
  std::uint64_t saved = 0;
  std::size_t edge = 0;
  for (VertexHandle const v : G.local_vertices()) {
    std::size_t const index = numbering.to_local_index(v);
    std::uint64_t ranks = 0;
    std::uint64_t ranks_other = 0;
    for (VertexHandle const u : G.local_neighbors(v)) {
      if (!o.is_out_edge[edge++] || numbering.is_local(u)) {
        continue;
      }
      auto const owner = static_cast<std::size_t>(G.owner(u));
      if (seen[owner] != index) {
        seen[owner] = index;
        ++ranks;
      }
      if (hub_out_degree[n + numbering.to_ghost_index(u)] == 0 &&
          seen_other[owner] != index) {
        seen_other[owner] = index;
        ++ranks_other;
      }
    }
    volume += ranks * o.local_out_degree[index];
    saved += (ranks - ranks_other) * o.local_out_degree[index];
  }
  profiling::counter_add("hub_send_volume", static_cast<std::int64_t>(volume));
  profiling::counter_add("hub_saved_volume", static_cast<std::int64_t>(saved));
}

/// The first global id of each rank's range if `G` were redistributed by
/// `cost` (mixed with the degrees by `--primary-edge-weight`, as
/// primary_load_balancing() does): plan_move()'s cut, without moving. A rank
/// that would get no vertex starts where the next one does. Collective (two
/// scans, a broadcast and an allreduce of p ids). Needs the ghosts' degrees.
inline auto tentative_range_starts(graph::Graph const& G, Config const& conf,
                                   std::span<std::size_t const> cost)
    -> std::vector<graph::VertexId> {
  namespace views = kamping::v2::views;
  auto const comm = G.comm();
  auto const size = static_cast<std::size_t>(comm.size());
  std::vector<std::size_t> split_cost(cost.begin(), cost.end());
  if (conf.primary_edge_weight > 0.0) {
    std::vector<graph::Degree> degrees;
    degrees.reserve(G.num_local_vertices());
    for (graph::VertexHandle const v : G.local_vertices()) {
      degrees.push_back(G.undirected_degree(v));
    }
    split_cost =
        mix_in_degrees(cost, degrees, conf.primary_edge_weight, comm);
  }
  std::uint64_t const local_cost =
      std::reduce(split_cost.begin(), split_cost.end(), std::uint64_t{0});
  std::uint64_t total = local_cost;
  kamping::v2::scan(kamping::v2::inplace, views::ref_single(total), comm);
  std::uint64_t before = total - local_cost;
  kamping::v2::bcast(views::ref_single(total), static_cast<int>(size) - 1,
                     comm);
  std::size_t const per_pe_cost =
      std::max<std::size_t>((total + size - 1) / size, 1);
  constexpr auto none = std::numeric_limits<graph::VertexId>::max();
  std::vector<graph::VertexId> start(size, none);
  std::size_t i = 0;
  for (graph::VertexHandle const v : G.local_vertices()) {
    auto const dest = std::min<std::size_t>(before / per_pe_cost, size - 1);
    start[dest] = std::min(start[dest], G.global_id(v));
    before += split_cost[i++];
  }
  static_assert(sizeof(graph::VertexId) == sizeof(std::uint64_t));
  MPI_Allreduce(MPI_IN_PLACE, start.data(), static_cast<int>(size),
                MPI_UINT64_T, MPI_MIN, kamping::v2::handle(comm));
  start[0] = 0;
  for (std::size_t r = size - 1; r-- > 0;) {
    start[r] = std::min(start[r], start[r + 1]);
  }
  return start;
}

/// `--primary-send-weight` w: w d+(v) dest(v) for every local vertex v, the
/// elements v sends in the global phase (its out-neighborhood to each of the
/// dest(v) ranks owning a cut out-neighbor), with the orientation `o`. The
/// owners are those of the current distribution, or with
/// `--tentative-send-split` those of the split by `cost` alone
/// (tentative_range_starts(); collective then; one walk over the local
/// vertices and one over the ghosts, both in global-id order). Message trimming and shared
/// neighborhoods are ignored, so it is an upper bound. Neighborhoods need
/// not be sorted: the ranks seen are marked per vertex. Empty for w = 0 and
/// for cost functions other than IDPD and IOD (push: v sends; DPD computes at
/// the tail).
/// Region `cost_function_evaluation`.
inline auto send_costs(graph::Graph const& G,
                       Config const& conf,
                       CostOrientation const& o,
                       std::span<std::size_t const> cost)
    -> std::vector<std::size_t> {
  using graph::VertexHandle;
  if (conf.primary_send_weight <= 0.0 ||
      (conf.primary_cost_function != CostFunction::IDPD &&
       conf.primary_cost_function != CostFunction::IOD)) {
    return {};
  }
  CALI_CXX_MARK_SCOPE("cost_function_evaluation");
  auto const& numbering = G.numbering();
  // with --tentative-send-split: the rank of every local vertex and ghost
  // (by handle) under the tentative split, in one walk over each, as both are
  // in global-id order
  std::vector<std::uint32_t> tentative;
  if (conf.tentative_send_split) {
    auto const start = tentative_range_starts(G, conf, cost);
    tentative.resize(G.num_local_vertices() + G.num_ghosts());
    auto const label = [&](auto handles) {
      std::size_t r = 0;
      for (VertexHandle const u : handles) {
        auto const id = G.global_id(u);
        while (r + 1 < start.size() && start[r + 1] <= id) {
          ++r;
        }
        tentative[static_cast<std::size_t>(u)] = static_cast<std::uint32_t>(r);
      }
    };
    label(G.local_vertices());
    label(G.ghosts());
  }
  auto const rank_of = [&](VertexHandle u) -> std::size_t {
    return tentative.empty() ? static_cast<std::size_t>(G.owner(u))
                             : tentative[static_cast<std::size_t>(u)];
  };
  constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
  std::vector<std::size_t> last_seen(static_cast<std::size_t>(G.comm().size()),
                                     none);
  std::vector<std::size_t> send(G.num_local_vertices(), 0);
  std::size_t edge = 0;
  for (VertexHandle const v : G.local_vertices()) {
    std::size_t const index = numbering.to_local_index(v);
    // a local out-neighbor can move to another rank in the tentative split
    std::size_t const own = tentative.empty() ? none : rank_of(v);
    std::uint64_t destinations = 0;
    for (VertexHandle const u : G.local_neighbors(v)) {
      if (!o.is_out_edge[edge++] ||
          (tentative.empty() && numbering.is_local(u))) {
        continue;
      }
      auto const r = rank_of(u);
      if (r == own) {
        continue;
      }
      auto& seen = last_seen[r];
      if (seen != index) {
        seen = index;
        ++destinations;
      }
    }
    send[index] = static_cast<std::size_t>(std::llround(
        conf.primary_send_weight *
        static_cast<double>(o.local_out_degree[index] * destinations)));
  }
  return send;
}

/// Whether redistributing by `cost` can improve the balance by more than
/// `threshold`: the max over the ranks (of each rank's sum) exceeds `threshold`
/// times the best a redistribution into contiguous ranges can reach,
/// max(avg, the largest single vertex's cost) (a vertex cannot be split: with
/// RHG's hub at 3072 cores, rebalancing only made it slower). Collective (three
/// allreduces). Reports each rank's sum as the counter `counter` and its
/// largest vertex cost as `<counter>_max_vertex` (so the max/avg and the
/// largest vertex are in the counters).
inline auto exceeds_threshold(std::span<std::size_t const> cost,
                              double threshold,
                              kamping::v2::comm_view comm,
                              std::string const& counter) -> bool {
  namespace views = kamping::v2::views;
  std::uint64_t const local =
      std::reduce(cost.begin(), cost.end(), std::uint64_t{0});
  std::uint64_t const local_max_vertex =
      cost.empty() ? 0 : *std::ranges::max_element(cost);
  std::uint64_t max = 0;
  std::uint64_t max_vertex = 0;
  std::uint64_t total = 0;
  kamping::v2::allreduce(std::views::single(local), views::ref_single(max),
                         kamping::v2::ops::max<>{}, comm);
  kamping::v2::allreduce(std::views::single(local_max_vertex),
                         views::ref_single(max_vertex),
                         kamping::v2::ops::max<>{}, comm);
  kamping::v2::allreduce(std::views::single(local), views::ref_single(total),
                         comm);
  double const avg =
      static_cast<double>(total) / static_cast<double>(comm.size());
  double const achievable = std::max(avg, static_cast<double>(max_vertex));
  profiling::counter_add(counter.c_str(), static_cast<std::int64_t>(local));
  profiling::counter_add((counter + "_max_vertex").c_str(),
                         static_cast<std::int64_t>(local_max_vertex));
  return total > 0 && static_cast<double>(max) > threshold * achievable;
}

/// Whether a redistribution by the primary load balancing moves only the
/// out-edges (`--move-out-edges`; with CETRIC also the in-neighbors, for the
/// ghosts' out-edges): not if a later step needs the undirected graph (a second
/// cost function, the diagnostics or the selection of hot-target pairs).
inline auto moves_out_edges(Config const& conf) -> bool {
  return conf.move_out_edges && !conf.model_rebalance &&
         !conf.send_diagnostics && !conf.hot_target_diagnostics &&
         (conf.hot_target_selection == HotTargetSelection::hubs ||
          conf.hot_target_factor <= 0.0);
}

/// Whether the primary load balancing should redistribute `G`: the cost's
/// max over the ranks exceeds `--rebalance-threshold` times the achievable
/// (exceeds_threshold(): max(avg, largest vertex)). N is the vertex
/// count. DPD and IDPD need the ghosts' degrees (exchanged here; kept in `G`,
/// so preprocessing does not exchange them again) and their out-degrees; with
/// `--rebalance-precheck degree-bound`, the cost is first computed with the
/// out-degrees bounded by the degrees (counter `rank_cost_bound`), and if that
/// does not exceed the threshold, `G` is kept without the out-degree exchange.
/// Returns the cost if it does, nothing otherwise; then `G` keeps the cost
/// function's orientation (Graph::keep_orientation(), the key of
/// preprocessing), so that preprocessing does not decide it again. With
/// moves_out_edges(), `G` keeps it in both cases. Counters
/// `rank_cost` (if
/// computed), `rank_send_cost` (with `--primary-send-weight`, each rank's sum
/// of the send term, included in the costs) and `rebalanced` (1 on every rank
/// if so). With `--hot-target-selection hubs`, also gathers the hubs into
/// `hubs` (gather_hubs(); not with cost function N), and IOD charges their work
/// to their in-neighbors (charge_hubs_to_senders(); DiTriC only). Regions
/// `cost_function_communication` (the exchanges of the ghosts' degrees and
/// out-degrees) and `cost_function_evaluation` (the orientation and the costs,
/// entered several times).
inline auto costs_if_imbalanced(graph::Graph& G, Config const& conf,
                                HubLists& hubs)
    -> std::optional<std::vector<std::size_t>> {
  using graph::VertexHandle;
  auto const comm = G.comm();
  auto const threshold = conf.rebalance_threshold;
  if (conf.primary_cost_function == CostFunction::N) {
    std::vector<std::size_t> cost(G.num_local_vertices(), 1);
    bool const exceeds = exceeds_threshold(cost, threshold, comm, "rank_cost");
    profiling::counter_add("rebalanced", exceeds ? 1 : 0);
    return exceeds ? std::optional(std::move(cost)) : std::nullopt;
  }
  KASSERT(conf.primary_cost_function == CostFunction::DPD ||
          conf.primary_cost_function == CostFunction::IDPD ||
          conf.primary_cost_function == CostFunction::IOD);
  auto const& numbering = G.numbering();
  {
    CALI_CXX_MARK_SCOPE("cost_function_communication");
    G.exchange_ghost_degrees(conf.degree_exchange, MessageTag::CostFunction);
  }
  auto orientation = cost_orientation(G);
  if (conf.hot_target_selection == HotTargetSelection::hubs) {
    hubs = gather_hubs(G, conf, [&](std::size_t edge) -> bool {
      return orientation.is_out_edge[edge];
    });
    count_hub_saving(G, orientation, hubs);
  }
  // --primary-send-weight: the send term, added to the costs below; its sum
  // on this rank (of the last cost it was added to) is reported
  std::uint64_t send_sum = 0;
  auto const with_send = [&](std::vector<std::size_t> cost) {
    auto const send = send_costs(G, conf, orientation, cost);
    send_sum = 0;
    for (std::size_t i = 0; i < send.size(); ++i) {
      cost[i] += send[i];
      send_sum += send[i];
    }
    return cost;
  };
  auto const report_send = [&] {
    if (conf.primary_send_weight > 0.0) {
      profiling::counter_add("rank_send_cost",
                             static_cast<std::int64_t>(send_sum));
    }
  };
  auto const keep = [&]() -> std::optional<std::vector<std::size_t>> {
    report_send();
    profiling::counter_add("rebalanced", 0);
    G.keep_orientation(std::move(orientation.is_out_edge));
    return std::nullopt;
  };
  auto const move = [&](std::vector<std::size_t> cost) {
    report_send();
    profiling::counter_add("rebalanced", 1);
    if (moves_out_edges(conf)) {
      G.keep_orientation(std::move(orientation.is_out_edge));
    }
    return cost;
  };
  if (conf.primary_cost_function == CostFunction::IOD) {
    // exact without the ghosts' out-degrees: no precheck, no out-degree exchange
    auto cost = vertex_costs(G, conf, orientation,
                             [](VertexHandle) -> std::uint64_t { return 0; });
    // not with CETRIC: the local phase at the hub's rank still intersects the
    // ghosts' edges to it
    if (hubs.gathered && !conf.contraction) {
      charge_hubs_to_senders(G, orientation, hubs, cost);
    }
    cost = with_send(std::move(cost));
    if (!exceeds_threshold(cost, threshold, comm, "rank_cost")) {
      return keep();
    }
    return move(std::move(cost));
  }
  if (conf.rebalance_precheck == RebalancePrecheck::degree_bound) {
    auto const bound =
        with_send(vertex_costs(G, conf, orientation,
                               [&](VertexHandle ghost) -> std::uint64_t {
                                 return G.undirected_degree(ghost);
                               }));
    if (!exceeds_threshold(bound, threshold, comm, "rank_cost_bound")) {
      return keep();
    }
  }
  std::vector<std::uint64_t> ghost_out_degree;
  {
    CALI_CXX_MARK_SCOPE("cost_function_communication");
    ghost_out_degree = push_to_ghosts(
        G,
        [&](VertexHandle v) {
          return orientation.local_out_degree[numbering.to_local_index(v)];
        },
        conf.degree_exchange, MessageTag::CostFunctionOutDegree);
  }
  auto cost = with_send(vertex_costs(
      G, conf, orientation, [&](VertexHandle ghost) -> std::uint64_t {
        return ghost_out_degree[numbering.to_ghost_index(ghost)];
      }));
  if (!exceeds_threshold(cost, threshold, comm, "rank_cost")) {
    return keep();
  }
  return move(std::move(cost));
}

/// Repartitions `G` into contiguous vertex ranges of equal cost
/// (`--primary-cost-function`; with `none`, returns `G`; mixed with the degrees
/// by `--primary-edge-weight`, mix_in_degrees()), if the cost's max/avg
/// over the ranks exceeds `--rebalance-threshold` (costs_if_imbalanced());
/// otherwise returns `G`, with the degrees and the ghost push pattern the cost
/// function computed, so that preprocessing does not exchange the degrees
/// again. Consumes `G`: it is freed before the vertices move. With
/// moves_out_edges(), a redistributed graph comes back oriented and with its
/// degrees. `hubs`: see costs_if_imbalanced(). Region `build_graph`: the new
/// graph from the received edges.
inline auto primary_load_balancing(graph::Graph&& G, Config const& conf,
                                   HubLists& hubs) -> graph::Graph {
  CALI_CXX_MARK_SCOPE("primary_load_balancing");
  if (conf.primary_cost_function == CostFunction::none) {
    return std::move(G);
  }
  auto const comm = G.comm();
  auto cost = costs_if_imbalanced(G, conf, hubs);
  if (!cost) {
    return std::move(G);
  }
  if (moves_out_edges(conf) && G.has_kept_orientation()) {
    auto edges = graph::to_out_edges(std::move(G), conf.contraction);
    if (conf.primary_edge_weight > 0.0) {
      cost = mix_in_degrees(*cost, edges.degrees, conf.primary_edge_weight,
                            comm);
    }
    auto balanced = redistribute(std::move(edges), *cost, comm);
    CALI_CXX_MARK_SCOPE("build_graph");
    return graph::Graph::from_out_edges(std::move(balanced), comm);
  }
  auto input = graph::to_kagen_graph(std::move(G));
  if (conf.primary_edge_weight > 0.0) {
    cost = mix_in_degrees(*cost, input, conf.primary_edge_weight, comm);
  }
  auto const balanced = redistribute(std::move(input), *cost, comm);
  CALI_CXX_MARK_SCOPE("build_graph");
  return graph::Graph::from_kagen(balanced, comm);
}

/// primary_load_balancing() for callers that need no hubs.
inline auto primary_load_balancing(graph::Graph&& G, Config const& conf)
    -> graph::Graph {
  HubLists hubs;
  return primary_load_balancing(std::move(G), conf, hubs);
}

/// Per-unit costs of model_load_balancing(), in ns, from the per-rank fits of
/// load-model_2_26_12_17 (576 cores, hash-multi; R-MAT N16, twitter, uk):
/// local phase 2.5-6.8 per unit of d+(v) + d+(u); handling 3.3-7.2 per d+(u) of
/// a target and 300-1100 per received message; sending: building ~6 per entry
/// scanned and posting ~15 per element (rmat-send-cost), plus a message cost as
/// the receiver's. The send time measured per rank also holds waits for the
/// receivers (not modeled).
namespace model_cost {
constexpr double local_unit = 4.0;
constexpr double target_unit = 5.0;
constexpr double received_message = 500.0;
constexpr double sent_element = 15.0;
constexpr double scanned_entry = 6.0;
constexpr double sent_message = 300.0;
}  // namespace model_cost

/// `--model-rebalance`: the cost of each local vertex under the push as it
/// runs, with the current owners (after the primary load balancing): the
/// intersection work of its in-edges, at the head as in IDPD (local: d+(w) +
/// d+(v) per in-neighbor w; remote: d+(v) plus a share of the received
/// message's cost, split over the message's targets here) and, times
/// `--model-send-weight`, its sending
/// (per destination rank: the trimmed message, the entries scanned to build
/// it, a message cost). Collective (the ghosts' degrees and out-degrees).
/// Region `model_cost`.
inline auto model_vertex_costs(graph::Graph& G, Config const& conf)
    -> std::vector<std::size_t> {
  using graph::VertexHandle;
  CALI_CXX_MARK_SCOPE("model_cost");
  auto const& numbering = G.numbering();
  G.exchange_ghost_degrees(conf.degree_exchange, MessageTag::CostFunction);
  auto const orientation = cost_orientation(G);
  auto const& out_degree = orientation.local_out_degree;
  auto const ghost_out_degree = push_to_ghosts(
      G,
      [&](VertexHandle v) { return out_degree[numbering.to_local_index(v)]; },
      conf.degree_exchange, MessageTag::ModelCostOutDegree);
  auto const d_out = [&](VertexHandle u) -> double {
    return static_cast<double>(
        numbering.is_local(u) ? out_degree[numbering.to_local_index(u)]
                              : ghost_out_degree[numbering.to_ghost_index(u)]);
  };
  auto const key = degree_key(G);
  std::vector<double> cost(G.num_local_vertices(), 0.0);
  // targets here per ghost (its message's cost is split over them)
  std::vector<std::uint32_t> ghost_targets(G.num_ghosts(), 0);
  for (VertexHandle const u : G.local_vertices()) {
    auto const key_u = key(u);
    for (VertexHandle const w : G.local_neighbors(u)) {
      if (!numbering.is_local(w) && key(w) < key_u) {
        ++ghost_targets[numbering.to_ghost_index(w)];
      }
    }
  }
  auto const size = static_cast<std::size_t>(G.comm().size());
  using Key = std::invoke_result_t<decltype(key), VertexHandle>;
  std::vector<Key> first_key(size);
  constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
  std::vector<std::size_t> seen(size, none);
  std::vector<std::size_t> touched;
  double const send_weight = conf.model_send_weight;
  std::vector<Key> out_keys;  // of the current vertex, ascending
  for (VertexHandle const v : G.local_vertices()) {
    auto const index = numbering.to_local_index(v);
    auto const key_v = key(v);
    double const dv = static_cast<double>(out_degree[index]);
    double& c = cost[index];
    touched.clear();
    out_keys.clear();
    for (VertexHandle const u : G.local_neighbors(v)) {
      auto const key_u = key(u);
      if (key_u < key_v) {
        // all intersection work of an edge u -> v at its head v, local or
        // remote, so that it stays with v when a move changes the edge's
        // kind (charging local edges to the tail made the costs move,
        // model-check_26_12_17)
        c += numbering.is_local(u)
                 ? model_cost::local_unit * (d_out(u) + dv)
                 : model_cost::target_unit * dv +
                       model_cost::received_message /
                           ghost_targets[numbering.to_ghost_index(u)];
        continue;
      }
      out_keys.push_back(key_u);
      if (numbering.is_local(u)) {
        continue;
      }
      auto const s = static_cast<std::size_t>(G.owner(u));
      if (seen[s] != index) {
        seen[s] = index;
        first_key[s] = key_u;
        touched.push_back(s);
      } else {
        first_key[s] = std::min(first_key[s], key_u);
      }
    }
    if (touched.empty()) {
      continue;
    }
    std::ranges::sort(out_keys);
    for (std::size_t const s : touched) {
      // trimmed as post_trimmed_messages: the entries from the first target
      // on (one binary search in the sorted keys)
      auto const entries = static_cast<std::size_t>(
          out_keys.end() - std::ranges::lower_bound(out_keys, first_key[s]));
      double send = model_cost::scanned_entry * dv;
      if (entries >= 2) {
        send += model_cost::sent_message +
                model_cost::sent_element * static_cast<double>(entries + 1);
      }
      c += send_weight * send;
    }
  }
  std::vector<std::size_t> rounded(cost.size());
  std::ranges::transform(cost, rounded.begin(), [](double x) {
    return static_cast<std::size_t>(x) + 1;
  });
  return rounded;
}

/// `--model-rebalance`: redistributes `G` once more into contiguous ranges, by
/// model_vertex_costs() (mixed with the degrees by `--primary-edge-weight`, as
/// the primary load balancing). Counters `model_rank_cost` (each rank's model
/// cost before the move; `_max_vertex`) . Consumes `G`. Region
/// `model_load_balancing`.
inline auto model_load_balancing(graph::Graph&& G, Config const& conf)
    -> graph::Graph {
  CALI_CXX_MARK_SCOPE("model_load_balancing");
  auto const comm = G.comm();
  auto const cost = model_vertex_costs(G, conf);
  exceeds_threshold(cost, 1.0, comm, "model_rank_cost");
  auto input = graph::to_kagen_graph(std::move(G));
  if (conf.primary_edge_weight > 0.0) {
    auto const mixed =
        mix_in_degrees(cost, input, conf.primary_edge_weight, comm);
    return graph::Graph::from_kagen(redistribute(std::move(input), mixed, comm),
                                    comm);
  }
  return graph::Graph::from_kagen(redistribute(std::move(input), cost, comm),
                                  comm);
}

}  // namespace katric
