// `--send-diagnostics`: what-if counters for the global phase's send imbalance,
// computed on the final (load-balanced) graph before preprocessing, without
// changing the run. DiTriC only. Region `send_diagnostics`. All volumes are
// untrimmed elements (a message = N+(v) plus its sender id), all work is
// merge-intersection elements (d+(v) + d+(u) per edge); the run's own counters
// give the trimmed volume actually sent.
//
// Per rank (the counters are summed / maxed over ranks; read max / avg):
// - `diag_local_work`: the local phase's intersection work.
// - `diag_vertex_top{1,10,100}`, `diag_push_send`: the push volume of the
// rank's top 1 / 10 / 100 vertices and of all
//   of them. Splitting vertices only helps if the top vertices carry the
//   volume.
// - Direction per rank pair (tail rank r, head rank s): the cut edges from r to
// s are found either by r pushing N+(v)
//   once per (v, s) (push, today's DiTriC; the work lands on s) or by s pushing
//   N+(u) once per (u, r) for each u with an in-neighbor on r (reverse; the
//   work lands on r). Both find every triangle through those edges exactly
//   once, so any choice per pair is exact. Strategies, each with
//   `diag_<strategy>_send` and `diag_<strategy>_work` (work = local + the cut
//   edges' intersections it does): `push`, `reverse`, `minpair` (the cheaper
//   volume per pair), `balanced` (local search from minpair that lowers the max
//   send), `balanced_cost` (the same on 5 x send + work: ~15 ns per sent vs ~3
//   ns per intersected element). Root decides on the gathered p x p matrices
//   (skipped above 4096 ranks).
// - Hubs: the vertices of largest in-degree whose out-neighborhoods (d+(h) + 1
// each) fit a replication budget of 1 %,
//   10 % or 100 % of the average out-edges per rank (levels 0 / 1 / 2) are
//   replicated on every rank; an edge v -> h is then intersected at v's rank
//   and needs no message. `diag_hub{b}_send` / `_work` (push otherwise),
//   `_count`,
//   `_replication` (elements per rank, same on every rank). Hubs come from each
//   rank's top 1024 by in-degree; `diag_hub_sample_saturated` = 1 if some rank
//   had all 1024 selected (the selection is then incomplete).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <caliper/cali.h>
#include <mpi.h>

#include "katric/caliper.h"
#include "katric/config.h"
#include "katric/ghost_exchange.h"
#include "katric/graph/graph.h"
#include "katric/message_tags.h"
#include "katric/phases/preprocessing.h"

namespace katric {

namespace send_diagnostics_detail {

constexpr std::size_t num_hub_levels = 3;
constexpr std::array<double, num_hub_levels> hub_budget_fraction{0.01, 0.1,
                                                                 1.0};
constexpr std::uint8_t not_a_hub = num_hub_levels;
constexpr std::size_t hub_sample_size = 1024;
constexpr int max_ranks_for_matrices = 4096;
constexpr std::uint64_t send_cost_weight = 5;

struct Hubs {
  std::vector<std::uint64_t> ids;   // ascending
  std::vector<std::uint8_t> level;  // aligned with ids
  std::array<std::uint64_t, num_hub_levels> count{};
  std::array<std::uint64_t, num_hub_levels> replication{};
  bool saturated = false;
};

/// Selects the hubs (collective): each rank's top `hub_sample_size` local
/// vertices by in-degree go to rank 0, which takes them by descending in-degree
/// while the replication (d+(h) + 1 each) fits each budget, and broadcasts
/// them.
inline auto select_hubs(graph::Graph const& G,
                        std::vector<std::uint64_t> const& local_out_degree,
                        std::uint64_t total_out_edges) -> Hubs {
  MPI_Comm const comm = G.comm().mpi_handle();
  int const rank = G.comm().rank();
  int const size = G.comm().size();
  auto const& numbering = G.numbering();
  // (in-degree, out-degree, id) per candidate
  std::vector<std::array<std::uint64_t, 3>> candidates;
  for (graph::VertexHandle const v : G.local_vertices()) {
    auto const index = numbering.to_local_index(v);
    std::uint64_t const in_degree =
        G.undirected_degree(v) - local_out_degree[index];
    if (in_degree > 0) {
      candidates.push_back(
          {in_degree, local_out_degree[index], G.global_id(v)});
    }
  }
  auto const by_in_degree = [](auto const& a, auto const& b) {
    return std::tie(a[0], a[2]) > std::tie(b[0], b[2]);
  };
  std::size_t const sample = std::min(candidates.size(), hub_sample_size);
  std::partial_sort(candidates.begin(),
                    candidates.begin() + static_cast<std::ptrdiff_t>(sample),
                    candidates.end(), by_in_degree);
  candidates.resize(sample);

  int const send_count = static_cast<int>(3 * sample);
  std::vector<int> counts(rank == 0 ? size : 0);
  MPI_Gather(&send_count, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm);
  std::vector<int> displs;
  std::vector<std::array<std::uint64_t, 3>> all;
  if (rank == 0) {
    displs.resize(static_cast<std::size_t>(size));
    std::exclusive_scan(counts.begin(), counts.end(), displs.begin(), 0);
    all.resize(static_cast<std::size_t>(
        std::reduce(counts.begin(), counts.end(), 0) / 3));
  }
  MPI_Gatherv(candidates.data(), send_count, MPI_UINT64_T, all.data(),
              counts.data(), displs.data(), MPI_UINT64_T, 0, comm);

  Hubs hubs;
  std::uint64_t num_hubs = 0;
  if (rank == 0) {
    // which rank each candidate came from, for the saturation check
    std::vector<int> origin(all.size());
    for (int r = 0; r < size; ++r) {
      std::fill_n(origin.begin() + displs[static_cast<std::size_t>(r)] / 3,
                  counts[static_cast<std::size_t>(r)] / 3, r);
    }
    std::vector<std::size_t> order(all.size());
    std::iota(order.begin(), order.end(), 0);
    std::ranges::sort(order, [&](std::size_t a, std::size_t b) {
      return by_in_degree(all[a], all[b]);
    });
    double const per_rank =
        static_cast<double>(total_out_edges) / static_cast<double>(size);
    std::vector<std::size_t> taken_per_rank(static_cast<std::size_t>(size), 0);
    std::vector<std::pair<std::uint64_t, std::uint8_t>> selected;
    std::uint64_t replication = 0;
    for (std::size_t const i : order) {
      replication += all[i][1] + 1;
      auto level = not_a_hub;
      for (std::size_t b = 0; b < num_hub_levels; ++b) {
        if (static_cast<double>(replication) <=
            hub_budget_fraction[b] * per_rank) {
          level = static_cast<std::uint8_t>(b);
          break;
        }
      }
      if (level == not_a_hub) {
        break;
      }
      selected.emplace_back(all[i][2], level);
      ++taken_per_rank[static_cast<std::size_t>(origin[i])];
      for (std::size_t b = level; b < num_hub_levels; ++b) {
        ++hubs.count[b];
        hubs.replication[b] = replication;
      }
    }
    for (int r = 0; r < size; ++r) {
      if (counts[static_cast<std::size_t>(r)] / 3 ==
              static_cast<int>(hub_sample_size) &&
          taken_per_rank[static_cast<std::size_t>(r)] == hub_sample_size) {
        hubs.saturated = true;
      }
    }
    std::ranges::sort(selected);
    num_hubs = selected.size();
    for (auto const& [id, level] : selected) {
      hubs.ids.push_back(id);
      hubs.level.push_back(level);
    }
  }
  MPI_Bcast(&num_hubs, 1, MPI_UINT64_T, 0, comm);
  hubs.ids.resize(num_hubs);
  hubs.level.resize(num_hubs);
  MPI_Bcast(hubs.ids.data(), static_cast<int>(num_hubs), MPI_UINT64_T, 0, comm);
  MPI_Bcast(hubs.level.data(), static_cast<int>(num_hubs), MPI_UINT8_T, 0,
            comm);
  MPI_Bcast(hubs.count.data(), num_hub_levels, MPI_UINT64_T, 0, comm);
  MPI_Bcast(hubs.replication.data(), num_hub_levels, MPI_UINT64_T, 0, comm);
  int saturated = hubs.saturated ? 1 : 0;
  MPI_Bcast(&saturated, 1, MPI_INT, 0, comm);
  hubs.saturated = saturated != 0;
  return hubs;
}

/// The direction strategies on the gathered rows (rank 0): per rank r, P[r][s]
/// (push volume r -> s), R[r][s] (reverse volume s -> r), W[r][s] (work of the
/// cut edges r -> s), L[r] (local work). Returns per rank and strategy (push,
/// reverse, minpair, balanced, balanced_cost) its send volume and work,
/// interleaved.
///
/// balanced / balanced_cost: local search on the load send (resp. 5 x send +
/// work), starting from minpair: while flipping one pair of the most loaded
/// rank lowers that rank's load without lifting the pair's other rank to it,
/// flip the pair that lowers it most.
constexpr std::size_t num_strategies = 5;
inline auto direction_strategies(std::vector<std::uint64_t> const& rows,
                                 std::size_t size)
    -> std::vector<std::uint64_t> {
  std::size_t const stride = 3 * size + 1;
  auto const P = [&](std::size_t r, std::size_t s) {
    return rows[r * stride + s];
  };
  auto const R = [&](std::size_t r, std::size_t s) {
    return rows[r * stride + size + s];
  };
  auto const W = [&](std::size_t r, std::size_t s) {
    return rows[r * stride + 2 * size + s];
  };
  auto const L = [&](std::size_t r) { return rows[r * stride + 3 * size]; };
  struct Pair {
    std::uint32_t r, s;
  };
  std::vector<Pair> pairs;
  std::vector<std::vector<std::uint32_t>> incident(
      size);  // pair indices per rank
  for (std::size_t r = 0; r < size; ++r) {
    for (std::size_t s = 0; s < size; ++s) {
      if (P(r, s) > 0 || R(r, s) > 0 || W(r, s) > 0) {
        auto const index = static_cast<std::uint32_t>(pairs.size());
        pairs.push_back(
            {static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(s)});
        incident[r].push_back(index);
        incident[s].push_back(index);
      }
    }
  }
  std::vector<std::uint64_t> result(size * 2 * num_strategies, 0);
  auto const store = [&](std::size_t strategy,
                         std::vector<std::uint64_t> const& send,
                         std::vector<std::uint64_t> const& work) {
    for (std::size_t r = 0; r < size; ++r) {
      result[r * 2 * num_strategies + 2 * strategy] = send[r];
      result[r * 2 * num_strategies + 2 * strategy + 1] = work[r];
    }
  };
  // the loads of an assignment (true = push)
  auto const loads = [&](std::vector<bool> const& push,
                         std::vector<std::uint64_t>& send,
                         std::vector<std::uint64_t>& work) {
    send.assign(size, 0);
    work.resize(size);
    for (std::size_t r = 0; r < size; ++r) {
      work[r] = L(r);
    }
    for (std::size_t i = 0; i < pairs.size(); ++i) {
      auto const [r, s] = pairs[i];
      if (push[i]) {
        send[r] += P(r, s);
        work[s] += W(r, s);
      } else {
        send[s] += R(r, s);
        work[r] += W(r, s);
      }
    }
  };
  std::vector<std::uint64_t> send;
  std::vector<std::uint64_t> work;
  std::vector<bool> push(pairs.size(), true);
  loads(push, send, work);
  store(0, send, work);
  std::ranges::fill(push, false);
  loads(push, send, work);
  store(1, send, work);
  std::vector<bool> minpair(pairs.size());
  for (std::size_t i = 0; i < pairs.size(); ++i) {
    minpair[i] = P(pairs[i].r, pairs[i].s) <= R(pairs[i].r, pairs[i].s);
  }
  loads(minpair, send, work);
  store(2, send, work);
  for (std::uint64_t const send_weight : {std::uint64_t{1}, send_cost_weight}) {
    bool const with_work = send_weight != 1;
    push = minpair;
    loads(push, send, work);
    auto const load = [&](std::size_t x) {
      return send_weight * send[x] + (with_work ? work[x] : 0);
    };
    // the loads of r and s after flipping pair i
    auto const flipped = [&](std::size_t i) {
      auto const [r, s] = pairs[i];
      auto const p = send_weight * P(r, s);
      auto const q = send_weight * R(r, s);
      auto const w = with_work ? W(r, s) : 0;
      // push: r carries p, s carries w; reverse: s carries q, r carries w
      if (push[i]) {
        return std::pair(load(r) - p + w, load(s) - w + q);
      }
      return std::pair(load(r) - w + p, load(s) - q + w);
    };
    for (std::size_t round = 0; round < 20 * size + pairs.size(); ++round) {
      std::size_t top = 0;
      for (std::size_t x = 1; x < size; ++x) {
        if (load(x) > load(top)) {
          top = x;
        }
      }
      std::uint64_t const current = load(top);
      std::size_t best = pairs.size();
      std::uint64_t best_load = current;
      for (std::uint32_t const i : incident[top]) {
        auto const [load_r, load_s] = flipped(i);
        auto const mine = pairs[i].r == top ? load_r : load_s;
        auto const other = pairs[i].r == top ? load_s : load_r;
        if (mine < best_load && other < current) {
          best = i;
          best_load = mine;
        }
      }
      if (best == pairs.size()) {
        break;
      }
      auto const [r, s] = pairs[best];
      if (push[best]) {
        send[r] -= P(r, s);
        work[s] -= W(r, s);
        send[s] += R(r, s);
        work[r] += W(r, s);
      } else {
        send[s] -= R(r, s);
        work[r] -= W(r, s);
        send[r] += P(r, s);
        work[s] += W(r, s);
      }
      push[best] = !push[best];
    }
    store(with_work ? 4 : 3, send, work);
  }
  return result;
}

}  // namespace send_diagnostics_detail

/// See the top of this file. Collective. Exchanges the ghosts' degrees (kept in
/// `G`, so preprocessing's `degree_exchange` is then empty) and their
/// out-degrees.
inline void send_diagnostics(graph::Graph& G, Config const& conf) {
  using graph::VertexHandle;
  namespace detail = send_diagnostics_detail;
  CALI_CXX_MARK_SCOPE("send_diagnostics");
  if (conf.contraction) {
    throw std::invalid_argument(
        "--send-diagnostics models DiTriC only (no --contraction)");
  }
  MPI_Comm const comm = G.comm().mpi_handle();
  auto const size = static_cast<std::size_t>(G.comm().size());
  int const rank = G.comm().rank();
  auto const& numbering = G.numbering();

  G.exchange_ghost_degrees(conf.degree_exchange, MessageTag::Orientation);
  auto const key = degree_key(G);
  std::vector<std::uint64_t> out_degree(G.num_local_vertices(), 0);
  for (VertexHandle const v : G.local_vertices()) {
    auto const key_v = key(v);
    out_degree[numbering.to_local_index(v)] = static_cast<std::uint64_t>(
        std::ranges::count_if(G.local_neighbors(v),
                              [&](VertexHandle u) { return key_v < key(u); }));
  }
  auto const ghost_out_degree = push_to_ghosts(
      G,
      [&](VertexHandle v) { return out_degree[numbering.to_local_index(v)]; },
      conf.degree_exchange, MessageTag::SendDiagnostics);
  auto const d_out = [&](VertexHandle u) -> std::uint64_t {
    return numbering.is_local(u)
               ? out_degree[numbering.to_local_index(u)]
               : ghost_out_degree[numbering.to_ghost_index(u)];
  };

  std::uint64_t total_out_edges =
      std::reduce(out_degree.begin(), out_degree.end(), std::uint64_t{0});
  MPI_Allreduce(MPI_IN_PLACE, &total_out_edges, 1, MPI_UINT64_T, MPI_SUM, comm);
  auto const hubs = detail::select_hubs(G, out_degree, total_out_edges);
  std::vector<std::uint8_t> ghost_level(G.num_ghosts(), detail::not_a_hub);
  for (VertexHandle const u : G.ghosts()) {
    auto const it = std::ranges::lower_bound(hubs.ids, G.global_id(u));
    if (it != hubs.ids.end() && *it == G.global_id(u)) {
      ghost_level[numbering.to_ghost_index(u)] =
          hubs.level[static_cast<std::size_t>(it - hubs.ids.begin())];
    }
  }

  // this rank's row: P (push volume to s), R (reverse volume from s), W (work
  // of the cut edges to s), L (local work)
  std::vector<std::uint64_t> row(3 * size + 1, 0);
  auto const P = [&](std::size_t s) -> std::uint64_t& { return row[s]; };
  auto const R = [&](std::size_t s) -> std::uint64_t& { return row[size + s]; };
  auto const W = [&](std::size_t s) -> std::uint64_t& {
    return row[2 * size + s];
  };
  std::uint64_t& local_work = row[3 * size];
  // with hubs at level <= b replicated: the push volume, the cut edges' work
  // per head rank (without the hub edges), and the hub edges' work done here
  std::array<std::uint64_t, detail::num_hub_levels> hub_send{};
  std::vector<std::uint64_t> hub_remote_work(detail::num_hub_levels * size,
                                             0);  // block of levels per rank s
  std::array<std::uint64_t, detail::num_hub_levels> hub_tail_work{};

  std::vector<bool> ghost_has_tail_here(G.num_ghosts(), false);
  constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
  std::vector<std::size_t> seen(size, none);
  std::vector<std::uint8_t> max_level(size, 0);
  std::vector<std::size_t> touched;
  std::vector<std::uint64_t> vertex_send;
  for (VertexHandle const v : G.local_vertices()) {
    auto const index = numbering.to_local_index(v);
    auto const key_v = key(v);
    std::uint64_t const dv = out_degree[index];
    touched.clear();
    for (VertexHandle const u : G.local_neighbors(v)) {
      if (!(key_v < key(u))) {
        continue;
      }
      std::uint64_t const work = dv + d_out(u);
      if (numbering.is_local(u)) {
        local_work += work;
        continue;
      }
      auto const s = static_cast<std::size_t>(G.owner(u));
      auto const ghost = numbering.to_ghost_index(u);
      W(s) += work;
      if (!ghost_has_tail_here[ghost]) {
        ghost_has_tail_here[ghost] = true;
        R(s) += ghost_out_degree[ghost] + 1;
      }
      std::uint8_t const level = ghost_level[ghost];
      if (seen[s] != index) {
        seen[s] = index;
        max_level[s] = level;
        touched.push_back(s);
      } else {
        max_level[s] = std::max(max_level[s], level);
      }
      for (std::size_t b = 0; b < detail::num_hub_levels; ++b) {
        if (level <= b) {
          hub_tail_work[b] += work;
        } else {
          hub_remote_work[s * detail::num_hub_levels + b] += work;
        }
      }
    }
    if (touched.empty()) {
      continue;
    }
    std::uint64_t const message = dv + 1;
    for (std::size_t const s : touched) {
      P(s) += message;
      // the message to s is still needed if one of its targets there is no hub
      // at level b
      for (std::size_t b = 0; b < detail::num_hub_levels; ++b) {
        if (max_level[s] > b) {
          hub_send[b] += message;
        }
      }
    }
    vertex_send.push_back(message * touched.size());
  }

  auto const add = [](std::string const& name, std::uint64_t value) {
    profiling::counter_add(name.c_str(), static_cast<std::int64_t>(value));
  };
  add("diag_local_work", local_work);
  add("diag_push_send",
      std::reduce(vertex_send.begin(), vertex_send.end(), std::uint64_t{0}));
  std::size_t const top = std::min<std::size_t>(100, vertex_send.size());
  std::partial_sort(vertex_send.begin(),
                    vertex_send.begin() + static_cast<std::ptrdiff_t>(top),
                    vertex_send.end(), std::greater<>{});
  for (std::size_t const k : {1UZ, 10UZ, 100UZ}) {
    auto const end =
        vertex_send.begin() + static_cast<std::ptrdiff_t>(std::min(k, top));
    add("diag_vertex_top" + std::to_string(k),
        std::reduce(vertex_send.begin(), end, std::uint64_t{0}));
  }

  // hubs: the work arriving here from the cut edges of all ranks
  std::array<std::uint64_t, detail::num_hub_levels> hub_received_work{};
  MPI_Reduce_scatter_block(hub_remote_work.data(), hub_received_work.data(),
                           detail::num_hub_levels, MPI_UINT64_T, MPI_SUM, comm);
  for (std::size_t b = 0; b < detail::num_hub_levels; ++b) {
    auto const prefix = "diag_hub" + std::to_string(b);
    add(prefix + "_send", hub_send[b]);
    add(prefix + "_work", local_work + hub_tail_work[b] + hub_received_work[b]);
    add(prefix + "_count", hubs.count[b]);
    add(prefix + "_replication", hubs.replication[b]);
  }
  add("diag_hub_sample_saturated", hubs.saturated ? 1 : 0);

  // direction per rank pair, decided at rank 0
  if (G.comm().size() > detail::max_ranks_for_matrices) {
    return;
  }
  std::vector<std::uint64_t> rows(rank == 0 ? size * row.size() : 0);
  MPI_Gather(row.data(), static_cast<int>(row.size()), MPI_UINT64_T,
             rows.data(), static_cast<int>(row.size()), MPI_UINT64_T, 0, comm);
  std::vector<std::uint64_t> loads;
  if (rank == 0) {
    loads = detail::direction_strategies(rows, size);
  }
  std::array<std::uint64_t, 2 * detail::num_strategies> mine{};
  MPI_Scatter(loads.data(), 2 * detail::num_strategies, MPI_UINT64_T,
              mine.data(), 2 * detail::num_strategies, MPI_UINT64_T, 0, comm);
  constexpr std::array<char const*, detail::num_strategies> names{
      "push", "reverse", "minpair", "balanced", "balanced_cost"};
  for (std::size_t i = 0; i < detail::num_strategies; ++i) {
    add(std::string("diag_") + names[i] + "_send", mine[2 * i]);
    add(std::string("diag_") + names[i] + "_work", mine[2 * i + 1]);
  }
}

}  // namespace katric
