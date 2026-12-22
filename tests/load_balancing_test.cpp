// Copyright (c) 2020-2023 Tim Niklas Uhl
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of
// this software and associated documentation files (the "Software"), to deal in
// the Software without restriction, including without limitation the rights to
// use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
// the Software, and to permit persons to whom the Software is furnished to do so,
// subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
// FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
// COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
// IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
// CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <kagen.h>
#include <mpi.h>

#include "katric/phases/load_balancing.h"
#include "test_graphs.h"

namespace {
using katric::graph::VertexId;

class LoadBalancing : public ::testing::TestWithParam<const char*> {
protected:
    void SetUp() override {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        G_full = katric::testing::read_full_graph(GetParam());
        G      = katric::testing::read_local_graph(GetParam());
    }

    /// Balances `G` by `cost_of(global id)` and checks that every vertex arrives once, with all its edges, on the rank
    /// whose share [r C/p, (r+1) C/p) of the total cost C contains the cost before it.
    template <typename CostOf>
    void balance_and_check(CostOf&& cost_of) {
        std::vector<std::size_t> cost;
        for (auto v = G.vertex_range.first; v < G.vertex_range.second; ++v) {
            cost.push_back(cost_of(v));
        }
        std::vector<std::size_t> cost_before(G_full.size());
        std::size_t              total = 0;
        for (VertexId v = 0; v < G_full.size(); ++v) {
            cost_before[v] = total;
            total += cost_of(v);
        }
        std::size_t const per_pe_cost = std::max<std::size_t>((total + size - 1) / size, 1);

        G = katric::redistribute(std::move(G), cost, MPI_COMM_WORLD);
        auto const [first, last] = G.vertex_range;
        ASSERT_EQ(G.xadj.size(), last - first + 1);
        ASSERT_EQ(G.xadj.back(), G.adjncy.size());
        for (auto v = first; v < last; ++v) {
            auto const i = v - first;
            EXPECT_EQ(G.xadj[i + 1] - G.xadj[i], G_full[v].size());
            for (auto e = G.xadj[i]; e < G.xadj[i + 1]; ++e) {
                EXPECT_EQ(G.adjncy[e], G_full[v][e - G.xadj[i]].head);
            }
            EXPECT_EQ(std::min<std::size_t>(cost_before[v] / per_pe_cost, size - 1), static_cast<std::size_t>(rank));
        }
        std::uint64_t const local = last - first;
        std::uint64_t       global = 0;
        MPI_Allreduce(&local, &global, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
        EXPECT_EQ(global, G_full.size());
    }

    std::vector<std::vector<katric::testing::Edge>> G_full;
    kagen::Graph                                  G;
    int                                           rank = 0, size = 0;
};

TEST_P(LoadBalancing, BalancingWithConstCost) {
    balance_and_check([](VertexId) { return std::size_t{1}; });
}

TEST_P(LoadBalancing, BalancingWithDegree) {
    balance_and_check([&](VertexId v) { return G_full[v].size(); });
}

// vertex_costs() against a count on the full graph, with the orientation by (degree, global id): DPD over the
// out-neighbors, IDPD over the in-neighbors, each with the ghosts' out-degrees and with them bounded by their degrees
// (for IDPD that is IDD, the --rebalance-precheck degree-bound). IOD: d+(v) per in-neighbor, no ghosts' out-degrees.
TEST_P(LoadBalancing, VertexCosts) {
    auto const key        = [&](VertexId v) { return std::pair(G_full[v].size(), v); };
    auto const out_degree = [&](VertexId v) {
        std::size_t d = 0;
        for (auto const& e: G_full[v]) {
            d += key(v) < key(e.head);
        }
        return d;
    };
    auto const [first, last] = G.vertex_range;
    auto const is_local      = [&](VertexId v) { return first <= v && v < last; };
    for (auto const function: {katric::CostFunction::DPD, katric::CostFunction::IDPD, katric::CostFunction::IOD}) {
        for (bool const bounded: {false, true}) {
            katric::Config conf;
            conf.primary_cost_function = function;
            auto graph                 = katric::graph::Graph::from_kagen(G, MPI_COMM_WORLD);
            graph.exchange_ghost_degrees(conf.degree_exchange, katric::MessageTag::CostFunction);
            auto const orientation = katric::cost_orientation(graph);
            auto const cost        = katric::vertex_costs(graph, conf, orientation, [&](auto ghost) -> std::uint64_t {
                auto const u = graph.numbering().global_id(ghost);
                return bounded ? G_full[u].size() : out_degree(u);
            });
            ASSERT_EQ(cost.size(), last - first);
            for (auto v = first; v < last; ++v) {
                std::size_t expected = 0;
                for (auto const& e: G_full[v]) {
                    VertexId const u   = e.head;
                    bool const     out = key(v) < key(u);
                    if (out != (function == katric::CostFunction::DPD)) {
                        continue;
                    }
                    if (function == katric::CostFunction::IOD) {
                        expected += out_degree(v);
                        continue;
                    }
                    bool const ghost_degree = bounded && !is_local(u);
                    expected += out_degree(v) + (ghost_degree ? G_full[u].size() : out_degree(u));
                }
                EXPECT_EQ(cost[v - first], expected)
                    << "vertex " << v << ", cost function " << static_cast<int>(function) << ", bounded " << bounded;
            }
        }
    }
}

// send_costs() (--primary-send-weight 1, IDPD) against a count on the full graph: d+(v) times the ranks owning a cut
// out-neighbor of v (owners of the current distribution); nothing for DPD or weight 0.
TEST_P(LoadBalancing, SendCosts) {
    auto const key        = [&](VertexId v) { return std::pair(G_full[v].size(), v); };
    auto const [first, last] = G.vertex_range;
    katric::Config conf;
    conf.primary_cost_function = katric::CostFunction::IDPD;
    conf.primary_send_weight   = 1.0;
    auto graph                 = katric::graph::Graph::from_kagen(G, MPI_COMM_WORLD);
    graph.exchange_ghost_degrees(conf.degree_exchange, katric::MessageTag::CostFunction);
    auto const orientation = katric::cost_orientation(graph);
    std::vector<std::size_t> const cost(last - first, 1);
    auto const send        = katric::send_costs(graph, conf, orientation, cost);
    ASSERT_EQ(send.size(), last - first);
    for (auto v = first; v < last; ++v) {
        std::size_t      out_degree = 0;
        std::vector<int> owners;
        for (auto const& e: G_full[v]) {
            if (!(key(v) < key(e.head))) {
                continue;
            }
            ++out_degree;
            if (e.head < first || e.head >= last) {
                owners.push_back(graph.owner_of_id(e.head));
            }
        }
        std::ranges::sort(owners);
        auto const destinations = static_cast<std::size_t>(std::ranges::unique(owners).begin() - owners.begin());
        EXPECT_EQ(send[v - first], out_degree * destinations) << "vertex " << v;
    }
    conf.primary_cost_function = katric::CostFunction::DPD;
    EXPECT_TRUE(katric::send_costs(graph, conf, orientation, cost).empty());
    conf.primary_cost_function = katric::CostFunction::IDPD;
    conf.primary_send_weight   = 0.0;
    EXPECT_TRUE(katric::send_costs(graph, conf, orientation, cost).empty());
}

// --tentative-send-split: the ranges are those plan_move() cuts for the same (mixed) cost, and the send term counts
// the ranks of v's out-neighbors under them, other than v's own (a local out-neighbor may move away).
TEST_P(LoadBalancing, TentativeSendSplit) {
    auto const key           = [&](VertexId v) { return std::pair(G_full[v].size(), v); };
    auto const [first, last] = G.vertex_range;
    katric::Config conf;
    conf.primary_cost_function = katric::CostFunction::IOD;
    conf.primary_send_weight   = 1.0;
    conf.tentative_send_split  = true;
    auto graph                 = katric::graph::Graph::from_kagen(G, MPI_COMM_WORLD);
    graph.exchange_ghost_degrees(conf.degree_exchange, katric::MessageTag::CostFunction);
    auto const orientation = katric::cost_orientation(graph);
    // uneven costs, so that the ranges move: the vertex's degree squared
    std::vector<std::size_t> cost;
    std::vector<katric::graph::Degree> degrees;
    for (auto v = first; v < last; ++v) {
        cost.push_back(G_full[v].size() * G_full[v].size() + 1);
        degrees.push_back(G_full[v].size());
    }
    for (double const edge_weight: {0.0, 0.25}) {
        conf.primary_edge_weight = edge_weight;
        auto const start         = katric::tentative_range_starts(graph, conf, cost);
        auto const mixed = edge_weight > 0.0 ? katric::mix_in_degrees(cost, degrees, edge_weight, graph.comm()) : cost;
        auto const move  = katric::plan_move(degrees, mixed, 1, graph.comm());
        std::vector<VertexId> firsts(static_cast<std::size_t>(graph.comm().size()));
        std::vector<VertexId> lasts(firsts.size());
        MPI_Allgather(&move.vertex_range.first, 1, MPI_UINT64_T, firsts.data(), 1, MPI_UINT64_T, MPI_COMM_WORLD);
        MPI_Allgather(&move.vertex_range.second, 1, MPI_UINT64_T, lasts.data(), 1, MPI_UINT64_T, MPI_COMM_WORLD);
        ASSERT_EQ(start.size(), firsts.size());
        for (std::size_t r = 0; r < firsts.size(); ++r) {
            if (firsts[r] < lasts[r]) {
                EXPECT_EQ(start[r], firsts[r]) << "rank " << r << ", edge weight " << edge_weight;
            }
        }
        auto const rank_of = [&](VertexId u) {
            return static_cast<std::size_t>(std::ranges::upper_bound(firsts, u) - firsts.begin() - 1);
        };
        auto const send = katric::send_costs(graph, conf, orientation, cost);
        ASSERT_EQ(send.size(), last - first);
        for (auto v = first; v < last; ++v) {
            std::size_t              out_degree = 0;
            std::vector<std::size_t> ranks;
            for (auto const& e: G_full[v]) {
                if (!(key(v) < key(e.head))) {
                    continue;
                }
                ++out_degree;
                if (rank_of(e.head) != rank_of(v)) {
                    ranks.push_back(rank_of(e.head));
                }
            }
            std::ranges::sort(ranks);
            auto const destinations = static_cast<std::size_t>(std::ranges::unique(ranks).begin() - ranks.begin());
            EXPECT_EQ(send[v - first], out_degree * destinations) << "vertex " << v << ", edge weight " << edge_weight;
        }
    }
}

// --rebalance-threshold: above the cost's max/avg the input graph comes back as it was, with its degrees (so that
// preprocessing does not exchange them again); at 0 the graph is always redistributed (a new graph, no degrees yet).
// With and without the pre-check on the degree bound.
TEST_P(LoadBalancing, RebalanceThreshold) {
    for (auto const precheck: {katric::RebalancePrecheck::degree_bound, katric::RebalancePrecheck::none}) {
        katric::Config conf;
        conf.primary_cost_function = katric::CostFunction::IDPD;
        conf.rebalance_precheck    = precheck;
        conf.rebalance_threshold   = 1e9;
        auto kept = katric::primary_load_balancing(katric::graph::Graph::from_kagen(G, MPI_COMM_WORLD), conf);
        EXPECT_TRUE(kept.has_undirected_degrees());
        EXPECT_EQ(kept.numbering().local_range().first, G.vertex_range.first);
        EXPECT_EQ(kept.num_local_vertices(), G.vertex_range.second - G.vertex_range.first);
        EXPECT_EQ(kept.num_local_edges(), G.adjncy.size());
        katric::preprocessing(kept, conf); // the degrees are reused
        EXPECT_TRUE(kept.has_undirected_degrees());

        conf.rebalance_threshold = 0.0;
        auto moved = katric::primary_load_balancing(katric::graph::Graph::from_kagen(G, MPI_COMM_WORLD), conf);
        EXPECT_FALSE(moved.has_undirected_degrees());
        std::uint64_t const local  = moved.num_local_vertices();
        std::uint64_t       global = 0;
        MPI_Allreduce(&local, &global, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
        EXPECT_EQ(global, G_full.size());
    }
}

// A kept graph is oriented with the cost function's decisions (Graph::keep_orientation()); after preprocessing it
// must equal the same graph oriented by preprocessing's key, for DiTriC and CETRIC (the ghosts' out-edges).
TEST_P(LoadBalancing, KeptOrientationMatchesKey) {
    for (bool const contraction: {false, true}) {
        katric::Config conf;
        conf.primary_cost_function = katric::CostFunction::IDPD;
        conf.rebalance_threshold   = 1e9;
        conf.contraction           = contraction;
        auto kept = katric::primary_load_balancing(katric::graph::Graph::from_kagen(G, MPI_COMM_WORLD), conf);
        ASSERT_TRUE(kept.has_kept_orientation());
        katric::preprocessing(kept, conf);
        EXPECT_FALSE(kept.has_kept_orientation());

        auto reference = katric::graph::Graph::from_kagen(G, MPI_COMM_WORLD);
        katric::preprocessing(reference, conf);
        for (auto const v: reference.local_vertices()) {
            auto const expected = reference.local_neighbors(v);
            auto const actual   = kept.local_neighbors(v);
            EXPECT_TRUE(std::ranges::equal(expected, actual)) << "vertex " << reference.global_id(v);
        }
        if (contraction) {
            for (auto const ghost: reference.ghosts()) {
                EXPECT_TRUE(std::ranges::equal(reference.ghost_out_neighbors(ghost), kept.ghost_out_neighbors(ghost)));
            }
        }
    }
}

// --move-out-edges: the redistributed graph comes back oriented and with its degrees; after preprocessing it must equal
// the one redistributed with all edges: ranges, out-neighbors, degrees of both endpoints. With and without
// --primary-edge-weight; with CETRIC also the same ghosts' out-edges.
TEST_P(LoadBalancing, MoveOutEdges) {
    for (auto const function: {katric::CostFunction::DPD, katric::CostFunction::IDPD, katric::CostFunction::IOD}) {
        for (auto const& [edge_weight, contraction]: {std::pair(0.0, false), {0.25, false}, {0.0, true}, {0.25, true}}) {
            katric::Config conf;
            conf.primary_cost_function = function;
            conf.rebalance_threshold   = 0.0;
            conf.primary_edge_weight   = edge_weight;
            conf.contraction           = contraction;
            auto const balance = [&](bool move_out_edges) {
                conf.move_out_edges = move_out_edges;
                return katric::primary_load_balancing(katric::graph::Graph::from_kagen(G, MPI_COMM_WORLD), conf);
            };
            auto reference = balance(false);
            ASSERT_FALSE(reference.is_oriented());
            katric::preprocessing(reference, conf);
            auto moved = balance(true);
            ASSERT_TRUE(moved.is_oriented());
            katric::preprocessing(moved, conf);

            ASSERT_EQ(moved.numbering().local_range(), reference.numbering().local_range());
            for (auto const v: reference.local_vertices()) {
                EXPECT_EQ(moved.undirected_degree(v), reference.undirected_degree(v));
                // the ghosts differ (here only heads of out-edges), so the handles do, too
                auto const expected = reference.local_neighbors(v);
                auto const actual   = moved.local_neighbors(v);
                ASSERT_EQ(actual.size(), expected.size()) << "vertex " << reference.global_id(v);
                for (std::size_t i = 0; i < expected.size(); ++i) {
                    EXPECT_EQ(moved.global_id(actual[i]), reference.global_id(expected[i]));
                    EXPECT_EQ(moved.undirected_degree(actual[i]), reference.undirected_degree(expected[i]));
                }
            }
            ASSERT_EQ(moved.has_ghost_out_edges(), contraction);
            if (contraction) {
                // as (ghost, local head) in global ids
                auto const ghost_edges = [](katric::graph::Graph const& graph) {
                    std::vector<std::pair<VertexId, VertexId>> result;
                    for (auto const ghost: graph.ghosts()) {
                        for (auto const head: graph.ghost_out_neighbors(ghost)) {
                            result.emplace_back(graph.global_id(ghost), graph.global_id(head));
                        }
                    }
                    return result;
                };
                EXPECT_EQ(ghost_edges(moved), ghost_edges(reference));
            }
        }
    }
}

// --hot-target-selection hubs with IOD: the hubs cost nothing, their work is charged to their in-neighbors, and the total
// cost over all ranks stays the same.
TEST_P(LoadBalancing, HubsChargedToSenders) {
    katric::Config conf;
    conf.primary_cost_function = katric::CostFunction::IOD;
    conf.hot_target_selection  = katric::HotTargetSelection::hubs;
    auto graph = katric::graph::Graph::from_kagen(G, MPI_COMM_WORLD);
    graph.exchange_ghost_degrees(conf.degree_exchange, katric::MessageTag::CostFunction);
    auto const orientation = katric::cost_orientation(graph);
    auto const iod =
        katric::vertex_costs(graph, conf, orientation, [](katric::graph::VertexHandle) -> std::uint64_t { return 0; });
    auto const total = [](std::vector<std::size_t> const& cost) {
        std::uint64_t sum = std::accumulate(cost.begin(), cost.end(), std::uint64_t{0});
        MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
        return sum;
    };
    for (double const budget: {0.1, 1.0, 100.0}) {
        conf.hub_budget = budget;
        auto const hubs = katric::gather_hubs(graph, conf, [&](std::size_t edge) -> bool {
            return orientation.is_out_edge[edge];
        });
        auto cost = iod;
        katric::charge_hubs_to_senders(graph, orientation, hubs, cost);
        EXPECT_EQ(total(cost), total(iod));
        hubs.for_each([&](VertexId u, auto neighbors) {
            EXPECT_TRUE(std::ranges::is_sorted(neighbors));
            if (graph.is_local_id(u)) {
                EXPECT_EQ(neighbors.size(), orientation.local_out_degree[graph.to_local_index(graph.handle(u))]);
            }
        });
    }
}

// --hub-budget-words W: the hubs' lists (d+(u) + 2 words each) fit W, whatever --hub-budget says, and a larger W
// selects at least as many hubs.
TEST_P(LoadBalancing, HubBudgetWords) {
    katric::Config conf;
    conf.primary_cost_function = katric::CostFunction::IOD;
    conf.hot_target_selection  = katric::HotTargetSelection::hubs;
    conf.hub_budget            = 100.0;
    auto graph = katric::graph::Graph::from_kagen(G, MPI_COMM_WORLD);
    graph.exchange_ghost_degrees(conf.degree_exchange, katric::MessageTag::CostFunction);
    auto const orientation = katric::cost_orientation(graph);
    std::size_t last_hubs  = 0;
    for (std::uint64_t const words: {1, 8, 64, 1024}) {
        conf.hub_budget_words = words;
        auto const hubs = katric::gather_hubs(graph, conf, [&](std::size_t edge) -> bool {
            return orientation.is_out_edge[edge];
        });
        std::uint64_t used  = 0;
        std::size_t   count = 0;
        hubs.for_each([&](VertexId, auto neighbors) {
            used += neighbors.size() + 2;
            ++count;
        });
        EXPECT_LE(used, words);
        EXPECT_GE(count, last_hubs);
        last_hubs = count;
    }
}

// --primary-edge-weight: mix_in_degrees() gives each vertex (1 - b) cost/C + b degree/M, scaled to 2^60; with b = 0.5
// and the cost of vertex v being v % 7 (some zero), compared with the same formula on the full graph. Then the whole
// load balancing with it: every vertex and edge arrives once.
TEST_P(LoadBalancing, EdgeWeight) {
    auto const cost_of = [](VertexId v) -> std::size_t { return v % 7; };
    std::vector<std::size_t> cost;
    for (auto v = G.vertex_range.first; v < G.vertex_range.second; ++v) {
        cost.push_back(cost_of(v));
    }
    double const  b     = 0.5;
    auto const    mixed = katric::mix_in_degrees(cost, G, b, MPI_COMM_WORLD);
    std::uint64_t C = 0, M = 0;
    for (VertexId v = 0; v < G_full.size(); ++v) {
        C += cost_of(v);
        M += G_full[v].size();
    }
    for (auto v = G.vertex_range.first; v < G.vertex_range.second; ++v) {
        double const expected = 0x1p60 * (1.0 - b) / static_cast<double>(C) * static_cast<double>(cost_of(v))
                                + 0x1p60 * b / static_cast<double>(M) * static_cast<double>(G_full[v].size());
        EXPECT_EQ(mixed[v - G.vertex_range.first], static_cast<std::size_t>(expected)) << "vertex " << v;
    }

    katric::Config conf;
    conf.primary_cost_function = katric::CostFunction::IDPD;
    conf.rebalance_threshold   = 0.0;
    conf.primary_edge_weight   = b;
    auto moved = katric::primary_load_balancing(katric::graph::Graph::from_kagen(G, MPI_COMM_WORLD), conf);
    std::array<std::uint64_t, 2> local{moved.num_local_vertices(), moved.num_local_edges()}, global{};
    MPI_Allreduce(local.data(), global.data(), 2, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    EXPECT_EQ(global[0], G_full.size());
    EXPECT_EQ(global[1], M);
}

const char* graphs[] = {"examples/metis-sample.metis", "examples/triangle.metis", "examples/com-amazon.metis"};
INSTANTIATE_TEST_SUITE_P(SimpleGraphs, LoadBalancing, ::testing::ValuesIn(graphs));
} // namespace
