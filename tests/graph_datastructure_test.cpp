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
#include <cstddef>
#include <numeric>
#include <random>
#include <vector>

#include <gmock/gmock-matchers.h>
#include <gtest/gtest.h>
#include <mpi.h>

#include "katric/graph/graph.h"
#include "test_graphs.h"

namespace {
using katric::testing::Edge;
using katric::graph::VertexHandle;
using katric::graph::VertexId;

TEST(InputGraphTest, neighbors_ghosts_and_handles) {
    auto const input  = "examples/hiv.metis";
    auto const G_full = katric::testing::read_full_graph(input);
    auto const local  = katric::testing::read_local_graph(input);
    auto const G      = katric::graph::Graph::from_kagen(local, MPI_COMM_WORLD);
    auto const& numbering = G.numbering();

    // every local vertex has its full neighborhood, in global ids
    for (VertexHandle const v: G.local_vertices()) {
        VertexId const      v_global = G.global_id(v);
        std::vector<Edge> edges;
        for (VertexHandle const u: G.local_neighbors(v)) {
            edges.emplace_back(v_global, G.global_id(u));
            EXPECT_EQ(numbering.handle(G.global_id(u)), u);
        }
        EXPECT_THAT(edges, testing::UnorderedElementsAreArray(G_full[v_global]));
    }
    // the ghosts are sorted by global id, owned elsewhere, and their owners' ranges contain them
    for (VertexHandle const g: G.ghosts()) {
        EXPECT_FALSE(G.is_local(g));
        EXPECT_TRUE(numbering.distribution().is_local(G.global_id(g), G.owner(g)));
    }
    for (std::size_t i = 1; i < G.num_ghosts(); ++i) {
        EXPECT_LT(G.global_id(numbering.ghost_handle(i - 1)), G.global_id(numbering.ghost_handle(i)));
    }
    // every vertex is local on exactly one rank
    std::size_t const local_count = G.num_local_vertices();
    std::size_t       total       = 0;
    MPI_Allreduce(&local_count, &total, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    EXPECT_EQ(total, G_full.size());
}

// A fan (hub 0 adjacent to all, path 1-2-...-(n-1)) with shuffled neighborhoods, split into equal vertex ranges: the
// hub's rank has a ghost per cut edge, the other ranks share ghost 0. The sizes give heads of 8, 12 and 17 bits (one,
// two and three radix passes).
TEST(InputGraphTest, hub_with_distinct_ghosts_and_shuffled_neighborhoods) {
    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    for (VertexId const n: {VertexId{200}, VertexId{3000}, VertexId{70000}}) {
        auto const   p     = static_cast<VertexId>(size);
        VertexId const first = n * static_cast<VertexId>(rank) / p;
        VertexId const last  = n * static_cast<VertexId>(rank + 1) / p;
        kagen::Graph   input;
        input.vertex_range   = {first, last};
        input.representation = kagen::GraphRepresentation::CSR;
        input.xadj.push_back(0);
        std::mt19937_64 random(n + static_cast<VertexId>(rank));
        for (VertexId v = first; v < last; ++v) {
            auto const begin = input.adjncy.size();
            if (v == 0) {
                for (VertexId u = 1; u < n; ++u) {
                    input.adjncy.push_back(u);
                }
            } else {
                input.adjncy.push_back(0);
                if (v > 1) {
                    input.adjncy.push_back(v - 1);
                }
                if (v + 1 < n) {
                    input.adjncy.push_back(v + 1);
                }
            }
            std::shuffle(input.adjncy.begin() + static_cast<std::ptrdiff_t>(begin), input.adjncy.end(), random);
            input.xadj.push_back(input.adjncy.size());
        }
        auto const G = katric::graph::Graph::from_kagen(input, MPI_COMM_WORLD);

        // the neighborhoods in the input's order, and the ghosts are the distinct cut heads, sorted
        std::vector<VertexId> cut_heads;
        for (VertexHandle const v: G.local_vertices()) {
            auto const index     = G.to_local_index(v);
            auto const neighbors = G.local_neighbors(v);
            ASSERT_EQ(neighbors.size(), input.xadj[index + 1] - input.xadj[index]);
            for (std::size_t i = 0; i < neighbors.size(); ++i) {
                VertexId const head = input.adjncy[input.xadj[index] + i];
                EXPECT_EQ(G.global_id(neighbors[i]), head);
                EXPECT_EQ(G.is_local(neighbors[i]), head >= first && head < last);
                if (head < first || head >= last) {
                    cut_heads.push_back(head);
                }
            }
        }
        std::ranges::sort(cut_heads);
        cut_heads.erase(std::unique(cut_heads.begin(), cut_heads.end()), cut_heads.end());
        std::vector<VertexId> ghost_ids;
        for (VertexHandle const g: G.ghosts()) {
            ghost_ids.push_back(G.global_id(g));
        }
        EXPECT_EQ(ghost_ids, cut_heads);
    }
}
} // namespace
