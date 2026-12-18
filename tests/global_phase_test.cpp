// The triangles the global phase lists, not only their number.
#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <mpi.h>

#include "katric/config.h"
#include "katric/graph/graph.h"
#include "katric/phases/global.h"
#include "katric/phases/local.h"
#include "katric/phases/preprocessing.h"
#include "katric/triangle_counter.h"
#include "test_graphs.h"

namespace {
using katric::Triangle;

/// All ranks' triangles after the local and the global phase, normalized and sorted, on every rank.
std::vector<Triangle> list_triangles(std::string const& file, katric::Config const& conf) {
    auto G = katric::graph::Graph::from_kagen(katric::testing::read_local_graph(file), MPI_COMM_WORLD);
    katric::preprocessing(G, conf);
    katric::TriangleCounter triangles;
    katric::local_phase(G, conf, triangles);
    katric::global_ids(G, conf);
    katric::global_phase(G, conf, 0, triangles);

    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int const        count = static_cast<int>(3 * triangles.triangles().size());
    std::vector<int> counts(static_cast<std::size_t>(size));
    MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    std::vector<int> displacements(counts.size(), 0);
    for (std::size_t i = 1; i < counts.size(); ++i) {
        displacements[i] = displacements[i - 1] + counts[i - 1];
    }
    static_assert(sizeof(Triangle) == 3 * sizeof(std::uint64_t));
    std::vector<Triangle> all(static_cast<std::size_t>(displacements.back() + counts.back()) / 3);
    MPI_Allgatherv(
        triangles.triangles().data(), count, MPI_UINT64_T, all.data(), counts.data(), displacements.data(),
        MPI_UINT64_T, MPI_COMM_WORLD
    );
    std::ranges::sort(all);
    return all;
}

/// The triangles of the whole graph, sorted.
std::vector<Triangle> reference(std::string const& file) {
    auto const                                    edges = katric::testing::read_full_graph(file);
    std::vector<std::vector<katric::graph::VertexId>> up(edges.size());
    for (std::size_t v = 0; v < edges.size(); ++v) {
        for (auto const& edge: edges[v]) {
            if (edge.head > v) {
                up[v].push_back(edge.head);
            }
        }
        std::ranges::sort(up[v]);
    }
    std::vector<Triangle> result;
    for (std::size_t v = 0; v < up.size(); ++v) {
        for (auto const u: up[v]) {
            for (auto const w: up[u]) {
                if (std::ranges::binary_search(up[v], w)) {
                    result.push_back({v, u, w});
                }
            }
        }
    }
    std::ranges::sort(result);
    return result;
}

// --share-neighborhoods: every triangle of every sender is listed, also if a group is split over several messages (small
// buffers), with each intersection that handles a message of several senders differently, and with CETRIC.
TEST(GlobalPhase, SharedNeighborhoodsListAllTriangles) {
    if constexpr (!KASSERT_ENABLED(kassert::assert::normal)) {
        GTEST_SKIP() << "triangles are recorded only with assertions";
    }
    for (std::string const file: {"examples/link-farm.metis", "examples/hiv.metis"}) {
        auto const expected = reference(file);
        for (auto const method: {katric::IntersectionMethod::merge, katric::IntersectionMethod::hash_multi}) {
            for (bool const contraction: {false, true}) {
                for (bool const trimming: {false, true}) {
                    for (std::size_t const buffer_size: {256U, 4096U}) {
                        katric::Config conf;
                        conf.share_neighborhoods = true;
                        conf.intersection_method = method;
                        conf.contraction         = contraction;
                        conf.message_trimming    = trimming;
                        conf.buffer_size         = buffer_size;
                        EXPECT_EQ(list_triangles(file, conf), expected)
                            << file << " contraction " << contraction << " trimming " << trimming;
                    }
                }
            }
        }
    }
}
} // namespace
