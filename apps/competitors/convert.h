// Conversions of KaGen's input into what a competitor's own file reader would
// produce. They run in ingest(), untimed (notes/competitors.md, decision 2).
// Neighbourhoods are never assumed to be sorted: KaGen gives no such guarantee.
// A competitor that needs sorted ones sorts them in its timed preprocessing
// (sort_neighbourhoods()), as KaTric does.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <kagen.h>
#include <mpi.h>

namespace katric::competitors {

/// The first vertex of every rank, and the global vertex count at the end
/// (|comm| + 1 entries). Ranks without vertices are handled.
inline auto vertex_distribution(kagen::Graph const& graph, MPI_Comm comm)
    -> std::vector<std::int64_t> {
  return kagen::BuildVertexDistribution<std::int64_t>(graph, MPI_INT64_T, comm);
}

/// The local part of the input as a CSR with 64-bit vertex ids (`xadj` indexed
/// by local vertex, `adjncy` holds global ids), in KaGen's order.
struct Csr {
  std::vector<std::int64_t> xadj;
  std::vector<std::int64_t> adjncy;
};

/// Takes KaGen's CSR representation (katric::generate_input()).
inline auto csr(kagen::Graph const& graph) -> Csr {
  Csr csr;
  csr.xadj.assign(graph.xadj.begin(), graph.xadj.end());
  csr.adjncy.assign(graph.adjncy.begin(), graph.adjncy.end());
  return csr;
}

/// Sorts each neighbourhood of a CSR whose edges carry their head in `tail_`
/// (TriC's and xxtric's Edge) by head id, in place.
template <typename Xadj, typename Edges>
void sort_neighbourhoods(Xadj const& xadj, Edges& edges) {
  for (std::size_t vertex = 0; vertex + 1 < xadj.size(); ++vertex) {
    std::sort(edges.begin() + xadj[vertex], edges.begin() + xadj[vertex + 1],
              [](auto const& lhs, auto const& rhs) -> bool {
                return lhs.tail_ < rhs.tail_;
              });
  }
}

}  // namespace katric::competitors
