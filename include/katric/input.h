// Input graph generation and reading via KaGen.
#pragma once

#include <kamping/v2/comm.hpp>
#include <string>

#include <kagen.h>
#include <mpi.h>

namespace katric {

/// Generates or reads the input graph as described by a KaGen option string,
/// e.g. "rgg2d;n=16384;m=131072;seed=7" or
/// "file;filename=graph.metis;input_format=metis;distribution=balance-edges".
/// With print_statistics, KaGen prints its banner, the generator
/// configuration and the vertices and edges per rank (min / mean / max / SD,
/// imbalance) on rank 0, as KaCCv2 does; a few reductions.
inline auto generate_input(std::string const& kagen_option_string,
                           kamping::v2::comm_view comm,
                           bool print_statistics = false) -> kagen::Graph {
  kagen::KaGen gen(comm.mpi_handle());
  if (print_statistics) {
    gen.EnableBasicStatistics();
  }
  gen.UseCSRRepresentation();
  return gen.GenerateFromOptionString(kagen_option_string);
}

}  // namespace katric
