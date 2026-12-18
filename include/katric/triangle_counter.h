// The triangles one rank finds over the phases of a run.
#pragma once

#include <algorithm>
#include <compare>
#include <cstddef>
#include <ostream>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <caliper/cali.h>
#include <fmt/format.h>
#include <mpi.h>
#include <spdlog/spdlog.h>
#include <kamping/v2/collectives/reduce.hpp>
#include <kamping/v2/comm.hpp>
#include <kamping/v2/views/ref_single_view.hpp>
#include <kassert/kassert.hpp>

#include "katric/graph/graph.h"

namespace katric {

/// A triangle by the global ids of its vertices.
struct Triangle {
  graph::VertexId x;
  graph::VertexId y;
  graph::VertexId z;

  /// Sorts the vertices ascending.
  void normalize() {
    if (x > y) {
      std::swap(x, y);
    }
    if (y > z) {
      std::swap(y, z);
    }
    if (x > y) {
      std::swap(x, y);
    }
  }

  friend auto operator==(Triangle const&, Triangle const&) -> bool = default;
  /// Lexicographic by (x, y, z).
  friend auto operator<=>(Triangle const&, Triangle const&) = default;
  friend auto operator<<(std::ostream& out, Triangle const& triangle)
      -> std::ostream& {
    return out << "(" << triangle.x << ", " << triangle.y << ", " << triangle.z
               << ")";
  }
};

/// For fmt (log messages): "(x, y, z)".
inline auto format_as(Triangle const& triangle) -> std::string {
  return fmt::format("({}, {}, {})", triangle.x, triangle.y, triangle.z);
}

/// Counts the triangles of a rank and, with assertions enabled, records them to
/// check for duplicates on this rank (verify()).
class TriangleCounter {
public:
  /// Counts a triangle (by global ids) found by a phase's kernel; with
  /// assertions enabled, also records it.
  void record(Triangle triangle) {
    ++count_;
    SPDLOG_DEBUG("{}", triangle);
    if constexpr (KASSERT_ENABLED(kassert::assert::normal)) {
      triangle.normalize();
      triangles_.push_back(triangle);
    }
  }

  /// record() of the triangles (v, u, w) for every v in `vs` (`num_vs`, read by
  /// the caller before its loop over the w). Without assertions a single
  /// addition: this runs for every triangle of the global phase.
  void record_all(std::span<graph::VertexId const> vs, std::size_t num_vs,
                  graph::VertexId u, graph::VertexId w) {
    if constexpr (KASSERT_ENABLED(kassert::assert::normal)) {
      for (graph::VertexId const v : vs) {
        record(Triangle{v, u, w});
      }
    } else {
      count_ += num_vs;
    }
  }

  /// The triangles found on this rank.
  [[nodiscard]] auto count() const -> std::size_t { return count_; }

  /// The triangles found on this rank (empty without assertions).
  [[nodiscard]] auto triangles() const -> std::vector<Triangle> const& {
    return triangles_;
  }

  /// Checks, with assertions enabled, that no triangle was found twice on this
  /// rank. A triangle found on two ranks goes unnoticed here; `--verify`
  /// compares the total with a sequential count.
  void verify() {
    if constexpr (KASSERT_ENABLED(kassert::assert::normal)) {
      std::ranges::sort(triangles_);
      auto duplicate = std::ranges::adjacent_find(triangles_);
      KASSERT(duplicate == triangles_.end(),
              "Duplicate triangle " << *duplicate);
    }
  }

private:
  std::size_t count_ = 0;
  std::vector<Triangle> triangles_;  // with assertions enabled
};

/// The sum of the ranks' triangle counts, on rank 0.
inline auto reduce(TriangleCounter& triangles, kamping::v2::comm_view comm)
    -> std::size_t {
  std::size_t total = 0;
  {
    CALI_CXX_MARK_SCOPE("reduce");
    auto const local = triangles.count();
    kamping::v2::reduce(std::views::single(local),
                        kamping::v2::views::ref_single(total), comm);
  }
  triangles.verify();
  return total;
}

}  // namespace katric
