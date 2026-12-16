/*
 * Copyright (c) 2020-2023 Tim Niklas Uhl
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// Intersections of two sorted neighborhoods (ascending, no duplicates), by the
// method of `--intersection-method`.
#pragma once

#include <algorithm>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/ranges.h>
#include <kassert/kassert.hpp>

#include "katric/config.h"

namespace katric {

/// A range the intersections read (as const): random access and sized, for
/// the binary searches and the methods' size tests. Sortedness is a
/// precondition, checked with assertions on.
template <typename R>
concept IntersectableRange = std::ranges::random_access_range<R const> &&
                             std::ranges::sized_range<R const>;

/// Two ranges to intersect: elements comparable with each other.
template <typename R1, typename R2>
concept IntersectableRanges =
    IntersectableRange<R1> && IntersectableRange<R2> &&
    std::totally_ordered_with<std::ranges::range_reference_t<R1 const>,
                              std::ranges::range_reference_t<R2 const>>;

/// Called with each common element, taken from either range.
template <typename F, typename R1, typename R2>
concept IntersectionCallback =
    std::invocable<F&, std::ranges::range_reference_t<R1 const>> &&
    std::invocable<F&, std::ranges::range_reference_t<R2 const>>;

/// The elements an intersection touched (merges: the positions consumed of
/// each side; hash: the probes, `right`, and the inserts, `left`).
struct IntersectionSteps {
  std::size_t left = 0;
  std::size_t right = 0;
};

/// Walks both ranges once: O(|left| + |right|); stops at the end of either.
template <typename R1, typename R2, typename F>
  requires IntersectableRanges<R1, R2> && IntersectionCallback<F, R1, R2>
auto merge_intersection(R1 const& left, R2 const& right, F on_intersection)
    -> IntersectionSteps {
  auto const begin1 = std::ranges::begin(left);
  auto const begin2 = std::ranges::begin(right);
  auto first1 = begin1;
  auto const last1 = std::ranges::end(left);
  auto first2 = begin2;
  auto const last2 = std::ranges::end(right);
  while (first1 != last1 && first2 != last2) {
    if (*first1 < *first2) {
      ++first1;
    } else if (*first2 < *first1) {
      ++first2;
    } else {
      on_intersection(*first1);
      ++first1;
      ++first2;
    }
  }
  return {static_cast<std::size_t>(first1 - begin1),
          static_cast<std::size_t>(first2 - begin2)};
}

/// The merge without data-dependent branches for advancing: both positions
/// move by the comparison results; only the (rare) match branches.
template <typename R1, typename R2, typename F>
  requires IntersectableRanges<R1, R2> && IntersectionCallback<F, R1, R2>
auto branchless_merge_intersection(R1 const& left,
                                   R2 const& right,
                                   F on_intersection) -> IntersectionSteps {
  auto const first1 = std::ranges::begin(left);
  auto const first2 = std::ranges::begin(right);
  auto const size1 = static_cast<std::size_t>(std::ranges::size(left));
  auto const size2 = static_cast<std::size_t>(std::ranges::size(right));
  std::size_t i = 0;
  std::size_t j = 0;
  while (i < size1 && j < size2) {
    auto const a = first1[static_cast<std::ptrdiff_t>(i)];
    auto const b = first2[static_cast<std::ptrdiff_t>(j)];
    if (a == b) {
      on_intersection(a);
    }
    i += static_cast<std::size_t>(!(b < a));
    j += static_cast<std::size_t>(!(a < b));
  }
  return {i, j};
}

/// An open-addressing set of 64-bit ids (linear probing, load <= 1/4,
/// Fibonacci hashing), filled with one list and probed with others, then
/// cleared by its inserted keys (as Tom2D's hmap). The table grows, never
/// shrinks; one per thread.
class IdHashSet {
public:
  static constexpr std::uint64_t empty =
      std::numeric_limits<std::uint64_t>::max();

  template <typename R>
  void fill(R const& keys) {
    std::size_t const needed = std::max<std::size_t>(
        16, std::bit_ceil(4 * std::ranges::size(keys) + 1));
    if (table_.size() < needed) {
      table_.assign(needed, empty);
      shift_ = 64 - std::countr_zero(needed);
    }
    mask_ = table_.size() - 1;
    for (auto const key : keys) {
      std::size_t slot = hash(key);
      while (table_[slot] != empty && table_[slot] != key) {
        slot = (slot + 1) & mask_;
      }
      table_[slot] = key;
    }
  }
  /// Calls `on_hit` for each element of `probes` in the set.
  template <typename R, typename F>
  void probe(R const& probes, F& on_hit) const {
    for (auto const key : probes) {
      std::size_t slot = hash(key);
      while (table_[slot] != key && table_[slot] != empty) {
        slot = (slot + 1) & mask_;
      }
      if (table_[slot] == key) {
        on_hit(key);
      }
    }
  }
  template <typename R>
  void clear(R const& keys) {
    for (auto const key : keys) {
      std::size_t slot = hash(key);
      while (table_[slot] != key) {
        slot = (slot + 1) & mask_;
      }
      table_[slot] = empty;
    }
    // linear probing: a later key of a cluster may now sit behind a hole; the
    // search above does not stop at holes, and every key was inserted
  }

private:
  [[nodiscard]] auto hash(std::uint64_t key) const -> std::size_t {
    return static_cast<std::size_t>((key * 0x9E3779B97F4A7C15ULL) >> shift_) &
           mask_;
  }
  std::vector<std::uint64_t> table_;
  std::size_t mask_ = 0;
  int shift_ = 64;
};

/// One hash set per thread for hash_intersection().
inline auto thread_hash_set() -> IdHashSet& {
  thread_local IdHashSet set;
  return set;
}

/// Hashes the smaller range and probes it with the larger one.
template <typename R1, typename R2, typename F>
  requires IntersectableRanges<R1, R2> && IntersectionCallback<F, R1, R2>
auto hash_intersection(R1 const& left, R2 const& right, F on_intersection)
    -> IntersectionSteps {
  auto& set = thread_hash_set();
  auto const run = [&](auto const& smaller, auto const& larger) {
    set.fill(smaller);
    set.probe(larger, on_intersection);
    set.clear(smaller);
  };
  if (std::ranges::size(left) <= std::ranges::size(right)) {
    run(left, right);
    return {std::ranges::size(left), std::ranges::size(right)};
  }
  run(right, left);
  return {std::ranges::size(left), std::ranges::size(right)};
}

/// Looks up each element of the smaller range in the larger one:
/// O(min · log max).
template <typename R1, typename R2, typename F>
  requires IntersectableRanges<R1, R2> && IntersectionCallback<F, R1, R2>
void binary_search_intersection(R1 const& left,
                                R2 const& right,
                                F on_intersection) {
  auto const search = [&](auto&& smaller, auto&& larger) -> void {
    for (auto&& element : smaller) {
      if (std::ranges::binary_search(larger, element)) {
        on_intersection(element);
      }
    }
  };
  if (std::ranges::size(left) <= std::ranges::size(right)) {
    search(left, right);
  } else {
    search(right, left);
  }
}

namespace internal {

/// binary_intersection on subranges, so that the recursion keeps one type per
/// side. The pivot (middle of the smaller side) is excluded from both halves,
/// so each call shrinks a side: the depth is at most log |left| + log |right|.
template <typename I1, typename I2, typename F>
void binary_intersection(std::ranges::subrange<I1> left,
                         std::ranges::subrange<I2> right,
                         F& on_intersection,
                         std::size_t cutoff) {
  if (left.size() <= cutoff && right.size() <= cutoff) {
    merge_intersection(left, right, on_intersection);
    return;
  }
  if (left.empty() || right.empty()) {
    return;
  }
  if (left.size() <= right.size()) {
    auto const pivot1 = left.begin() + (left.size() / 2);
    auto pivot2 = std::ranges::lower_bound(right, *pivot1);
    binary_intersection(std::ranges::subrange(left.begin(), pivot1),
                        std::ranges::subrange(right.begin(), pivot2),
                        on_intersection, cutoff);
    if (pivot2 != right.end() && !(*pivot1 < *pivot2)) {
      on_intersection(*pivot1);
      ++pivot2;
    }
    binary_intersection(std::ranges::subrange(pivot1 + 1, left.end()),
                        std::ranges::subrange(pivot2, right.end()),
                        on_intersection, cutoff);
  } else {
    auto const pivot2 = right.begin() + (right.size() / 2);
    auto pivot1 = std::ranges::lower_bound(left, *pivot2);
    binary_intersection(std::ranges::subrange(left.begin(), pivot1),
                        std::ranges::subrange(right.begin(), pivot2),
                        on_intersection, cutoff);
    if (pivot1 != left.end() && !(*pivot2 < *pivot1)) {
      on_intersection(*pivot2);
      ++pivot1;
    }
    binary_intersection(std::ranges::subrange(pivot1, left.end()),
                        std::ranges::subrange(pivot2 + 1, right.end()),
                        on_intersection, cutoff);
  }
}

}  // namespace internal

/// Divide and conquer: splits the smaller range at its middle, finds the
/// pivot in the larger one by binary search, and recurses on both sides; parts
/// with both sides at most `cutoff` long are merged.
template <typename R1, typename R2, typename F>
  requires IntersectableRanges<R1, R2> && IntersectionCallback<F, R1, R2>
void binary_intersection(R1 const& left,
                         R2 const& right,
                         F on_intersection,
                         std::size_t cutoff) {
  internal::binary_intersection(std::ranges::subrange(left),
                                std::ranges::subrange(right), on_intersection,
                                cutoff);
}

/// Intersects two sorted ranges with the method of `--intersection-method`;
/// calls `on_intersection` per common element. Returns the elements the
/// merges consumed (IntersectionSteps); the other methods report both sizes.
template <typename R1, typename R2, typename F>
  requires IntersectableRanges<R1, R2> && IntersectionCallback<F, R1, R2>
auto intersection(R1 const& left,
                  R2 const& right,
                  F on_intersection,
                  Config const& conf) -> IntersectionSteps {
  KASSERT(std::ranges::is_sorted(left), fmt::format("{}", left));
  KASSERT(std::ranges::adjacent_find(left) == std::ranges::end(left));
  KASSERT(std::ranges::is_sorted(right), fmt::format("{}", right));
  KASSERT(std::ranges::adjacent_find(right) == std::ranges::end(right));

  switch (conf.intersection_method) {
    case IntersectionMethod::merge:
      return merge_intersection(left, right, on_intersection);
    case IntersectionMethod::merge_branchless:
      return branchless_merge_intersection(left, right, on_intersection);
    case IntersectionMethod::hash:
    case IntersectionMethod::hash_multi:
    case IntersectionMethod::min_side:
      // ids only (the global phase); handles (the local phase) are merged
      if constexpr (std::is_integral_v<std::ranges::range_value_t<R1>> &&
                    std::is_integral_v<std::ranges::range_value_t<R2>>) {
        return hash_intersection(left, right, on_intersection);
      } else {
        return merge_intersection(left, right, on_intersection);
      }
    case IntersectionMethod::binary_search:
      binary_search_intersection(left, right, on_intersection);
      break;
    case IntersectionMethod::binary:
      binary_intersection(left, right, on_intersection,
                          conf.binary_intersection_cutoff);
      break;
    case IntersectionMethod::hybrid: {
      // binary search if min · log max < scale · (min + max), the two costs
      // above; log2 as the bit width (an integer, enough for a cutoff)
      std::size_t const size_left = std::ranges::size(left);
      std::size_t const size_right = std::ranges::size(right);
      std::size_t const smaller = std::min(size_left, size_right);
      std::size_t const larger = std::max(size_left, size_right);
      auto const search_cost = static_cast<double>(
          smaller * static_cast<std::size_t>(std::bit_width(larger)));
      if (search_cost <
          conf.hybrid_cutoff_scale * static_cast<double>(smaller + larger)) {
        binary_search_intersection(left, right, on_intersection);
      } else {
        return merge_intersection(left, right, on_intersection);
      }
      break;
    }
  }
  return {std::ranges::size(left), std::ranges::size(right)};
}

}  // namespace katric
