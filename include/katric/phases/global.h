// The global phase on compact ids: each rank sends N+(v) of its senders v to
// the ranks of v's cut out-edges and intersects the received neighborhoods with
// its own. Messages carry global ids in global order: [v, N+(v)...].
#pragma once

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <message-queue/buffered_queue.h>
#include <mpi.h>
#include <sys/resource.h>
#include <briefkasten/aggregators.hpp>
#include <briefkasten/buffered_queue.hpp>
#include <briefkasten/grid_indirection.hpp>
#include <briefkasten/indirection.hpp>
#include <briefkasten/queue_builder.hpp>

#include "kassert/kassert.hpp"
#include "katric/caliper.h"
#include "katric/config.h"
#include "katric/graph/graph.h"
#include "katric/indirect_message_queue.h"
#include "katric/intersection.h"
#include "katric/message_statistics.h"
#include "katric/phases/hot_targets.h"
#include "katric/phases/local.h"
#include "katric/triangle_counter.h"

namespace katric {

/// The legacy message queue's buffer threshold (`--threshold`,
/// `--threshold-scale`).
/// Taken from the load-balanced graph before the orientation (`local-edges`
/// counts the undirected edges).
inline auto get_threshold(graph::Graph const& G, Config const& conf)
    -> std::size_t {
  switch (conf.threshold) {
    case Threshold::local_nodes:
      return conf.threshold_scale * G.num_local_vertices();
    case Threshold::local_edges:
      return conf.threshold_scale * G.num_local_edges();
    case Threshold::none:
      return std::numeric_limits<std::size_t>::max();
  }
  return 0;
}

/// Work counters of the global phase.
struct GlobalPhaseCounters {
  std::int64_t skipped_nodes = 0;
  std::int64_t interface_nodes = 0;
  std::int64_t wedge_checks = 0;
  std::int64_t intersection_size_global = 0;
  std::int64_t triangles = 0;

  /// Adds the counts to the open Caliper region.
  void report() const {
    profiling::counter_add("skipped_nodes", skipped_nodes);
    profiling::counter_add("interface_nodes", interface_nodes);
    profiling::counter_add("wedge_checks", wedge_checks);
    profiling::counter_add("intersection_size_global",
                           intersection_size_global);
  }
};

/// `--handle-diagnostics`: where the handler's time goes. `intersect_time` is
/// the time inside the intersections (with `--intersection-method hash` also
/// filling the message's hash set); the steps are the elements they touched:
/// merges the positions consumed of the target's N+(u) (`local`) and of the
/// message (`received`); hash the probes of N+(u) (`local`) and the inserts of
/// the message, once per message (`received`). `hits` counts per local vertex
/// how many intersections had it as the target.
struct HandleDiagnostics {
  std::chrono::steady_clock::duration intersect_time{};
  std::size_t calls = 0;
  std::size_t steps_local = 0;
  std::size_t steps_received = 0;
  /// With trimming: the entries of the targets' N+(u) above the message's
  /// largest key (degree, id), which a merge in key order would never read.
  std::size_t above_max_key = 0;
  /// Per intersection the shorter of the message and the target's N+(u): the
  /// elements an intersection scanning the shorter side (probing a kept set
  /// of the other) would touch, against steps_local.
  std::size_t min_side = 0;
  std::size_t hashed_messages = 0;
  std::size_t merged_messages = 0;
  std::vector<std::uint32_t> hits;

  /// Adds the counters to the open Caliper region (`G`: d+(u) of the targets).
  void report(graph::Graph const& G) const {
    auto const add = [](char const* name, std::uint64_t value) {
      profiling::counter_add(name, static_cast<std::int64_t>(value));
    };
    add("intersect_ns",
        static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(intersect_time)
                .count()));
    add("intersect_calls", calls);
    add("intersect_steps_local", steps_local);
    add("intersect_steps_received", steps_received);
    add("local_above_max_key", above_max_key);
    add("min_side_work", min_side);
    add("hashed_messages", hashed_messages);
    add("merged_messages", merged_messages);
    // the local side once per distinct target (the work with each N+(u)
    // scanned once), against wedge_checks (once per intersection)
    std::uint64_t distinct = 0;
    std::uint64_t distinct_work = 0;
    std::uint64_t max_hits = 0;
    for (graph::VertexHandle const u : G.local_vertices()) {
      std::uint32_t const h = hits[G.to_local_index(u)];
      if (h > 0) {
        ++distinct;
        distinct_work += G.global_neighbors(u).size();
        max_hits = std::max<std::uint64_t>(max_hits, h);
      }
    }
    add("distinct_targets", distinct);
    add("distinct_target_work", distinct_work);
    add("max_target_hits", max_hits);
  }
};

/// Separates the messages in the queue's buffers.
constexpr graph::VertexId message_end =
    std::numeric_limits<graph::VertexId>::max();

/// Appends a message (any range of global ids, e.g. a view of a message sent
/// to several ranks) to the queue's buffer for one rank, terminated by
/// `message_end`.
struct Merger {
  template <std::ranges::sized_range Message>
  auto operator()(std::vector<graph::VertexId>& buffer,
                  Message const& message,
                  int /*tag*/) const -> std::size_t {
    buffer.insert(buffer.end(), std::ranges::begin(message),
                  std::ranges::end(message));
    buffer.push_back(message_end);
    return std::ranges::size(message) + 1;
  }
};

/// Splits a received buffer into its messages at `message_end` and hands each
/// to `on_message` as a view into the buffer, valid during the call (the
/// handler runs synchronously).
struct Splitter {
  template <typename MessageFunc>
  void operator()(std::vector<graph::VertexId> const& buffer,
                  MessageFunc&& on_message,
                  int sender) const {
    auto slice_begin = buffer.begin();
    while (slice_begin != buffer.end()) {
      auto const slice_end = std::find(slice_begin, buffer.end(), message_end);
      on_message(std::span<graph::VertexId const>(slice_begin, slice_end),
                 sender);
      slice_begin = slice_end + 1;
    }
  }
};

/// `--intersection-method min-side`: hash sets of local vertices' N+(u)
/// (global ids), kept for the global phase in one pool. A set is built at a
/// vertex's second use (`use()`); open addressing, linear probing, load <= 1/2.
class KeptNeighborSets {
public:
  static constexpr std::uint64_t empty =
      std::numeric_limits<std::uint64_t>::max();
  static constexpr std::uint64_t none =
      std::numeric_limits<std::uint64_t>::max();

  explicit KeptNeighborSets(std::size_t num_local_vertices)
      : offset_(num_local_vertices, none),
        log_size_(num_local_vertices, 0),
        uses_(num_local_vertices, 0) {}

  /// Counts a use of vertex `index`; true if its set is (now) built.
  template <typename R>
  auto use(std::size_t index, R const& neighbors) -> bool {
    if (offset_[index] != none) {
      return true;
    }
    if (++uses_[index] < 2) {
      return false;
    }
    std::size_t const size = std::max<std::size_t>(
        4, std::bit_ceil(2 * std::ranges::size(neighbors)));
    int const log_size = std::countr_zero(size);
    std::size_t const offset = pool_.size();
    pool_.resize(offset + size, empty);
    for (auto const key : neighbors) {
      std::size_t slot = hash(key, log_size);
      while (pool_[offset + slot] != empty) {
        slot = (slot + 1) & (size - 1);
      }
      pool_[offset + slot] = key;
    }
    offset_[index] = offset;
    log_size_[index] = static_cast<std::uint8_t>(log_size);
    ++num_sets_;
    return true;
  }
  /// Calls `on_hit` for each element of `probes` in the (built) set of `index`.
  template <typename R, typename F>
  void probe(std::size_t index, R const& probes, F& on_hit) const {
    std::uint64_t const* table = pool_.data() + offset_[index];
    int const log_size = log_size_[index];
    std::size_t const mask = (std::size_t{1} << log_size) - 1;
    for (auto const key : probes) {
      std::size_t slot = hash(key, log_size);
      while (table[slot] != key && table[slot] != empty) {
        slot = (slot + 1) & mask;
      }
      if (table[slot] == key) {
        on_hit(key);
      }
    }
  }
  [[nodiscard]] auto num_sets() const -> std::size_t { return num_sets_; }
  [[nodiscard]] auto pool_bytes() const -> std::size_t {
    return pool_.size() * sizeof(std::uint64_t);
  }

private:
  static auto hash(std::uint64_t key, int log_size) -> std::size_t {
    return static_cast<std::size_t>((key * 0x9E3779B97F4A7C15ULL) >>
                                    (64 - log_size));
  }
  std::vector<std::uint64_t> offset_;
  std::vector<std::uint8_t> log_size_;
  std::vector<std::uint8_t> uses_;
  std::vector<std::uint64_t> pool_;
  std::size_t num_sets_ = 0;
};

/// The message of several senders begins with their number, marked by the
/// highest bit (no vertex id has it), and their ids; that of one sender with
/// its id.
constexpr graph::VertexId several_senders = graph::VertexId{1} << 63U;

/// Splits a message into its senders and the rest, the entries.
inline auto split_message(std::span<graph::VertexId const> message)
    -> std::pair<std::span<graph::VertexId const>,
                 std::span<graph::VertexId const>> {
  if ((message.front() & several_senders) == 0) {
    return {message.first(1), message.subspan(1)};
  }
  std::size_t const senders = message.front() & ~several_senders;
  return {message.subspan(1, senders), message.subspan(1 + senders)};
}

/// Replaces `message` by the start of one from `senders`.
inline void begin_message(std::vector<graph::VertexId>& message,
                          std::span<graph::VertexId const> senders) {
  message.clear();
  if (senders.size() > 1) {
    message.push_back(several_senders | senders.size());
  }
  message.insert(message.end(), senders.begin(), senders.end());
}

/// Handles a received message [v, N+(v)...] (global ids, ascending; with
/// contraction only v's cut out-edges): for every local vertex u in it, records
/// the triangles (v, u, w) for w in N+(v) ∩ N+(u). With several senders v
/// (split_message()), each intersection runs once, and its triangles are
/// recorded for every sender. Targets replicated to v's rank (`hot`) are left
/// to it.
inline void process_message(graph::Graph const& G,
                            Config const& conf,
                            HotTargets const& hot,
                            std::span<graph::VertexId const> message,
                            GlobalPhaseCounters& counters,
                            TriangleCounter& triangles,
                            HandleDiagnostics* diagnostics,
                            KeptNeighborSets* kept_sets) {
  using clock = std::chrono::steady_clock;
  auto const split = split_message(message);
  std::span<graph::VertexId const> const senders = split.first;
  std::span<graph::VertexId const> const rest = split.second;
  // `--handle-diagnostics` with trimming: the sender appended the entries'
  // largest key (post_trimmed_messages)
  bool const max_key_appended = diagnostics != nullptr && conf.message_trimming;
  auto const entries =
      max_key_appended ? rest.first(rest.size() - 2) : rest;
  auto const max_key =
      max_key_appended ? std::pair(message[message.size() - 2], message.back())
                       : std::pair(graph::VertexId{0}, graph::VertexId{0});
  KASSERT(!G.is_local_id(senders.front()));
  int const sender = hot.empty() ? -1 : G.owner_of_id(senders.front());
  KASSERT(std::ranges::is_sorted(entries));
  // `--intersection-method hash`: the message is hashed once, at its first
  // target, and every target's N+(u) is probed against it
  bool hash = conf.intersection_method == IntersectionMethod::hash;
  bool const min_side =
      conf.intersection_method == IntersectionMethod::min_side;
  // `min-side`: a target with N+(u) longer than the message is the message's
  // side (probes u's kept set)
  auto const message_side = [&](std::size_t neighbors) {
    return min_side && neighbors > entries.size();
  };
  if (conf.intersection_method == IntersectionMethod::hash_multi || min_side) {
    // `hash-multi`: hash only if at least two targets share the message (with
    // `min-side` two that scan their N+(u))
    std::size_t targets = 0;
    for (graph::VertexId const u_global : entries) {
      if (!G.is_local_id(u_global) ||
          hot.skips(G.to_local_index(G.handle(u_global)), sender)) {
        continue;
      }
      std::size_t const neighbors =
          G.global_neighbors(G.handle(u_global)).size();
      if (neighbors > 0 && !message_side(neighbors) && ++targets == 2) {
        hash = true;
        break;
      }
    }
  }
  bool hashed = false;
  auto& set = thread_hash_set();
  for (graph::VertexId const u_global : entries) {
    if (!G.is_local_id(u_global)) {
      continue;
    }
    graph::VertexHandle const u = G.handle(u_global);
    if (hot.skips(G.to_local_index(u), sender)) {
      continue;  // intersected at v's rank
    }
    auto const u_neighbors = G.global_neighbors(u);
    // nothing to intersect (CETRIC: u has no cut edges)
    if (u_neighbors.empty()) {
      continue;
    }
    // for the edge (v, u) we check the open wedges (v, u, w) for w in N+(u)
    counters.wedge_checks += u_neighbors.size();
    counters.intersection_size_global += entries.size() + u_neighbors.size();
    clock::time_point start;
    if (diagnostics != nullptr) {
      start = clock::now();
    }
    IntersectionSteps steps;
    auto const intersect = [&](auto const& on_triangle) {
      if (message_side(u_neighbors.size()) &&
          kept_sets->use(G.to_local_index(u), u_neighbors)) {
        kept_sets->probe(G.to_local_index(u), entries, on_triangle);
        steps.right = entries.size();
      } else if (message_side(u_neighbors.size())) {
        // first use of u's set: merge
        steps = merge_intersection(u_neighbors, entries, on_triangle);
      } else if (hash) {
        if (!hashed) {
          set.fill(entries);
          hashed = true;
          steps.right = entries.size();
        }
        set.probe(u_neighbors, on_triangle);
        steps.left = u_neighbors.size();
      } else {
        // hash-multi / min-side with a single target: merge
        steps =
            conf.intersection_method == IntersectionMethod::hash_multi || min_side
                ? merge_intersection(u_neighbors, entries, on_triangle)
                : intersection(u_neighbors, entries, on_triangle, conf);
      }
    };
    // one sender, the usual case, on its own: the loop runs per triangle
    if (senders.size() == 1) {
      graph::VertexId const v = senders.front();
      intersect([&](graph::VertexId w) {
        counters.triangles++;
        triangles.record(Triangle{v, u_global, w});
      });
    } else {
      std::int64_t matches = 0;
      intersect([&](graph::VertexId w) {
        ++matches;
        triangles.record_all(senders, u_global, w);
      });
      counters.triangles +=
          matches * static_cast<std::int64_t>(senders.size());
    }
    if (diagnostics != nullptr) {
      diagnostics->intersect_time += clock::now() - start;
      diagnostics->calls++;
      diagnostics->steps_local += steps.left;
      diagnostics->steps_received += steps.right;
      diagnostics->hits[G.to_local_index(u)]++;
      diagnostics->min_side += std::min(entries.size(), u_neighbors.size());
      if (max_key_appended) {
        auto const degrees = G.global_neighbor_degrees(u);
        for (std::size_t i = 0; i < u_neighbors.size(); ++i) {
          if (std::pair(static_cast<graph::VertexId>(degrees[i]),
                        u_neighbors[i]) > max_key) {
            diagnostics->above_max_key++;
          }
        }
      }
    }
  }
  if (hashed) {
    set.clear(entries);
  }
  if (diagnostics != nullptr) {
    (hashed ? diagnostics->hashed_messages : diagnostics->merged_messages)++;
  }
}

/// The message of `v`: its `senders` (begin_message()), then N+(v) in global
/// ids, ascending (with contraction only v's cut out-edges).
inline auto make_message(graph::Graph const& G,
                         graph::VertexHandle v,
                         std::span<graph::VertexId const> senders)
    -> std::vector<graph::VertexId> {
  auto const neighbors = G.global_neighbors(v);
  std::vector<graph::VertexId> message;
  message.reserve(1 + senders.size() + neighbors.size());
  begin_message(message, senders);
  message.insert(message.end(), neighbors.begin(), neighbors.end());
  return message;
}

/// Local vertices with exactly the same N+ (`--share-neighborhoods`), in groups
/// of at least two. Equal neighborhoods have equal destinations and equal
/// (trimmed) messages up to the sender.
class SharedNeighborhoods {
 public:
  /// Finds the groups among the vertices that send (with cut edges) and have
  /// at least `min_neighbors` out-neighbors. Needs the ascending global
  /// neighborhoods. Only lists that agree in length, first and last entry are
  /// hashed, and only lists with equal hashes compared (one that collides with
  /// a different list is sent alone). Region `share_neighborhoods`.
  SharedNeighborhoods(graph::Graph const& G, std::size_t min_neighbors)
      : role_(G.num_local_vertices(), alone) {
    CALI_CXX_MARK_SCOPE("share_neighborhoods");
    auto const mix = [](std::uint64_t hash, std::uint64_t value) {
      return (std::rotl(hash, 5) ^ value) * 0x9E3779B97F4A7C15U;
    };
    std::vector<std::pair<std::uint64_t, graph::VertexHandle>> candidates;
    for (graph::VertexHandle const v : G.local_vertices()) {
      auto const neighbors = G.global_neighbors(v);
      if (neighbors.size() < min_neighbors || !G.has_cut_edges(v)) {
        continue;
      }
      candidates.emplace_back(
          mix(mix(neighbors.size(), neighbors.front()), neighbors.back()), v);
    }
    // calls f(begin, end) for each run of at least two equal keys; within a
    // run, the vertices stay ascending
    auto const for_each_run = [&](auto begin, auto end, auto&& f) {
      std::sort(begin, end);
      while (begin != end) {
        auto const run_end = std::find_if(begin, end, [&](auto const& c) {
          return c.first != begin->first;
        });
        if (run_end - begin >= 2) {
          f(begin, run_end);
        }
        begin = run_end;
      }
    };
    for_each_run(candidates.begin(), candidates.end(), [&](auto begin,
                                                           auto end) {
      std::for_each(begin, end, [&](auto& candidate) {
        candidate.first = 0;
        for (graph::VertexId const u : G.global_neighbors(candidate.second)) {
          candidate.first = mix(candidate.first, u);
        }
      });
      for_each_run(begin, end, [&](auto same_begin, auto same_end) {
        add_group(G, same_begin, same_end);
      });
    });
  }

  /// Whether another vertex sends N+(v) for `v`.
  [[nodiscard]] auto sent_by_other(std::size_t local_index) const -> bool {
    return role_[local_index] == sent;
  }
  /// The global ids of the vertices `v` sends for (itself and the others of its
  /// group); empty if it has no group.
  [[nodiscard]] auto senders(std::size_t local_index) const
      -> std::span<graph::VertexId const> {
    if (role_[local_index] < first_group) {
      return {};
    }
    std::size_t const group = role_[local_index] - first_group;
    return std::span(members_).subspan(
        offsets_[group], offsets_[group + 1] - offsets_[group]);
  }
  [[nodiscard]] auto num_groups() const -> std::size_t {
    return offsets_.size() - 1;
  }
  [[nodiscard]] auto num_members() const -> std::size_t {
    return members_.size();
  }

 private:
  static constexpr std::size_t alone = 0;
  static constexpr std::size_t sent = 1;
  static constexpr std::size_t first_group = 2;

  template <typename Iterator>
  void add_group(graph::Graph const& G, Iterator begin, Iterator end) {
    auto const neighbors = G.global_neighbors(begin->second);
    for (auto it = begin; it != end; ++it) {
      if (std::ranges::equal(neighbors, G.global_neighbors(it->second))) {
        members_.push_back(G.global_id(it->second));
        role_[G.to_local_index(it->second)] = sent;
      }
    }
    std::size_t const first = G.to_local_index(begin->second);
    if (members_.size() - offsets_.back() < 2) {
      members_.pop_back();
      role_[first] = alone;
      return;
    }
    role_[first] = first_group + num_groups();
    offsets_.push_back(members_.size());
  }

  std::vector<std::size_t> role_;  // per local vertex
  std::vector<std::size_t> offsets_{0};
  std::vector<graph::VertexId> members_;  // global ids, group by group
};

/// The run of `v`'s heads on the destination owning `neighbors[run_begin]` (a
/// remote head): its end and the index of its first receiver in orientation
/// order (none if every head of the run is skipped).
template <typename SkipTarget>
auto trimmed_run(graph::Graph const& G,
                 graph::VertexHandle v,
                 std::size_t run_begin,
                 SkipTarget const& skip_target)
    -> std::pair<std::size_t, std::optional<std::size_t>> {
  auto const neighbors = G.global_neighbors(v);
  auto const degrees = G.global_neighbor_degrees(v);
  // the heads of one destination are consecutive (see global_phase)
  graph::VertexId const destination_end =
      G.range_of(G.owner_of_id(neighbors[run_begin])).second;
  std::optional<std::size_t> receiver;
  std::size_t run_end = run_begin;
  for (; run_end < neighbors.size() && neighbors[run_end] < destination_end;
       ++run_end) {
    if (!skip_target(neighbors[run_end]) &&
        (!receiver || std::pair(degrees[run_end], neighbors[run_end]) <
                          std::pair(degrees[*receiver], neighbors[*receiver]))) {
      receiver = run_end;
    }
  }
  return {run_end, receiver};
}

/// Builds and posts the trimmed message of `v` for the destination of the run
/// whose first receiver is `neighbors[receiver]` (see post_trimmed_messages).
template <typename Post>
void post_trimmed_message(graph::Graph const& G,
                          graph::VertexHandle v,
                          std::span<graph::VertexId const> senders,
                          std::size_t receiver,
                          Post&& post,
                          std::vector<graph::VertexId>& message,
                          std::size_t& trimmed_entries,
                          std::size_t& dropped_messages,
                          std::size_t& scanned_entries,
                          bool append_max_key) {
  auto const neighbors = G.global_neighbors(v);
  auto const degrees = G.global_neighbor_degrees(v);
  auto const key = [&](std::size_t i) {
    return std::pair(degrees[i], neighbors[i]);
  };
  int const destination = G.owner_of_id(neighbors[receiver]);
  {
    auto const first = key(receiver);
    begin_message(message, senders);
    std::size_t const header = message.size();
    scanned_entries += neighbors.size();
    for (std::size_t i = 0; i < neighbors.size(); ++i) {
      if (key(i) >= first) {
        message.push_back(neighbors[i]);
      }
    }
    // u_r itself is in the message; anything more comes after it
    if (message.size() > header + 1) {
      trimmed_entries += neighbors.size() + header - message.size();
      if (append_max_key) {
        // `--handle-diagnostics`: the largest key of the entries, (degree,
        // id), for the receiver's filter count (see process_message)
        auto last = first;
        for (std::size_t i = 0; i < neighbors.size(); ++i) {
          last = std::max(last, key(i));
        }
        message.push_back(static_cast<graph::VertexId>(last.first));
        message.push_back(last.second);
      }
      post(std::span<graph::VertexId const>(message), destination);
    } else {
      trimmed_entries += neighbors.size() + header;
      dropped_messages++;
    }
  }
}

/// Message trimming (`--message-trimming`): a triangle (v, u, w) found at rank
/// r has u on r and w after u in orientation order (w in N+(u)), so r needs
/// only the entries of N+(v) from its first receiver u_r (in orientation order,
/// key (undirected degree, global id)) on; with no entry after u_r, it needs no
/// message. Posts the message for each destination of `v` (built in `message`,
/// reused) with `post(message, destination)` and counts the entries (incl. the
/// senders) not sent against sending N+(v) whole, and the messages not sent
/// at all. `scanned_entries` counts the entries of N+(v) scanned to build the
/// messages (all of N+(v) once per destination). Targets for which
/// `skip_target(u)` holds (replicated hot targets, intersected here) do not
/// count as receivers; a destination with only such targets gets no message.
template <typename Post, typename SkipTarget>
void post_trimmed_messages(graph::Graph const& G,
                           graph::VertexHandle v,
                           std::span<graph::VertexId const> senders,
                           Post&& post,
                           SkipTarget const& skip_target,
                           std::vector<graph::VertexId>& message,
                           std::size_t& trimmed_entries,
                           std::size_t& dropped_messages,
                           std::size_t& scanned_entries,
                           bool append_max_key = false) {
  auto const neighbors = G.global_neighbors(v);
  std::size_t run_begin = 0;
  while (run_begin < neighbors.size()) {
    if (G.is_local_id(neighbors[run_begin])) {
      ++run_begin;
      continue;
    }
    auto const [run_end, receiver] = trimmed_run(G, v, run_begin, skip_target);
    if (receiver) {
      post_trimmed_message(G, v, senders, *receiver, post, message,
                           trimmed_entries,
                           dropped_messages, scanned_entries, append_max_key);
    }
    run_begin = run_end;
  }
}

/// BriefKAsten's configuration from `--buffer-size`, `--request-slots`,
/// `--flow-control`, `--credit-buffers`, `--credit-unit-*`. Everything else is
/// BriefKAsten's default (a capacity per destination buffer, no global
/// threshold, idle flush of every buffer on entering `terminate`).
inline auto briefkasten_config(Config const& conf) -> briefkasten::Config {
  briefkasten::Config config;
  config.local_threshold_bytes = conf.buffer_size;
  config.num_request_slots = conf.request_slots;
  // messages larger than a buffer occur (a vertex's out-neighborhood: RMAT ~25
  // KB at 768 cores); BriefKAsten makes them opt-in, since the large-message
  // receive costs every poll an extra probe
  config.allow_large_messages = true;
  config.num_credit_buffers = conf.flow_control ? conf.credit_buffers : 0;
  config.credit_unit = conf.credit_unit_buffers
                           ? briefkasten::CreditUnit::buffers
                           : briefkasten::CreditUnit::elements;
  return config;
}

/// A BriefKAsten queue of global ids with `Receiver`. A buffer holds records
/// [receiver, length, message...] (the receiver for the grid's proxies), and a
/// received message is a span into the buffer.
template <template <typename> typename Receiver>
auto make_briefkasten_queue(MPI_Comm comm, briefkasten::Config const& config) {
  return briefkasten::BufferedMessageQueueBuilder<graph::VertexId>(comm, config)
      .with_merger(briefkasten::aggregation::EnvelopeSerializationMerger{})
      .with_splitter(briefkasten::aggregation::EnvelopeSerializationSplitter<
                     graph::VertexId>{})
      .template with_receiver<Receiver>()
      .build();
}

/// Calls `f` with the global phase's BriefKAsten queue on `G`'s communicator:
/// `--receiver`, direct or through BriefKAsten's grid
/// (`--communication-policy`). Synchronous mode: handling a message creates no
/// new work (a proxy's forwarding is counted as pending by the queue), so an
/// arrival need not abort termination; `terminate` returns once all ranks are
/// done, draining every buffer (relays included) before each counting round.
template <typename F>
void with_briefkasten_queue(graph::Graph const& G, Config const& conf, F&& f) {
  MPI_Comm const comm = G.comm().mpi_handle();
  auto const config = briefkasten_config(conf);
  auto const with = [&](auto queue) -> void {
    if (conf.communication_policy == CommunicationPolicy::grid) {
      briefkasten::IndirectionAdapter grid_queue{
          std::move(queue), briefkasten::GridIndirectionScheme{comm}};
      grid_queue.synchronous_mode();
      f(grid_queue, std::as_const(grid_queue.queue()));
    } else {
      queue.synchronous_mode();
      f(queue, std::as_const(queue));
    }
  };
  switch (conf.receiver) {
    case Receiver::persistent:
      with(make_briefkasten_queue<briefkasten::PersistentReceiver>(comm,
                                                                   config));
      break;
    case Receiver::probe:
      with(make_briefkasten_queue<briefkasten::ProbeReceiver>(comm, config));
      break;
    case Receiver::posted:
      with(make_briefkasten_queue<briefkasten::PrepostingReceiver>(comm,
                                                                   config));
      break;
  }
}

/// Reports the counters of the BriefKAsten queue (the one under the grid
/// adapter) to the open Caliper region. Messages are buffers (each hop),
/// send volume the elements sent (each hop, with the 2-word header of every
/// message), receive volume the elements of the messages delivered here (with
/// their headers; what a proxy relays is not included).
template <typename Queue>
void report_briefkasten_counters(Queue const& queue,
                                 std::size_t receive_volume) {
  auto const counts = queue.message_counts();
  profiling::MessageStatistics{.sent_messages = counts.send,
                               .received_messages = counts.receive,
                               .send_volume = queue.num_elements_flushed(),
                               .receive_volume = receive_volume}
      .report();
  auto const add = [](char const* name, std::size_t value) {
    profiling::counter_add(name, static_cast<std::int64_t>(value));
  };
  add("overflows", queue.num_overflows());
  add("buffer_stalls", queue.num_buffer_stalls());
  add("send_capacity_waits", queue.num_send_capacity_waits());
  add("parked_for_credit", queue.num_parked_for_credit());
  add("parked_for_capacity", queue.num_parked_for_capacity());
  add("oversize_passes", queue.num_oversize_passes());
  add("large_messages", queue.num_large_messages());
  add("large_message_elements", queue.num_large_message_elements());
  add("forced_flushes", queue.num_forced_flushes());
  add("idle_flushes", queue.num_idle_flushes());
  add("idle_flush_elements", queue.num_idle_flush_elements());
  add("polls", queue.num_polls());
  add("unproductive_polls", queue.num_unproductive_polls());
  add("termination_rounds", queue.num_termination_rounds());
  // the most buffers waiting for a send slot at once (use the max over ranks)
  add("peak_send_backlog", queue.peak_send_backlog());
  // the proxy's reserve (buffers beyond the pool cap): most at once, the
  // overdraft it allocated, and own posts that waited for it to drain (use the
  // max over ranks)
  add("peak_reserve_buffers", queue.peak_reserve_buffers());
  add("redirect_overdraft", queue.redirect_overdraft());
  add("reserve_waits", queue.num_reserve_waits());
  // aggregation buffers allocated at the end (the pool never frees one): the
  // buffer memory, with the pool cap
  add("allocated_buffers", queue.num_allocated_buffers());
  add("max_aggregation_buffers", queue.max_num_aggregation_buffers());
  // the reserve bound of a proxy (with separate forwarding buffers, the
  // default, only forwarded payload enters the reserve), to compare
  // peak_reserve_buffers with
  add("redirect_pool_ceiling", queue.redirect_pool_ceiling());
  // forwarded buffers the termination drain left in place (no credit or slot)
  add("drain_forward_deferred", queue.num_drain_forward_deferred());
  // flow control at proxies: grants sent and withheld (retries included)
  add("grants_sent", queue.num_grants_sent());
  add("grants_received", queue.num_grants_received());
  // sends: posted at once / queued behind busy request slots; rejected for
  // want of a slot and backlog room; spins for a slot in the overflow path
  add("immediate_sends", queue.num_immediate_sends());
  add("backlogged_sends", queue.num_backlogged_sends());
  add("send_capacity_misses", queue.num_send_capacity_misses());
  add("overflow_capacity_waits", queue.num_overflow_capacity_waits());
  add("forced_flush_elements", queue.num_forced_flush_elements());
  // receiving: re-arms, probes from inside a handler, the deepest nesting, and
  // the probes that could not see (half-deaf / deaf) messages
  add("receive_arms", queue.num_receive_arms());
  add("nested_probes", queue.num_nested_probes());
  add("max_probe_depth", queue.max_probe_depth());
  add("half_deaf_probes", queue.num_half_deaf_probes());
  add("deaf_probes", queue.num_deaf_probes());
  add("terminate_calls", queue.num_terminate_calls());
  add("termination_drains", queue.num_termination_drains());
  add("grants_withheld", queue.num_grants_withheld());
  // peak resident set of the process so far (KiB on Linux), including what MPI
  // buffered for unexpected messages
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  add("peak_rss_kib", static_cast<std::size_t>(usage.ru_maxrss));
}

/// The global phase: sends the message of every local vertex v with cut edges
/// once to each rank holding the head of a cut out-edge of v, and handles the
/// received messages, through the legacy message queue (`threshold` is its
/// buffer size) or BriefKAsten (`--message-queue`). With
/// `--overlap-local-phase` the local phase runs between the send loop and the
/// termination, polling as it works (the graph keeps its handle
/// neighborhoods for it, see global_ids()).
///
/// A neighborhood is ascending and the vertex ranges are contiguous in rank
/// order, so the heads on one rank form a run: an entry beyond the current
/// owner's range starts the next run, whose owner is found by a binary search
/// over the partition table from the current owner on. Per neighborhood: a
/// comparison per entry and a search per destination.
inline void global_phase(graph::Graph const& G,
                         Config const& conf,
                         std::size_t threshold,
                         TriangleCounter& triangles,
                         HotTargets const& hot = {},
                         Replicas const& replicas = {}) {
  CALI_CXX_MARK_SCOPE("global_phase");
  GlobalPhaseCounters counters;
  // Time spent building and posting messages and handling received ones (the
  // intersections), accumulated per call because a Caliper region per message
  // would cost more than the work it measures. `send_time` is the loop outside
  // `poll` (building and posting, skipping vertices without cut edges; without
  // messages handled while posting, which BriefKAsten does when it waits for a
  // buffer or a send slot); `poll_time` is the time in `poll` outside the
  // handler (the queue's own work); one clock reading per boundary, two per
  // sender. `handle_time` includes messages handled during termination, which
  // is also counted separately, so the region `termination` minus that part is
  // the wait for the other ranks.
  using clock = std::chrono::steady_clock;
  clock::duration send_time{};
  clock::duration handle_time{};
  clock::duration poll_time{};
  clock::duration termination_handle_time{};
  clock::duration overlap_handle_time{};  // handled during the local phase
  // the part of `send_time` spent in the queue's post call (outside the
  // handler); the rest of `send_time` builds the messages
  clock::duration post_time{};
  clock::duration post_handle_time{};  // handled while a post waited
  std::optional<HandleDiagnostics> diagnostics;
  std::optional<KeptNeighborSets> kept_sets;
  if (conf.intersection_method == IntersectionMethod::min_side) {
    kept_sets.emplace(G.num_local_vertices());
  }
  if (conf.handle_diagnostics) {
    diagnostics.emplace();
    diagnostics->hits.assign(G.num_local_vertices(), 0);
  }
  // `--handle-twice`: the first and the second pass (both in `handle_time`)
  clock::duration first_handle_time{};
  clock::duration handle_again_time{};
  GlobalPhaseCounters uncounted;
  TriangleCounter uncounted_triangles;
  auto on_message = [&](std::span<graph::VertexId const> message) {
    auto const start = clock::now();
    process_message(G, conf, hot, message, counters, triangles,
                    diagnostics ? &*diagnostics : nullptr,
                    kept_sets ? &*kept_sets : nullptr);
    if (conf.handle_twice) {
      auto const again = clock::now();
      first_handle_time += again - start;
      process_message(G, conf, hot, message, uncounted, uncounted_triangles,
                      nullptr, kept_sets ? &*kept_sets : nullptr);
      handle_again_time += clock::now() - again;
    }
    handle_time += clock::now() - start;
  };
  // `--share-neighborhoods`
  std::optional<SharedNeighborhoods> shared;
  if (conf.share_neighborhoods) {
    if (conf.send_windows > 1) {
      throw std::invalid_argument(
          "--share-neighborhoods does not work with --send-windows");
    }
    shared.emplace(G, conf.share_min_neighbors);
  }
  // message trimming: the message being built, and what was not sent
  std::vector<graph::VertexId> trimmed_message;
  std::size_t trimmed_entries = 0;
  std::size_t dropped_messages = 0;
  std::size_t scanned_entries = 0;
  // `--replicate-hot-targets`: the intersections with replicated targets, run
  // in the send loop (time taken out of send_ns)
  clock::duration replica_time{};
  std::int64_t replica_wedge_checks = 0;
  std::vector<std::pair<graph::VertexId, std::span<graph::VertexId const>>>
      replica_targets;
  auto const is_replica = [&](graph::VertexId u) {
    return !replicas.empty() && replicas.contains(u);
  };
  // the intersections N+(v) ∩ N+(u) for v's replicated targets u (hashing
  // N+(v) once for several, as hash-multi does for a message)
  auto const intersect_replicas = [&](graph::VertexHandle v) {
    auto const start = clock::now();
    auto const neighbors = G.global_neighbors(v);
    replica_targets.clear();
    for (graph::VertexId const u : neighbors) {
      if (!G.is_local_id(u)) {
        if (auto const u_neighbors = replicas.find(u)) {
          replica_targets.emplace_back(u, *u_neighbors);
        }
      }
    }
    bool const hash =
        conf.intersection_method == IntersectionMethod::hash ||
        ((conf.intersection_method == IntersectionMethod::hash_multi ||
          conf.intersection_method == IntersectionMethod::min_side) &&
         replica_targets.size() >= 2);
    auto& set = thread_hash_set();
    if (hash) {
      set.fill(neighbors);
    }
    graph::VertexId const v_global = G.global_id(v);
    for (auto const& [u, u_neighbors] : replica_targets) {
      counters.wedge_checks += static_cast<std::int64_t>(u_neighbors.size());
      counters.intersection_size_global +=
          static_cast<std::int64_t>(neighbors.size() + u_neighbors.size());
      replica_wedge_checks += static_cast<std::int64_t>(u_neighbors.size());
      auto on_triangle = [&](graph::VertexId w) {
        counters.triangles++;
        triangles.record(Triangle{v_global, u, w});
      };
      if (hash) {
        set.probe(u_neighbors, on_triangle);
      } else {
        merge_intersection(u_neighbors, neighbors, on_triangle);
      }
    }
    if (hash) {
      set.clear(neighbors);
    }
    replica_time += clock::now() - start;
  };
  // The send loop and the termination, with `post(message, destination)`,
  // `poll()` and `terminate()` (returns once all ranks are done) of the queue.
  auto const exchange = [&](auto&& queue_post, auto&& poll, auto&& terminate) {
    auto const post = [&](std::span<graph::VertexId const> message,
                          int destination) {
      auto const start = clock::now();
      auto const handle_before = handle_time;
      queue_post(message, destination);
      post_time += (clock::now() - start) - (handle_time - handle_before);
      post_handle_time += handle_time - handle_before;
    };
    auto send_start = clock::now();
    auto handle_before_send = handle_time;
    // between two senders: poll, and account the time
    auto const poll_between = [&] {
      auto const poll_start = clock::now();
      auto const handle_before = handle_time;
      send_time +=
          (poll_start - send_start) - (handle_time - handle_before_send);
      poll();
      send_start = clock::now();
      handle_before_send = handle_time;
      poll_time += (send_start - poll_start) - (handle_time - handle_before);
    };
    // `--send-windows` K > 1: the (v, run of v's heads on a destination) of
    // each message, bucketed by the slice of the destination's range its first
    // receiver lies in, posted after the loop below, slice by slice
    std::size_t const windows = conf.send_windows;
    struct WindowedMessage {
      graph::VertexHandle v;
      std::uint32_t receiver;  // index in N+(v)
    };
    std::vector<std::vector<WindowedMessage>> windowed(windows > 1 ? windows
                                                                   : 0);
    auto const collect_windowed = [&](graph::VertexHandle v) {
      auto const neighbors = G.global_neighbors(v);
      std::size_t run_begin = 0;
      while (run_begin < neighbors.size()) {
        if (G.is_local_id(neighbors[run_begin])) {
          ++run_begin;
          continue;
        }
        auto const [run_end, receiver] =
            trimmed_run(G, v, run_begin, is_replica);
        if (receiver) {
          graph::VertexId const u = neighbors[*receiver];
          auto const [begin, end] = G.range_of(G.owner_of_id(u));
          std::size_t const window =
              static_cast<std::size_t>((u - begin) * windows / (end - begin));
          windowed[window].push_back(
              {v, static_cast<std::uint32_t>(*receiver)});
        }
        run_begin = run_end;
      }
    };
    // N+(v) to each rank owning a head, for `senders`
    auto const post_messages = [&](graph::VertexHandle v,
                                   std::span<graph::VertexId const> senders) {
      if (conf.message_trimming) {
        post_trimmed_messages(G, v, senders, post, is_replica, trimmed_message,
                              trimmed_entries, dropped_messages,
                              scanned_entries, conf.handle_diagnostics);
        return;
      }
      auto const message = make_message(G, v, senders);
      // Once to each rank owning a head. The heads are ascending and the
      // ranks' ranges contiguous, so the heads of one rank are consecutive:
      // a head before the end of the last destination's range belongs to it
      // (legacy's last_proc, without looking up every head's owner).
      graph::VertexId destination_end = 0;
      for (graph::VertexId const w : G.global_neighbors(v)) {
        if (G.is_local_id(w) || w < destination_end || is_replica(w)) {
          continue;
        }
        int const destination = G.owner_of_id(w);
        destination_end = G.range_of(destination).second;
        post(std::span<graph::VertexId const>(message), destination);
      }
    };
    for (graph::VertexHandle const v : G.local_vertices()) {
      if (!G.has_cut_edges(v)) {
        continue;
      }
      counters.interface_nodes++;
      auto const neighbors = G.global_neighbors(v);
      if (conf.pseudo2core && neighbors.size() < 2) {
        counters.skipped_nodes++;
      } else if (windows > 1) {
        collect_windowed(v);
      } else if (!shared || !shared->sent_by_other(G.to_local_index(v))) {
        graph::VertexId const v_global = G.global_id(v);
        std::span<graph::VertexId const> senders =
            shared ? shared->senders(G.to_local_index(v))
                   : std::span<graph::VertexId const>{};
        if (senders.empty()) {
          senders = std::span(&v_global, 1);
        }
        // at most as many senders as entries or fit a buffer per message, so
        // that sharing does not make messages longer than twice that
        std::size_t const max_senders = std::max(
            neighbors.size(), conf.buffer_size / sizeof(graph::VertexId));
        while (!senders.empty()) {
          post_messages(v, senders.first(std::min(max_senders, senders.size())));
          senders = senders.subspan(std::min(max_senders, senders.size()));
        }
      }
      if (!replicas.empty()) {
        intersect_replicas(v);
      }
      poll_between();
    }
    for (auto const& window : windowed) {
      for (auto const& [v, receiver] : window) {
        graph::VertexId const v_global = G.global_id(v);
        post_trimmed_message(G, v, std::span(&v_global, 1), receiver, post,
                             trimmed_message,
                             trimmed_entries, dropped_messages,
                             scanned_entries, conf.handle_diagnostics);
        poll_between();
      }
    }
    send_time +=
        (clock::now() - send_start) - (handle_time - handle_before_send);
    if (conf.overlap_local_phase) {
      auto const handle_before_local = handle_time;
      local_phase(G, conf, triangles, poll, conf.overlap_poll_work);
      overlap_handle_time = handle_time - handle_before_local;
    }
    CALI_CXX_MARK_SCOPE("termination");
    auto const handle_before = handle_time;
    terminate();
    termination_handle_time = handle_time - handle_before;
  };
  if (conf.count_messages_only) {
    // volumes as BriefKAsten counts them when sending directly: with the
    // envelope's two words
    std::size_t messages = 0;
    std::size_t large_messages = 0;
    std::size_t volume = 0;
    std::vector<std::uint64_t> volume_to(G.comm().size(), 0);
    exchange(
        [&](std::span<graph::VertexId const> message, int destination) {
          std::size_t const size = message.size() + 2;
          ++messages;
          large_messages +=
              size * sizeof(graph::VertexId) > conf.buffer_size ? 1 : 0;
          volume += size;
          volume_to[static_cast<std::size_t>(destination)] += size;
        },
        [] {}, [] {});
    std::uint64_t receive_volume = 0;
    MPI_Reduce_scatter_block(volume_to.data(), &receive_volume, 1, MPI_UINT64_T,
                             MPI_SUM, G.comm().mpi_handle());
    profiling::counter_add("counted_messages",
                           static_cast<std::int64_t>(messages));
    profiling::counter_add("counted_large_messages",
                           static_cast<std::int64_t>(large_messages));
    profiling::counter_add("counted_peers",
                           std::ranges::count_if(volume_to, [](auto x) -> bool {
                             return x > 0;
                           }));
    profiling::counter_add("send_volume", static_cast<std::int64_t>(volume));
    profiling::counter_add("receive_volume",
                           static_cast<std::int64_t>(receive_volume));
  } else if (conf.message_queue == MessageQueue::legacy) {
    // the legacy message queue communicates on MPI_COMM_WORLD, whatever the
    // graph's communicator is
    int comparison = MPI_UNEQUAL;
    MPI_Comm_compare(G.comm().mpi_handle(), MPI_COMM_WORLD, &comparison);
    if (comparison != MPI_IDENT && comparison != MPI_CONGRUENT) {
      throw std::invalid_argument(
          "the legacy message queue needs MPI_COMM_WORLD");
    }
    auto base_queue = message_queue::make_buffered_queue<graph::VertexId>(
        Merger{}, Splitter{});
    auto const on_legacy_message = [&](std::span<graph::VertexId const> message,
                                       int /*sender*/) { on_message(message); };
    // `--communication-policy`: direct or through katric's 2D grid adaptor
    auto const run = [&](auto& queue) -> void {
      queue.set_threshold(threshold);
      exchange(
          [&](std::span<graph::VertexId const> message, int destination) {
            queue.post_message(message, destination);
          },
          [&] { queue.poll(on_legacy_message); },
          [&] { queue.terminate(on_legacy_message); });
      auto const& stats = queue.stats();
      profiling::MessageStatistics{.sent_messages = stats.sent_messages,
                                   .received_messages = stats.received_messages,
                                   .send_volume = stats.send_volume,
                                   .receive_volume = stats.receive_volume}
          .report();
    };
    if (conf.communication_policy == CommunicationPolicy::grid) {
      IndirectMessageQueueAdaptor queue(base_queue);
      run(queue);
    } else {
      run(base_queue);
    }
  } else {
    std::size_t receive_volume = 0;
    auto const on_briefkasten_message = [&](auto envelope) {
      receive_volume += envelope.message.size() + 2;
      on_message(envelope.message);
    };
    with_briefkasten_queue(G, conf, [&](auto& queue, auto const& base_queue) {
      exchange(
          [&](std::span<graph::VertexId const> message, int destination) {
            // a message is taken as an rvalue range (a copy of the span)
            queue.post_message_blocking(
                std::span<graph::VertexId const>(message), destination,
                on_briefkasten_message);
          },
          // `--poll-skip`: polls on every n-th call (every call for 1)
          [&] { queue.poll_throttled(on_briefkasten_message, conf.poll_skip); },
          [&] {
            // synchronous mode: never aborted by an arrival
            [[maybe_unused]] bool const terminated =
                queue.terminate(on_briefkasten_message);
            KASSERT(terminated);
          });
      report_briefkasten_counters(base_queue, receive_volume);
    });
  }
  counters.report();
  if (shared) {
    profiling::counter_add("shared_neighborhoods",
                           static_cast<std::int64_t>(shared->num_groups()));
    profiling::counter_add("sharing_vertices",
                           static_cast<std::int64_t>(shared->num_members()));
  }
  if (conf.message_trimming) {
    profiling::counter_add("trimmed_entries",
                           static_cast<std::int64_t>(trimmed_entries));
    profiling::counter_add("dropped_messages",
                           static_cast<std::int64_t>(dropped_messages));
    profiling::counter_add("trim_scanned_entries",
                           static_cast<std::int64_t>(scanned_entries));
  }
  auto const ns = [](clock::duration d) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
  };
  if (conf.handle_twice) {
    profiling::counter_add("handle_first_ns", ns(first_handle_time));
    profiling::counter_add("handle_again_ns", ns(handle_again_time));
  }
  if (replicates_hot_targets(conf)) {
    send_time -= replica_time;
    profiling::counter_add("replica_ns", ns(replica_time));
    profiling::counter_add("replica_wedge_checks", replica_wedge_checks);
  }
  profiling::counter_add("send_ns", ns(send_time));
  // the posting part of send_ns; building the messages = send_ns - post_ns
  profiling::counter_add("post_ns", ns(post_time));
  profiling::counter_add("post_handle_ns", ns(post_handle_time));
  if (diagnostics) {
    diagnostics->report(G);
  }
  if (kept_sets) {
    profiling::counter_add("kept_sets",
                           static_cast<std::int64_t>(kept_sets->num_sets()));
    profiling::counter_add("kept_set_bytes",
                           static_cast<std::int64_t>(kept_sets->pool_bytes()));
  }
  profiling::counter_add("handle_ns", ns(handle_time));
  profiling::counter_add("poll_ns", ns(poll_time));
  profiling::counter_add("termination_handle_ns", ns(termination_handle_time));
  if (conf.overlap_local_phase) {
    profiling::counter_add("overlap_handle_ns", ns(overlap_handle_time));
  }
  // counted per intersection: with `--overlap-local-phase` the local phase
  // records its triangles here too
  profiling::counter_add("type3_triangles", counters.triangles);
}

/// After the local phase (with `--overlap-local-phase` before it, keeping the
/// handle neighborhoods): the neighborhoods as global ids for the global phase
/// (region `global_ids`); with contraction only the cut edges (region
/// `contraction`, counters: the vertices with cut edges (compact_nodes) and
/// their cut out-edges (compact_edges)).
inline void global_ids(graph::Graph& G, Config const& conf) {
  if (!conf.contraction) {
    CALI_CXX_MARK_SCOPE("global_ids");
    G.to_global_ids(false, conf.message_trimming, conf.overlap_local_phase);
    return;
  }
  CALI_CXX_MARK_SCOPE("contraction");
  G.to_global_ids(true, conf.message_trimming, conf.overlap_local_phase);
  profiling::counter_add(
      "compact_nodes",
      static_cast<std::int64_t>(std::ranges::count_if(
          G.local_vertices(),
          [&](graph::VertexHandle v) -> bool { return G.has_cut_edges(v); })));
  profiling::counter_add("compact_edges",
                         static_cast<std::int64_t>(G.num_global_neighbors()));
}

}  // namespace katric
