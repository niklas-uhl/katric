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

// The run configuration, filled from the command line (apps/parse_config.cpp).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <magic_enum/magic_enum.hpp>

namespace katric {

// Enum values are named after their command line spelling: `_` is written as
// `-` (both are accepted).
enum class Threshold { local_nodes, local_edges, none };
/// `--intersection-method`. merge-branchless: the merge advancing by comparison
/// results instead of branches. hash: the global phase hashes each received
/// message once and probes every target's N+(u) against it (as Tom2D hashes
/// one list and streams its neighbors' lists); the local phase merges.
/// hash-multi: hash a message only if it has at least two local targets with
/// out-neighbors (the hash's fill and clear amortized), merge otherwise.
/// min-side: per message and target u, scan the shorter of the message and
/// N+(u); the message side probes a hash set of N+(u) kept for the rest of
/// the global phase (built at u's second such use, merged at the first).
enum class IntersectionMethod {
  merge,
  binary_search,
  binary,
  hybrid,
  merge_branchless,
  hash,
  hash_multi,
  min_side
};
enum class TaskPoolType { std_thread, task_group };
/// The cost of a vertex for the primary load balancing,
/// `--primary-cost-function` (PATRIC's cost functions N, DPD and IDPD; IOD =
/// in-degree x out-degree; `none` turns the load balancing off). See
/// vertex_costs() (katric/phases/load_balancing.h).
enum class CostFunction { none, N, DPD, IDPD, IOD };
/// Which targets' out-neighborhoods are replicated, `--hot-target-selection`
/// (katric/phases/hot_targets.h). load: pairs (target, sender rank) offered by
/// ranks above `--replicate-hot-targets` x the average load. hubs: the
/// vertices of highest in-degree, on every rank.
enum class HotTargetSelection { load, hubs };
/// What the primary load balancing checks before computing the cost,
/// `--rebalance-precheck`. See primary_load_balancing().
enum class RebalancePrecheck {
  degree_bound,  ///< first the cost with each ghost's out-degree bounded by its
                 ///< degree (IDD for IDPD), which needs only the degree
                 ///< exchange; keep the graph if its max/avg does not exceed
                 ///< `--rebalance-threshold`
  none,          ///< compute the cost (with the ghosts' out-degrees) always
};
/// How push_to_ghosts() (katric/ghost_exchange.h) moves its messages,
/// `--degree-exchange`.
enum class GhostExchangeMode {
  sparse,  ///< dSTL's sparse all-to-all (NBX): point-to-point messages to the
           ///< ranks with data only
  dense,   ///< one MPI_Alltoallv (after an MPI_Alltoall of the counts)
  grid,    ///< dSTL's two-dimensional grid all-to-all: O(sqrt p) messages per
           ///< rank instead of O(p)
};

/// How the global phase sends its messages, `--communication-policy` (`new` is
/// accepted for `direct`, the spelling before 2026-11-20).
enum class CommunicationPolicy {
  direct,  ///< through the buffered message queue to the receiver
  grid,    ///< through a 2D grid of indirections (one proxy per message)
};

/// The message queue of the global phase, `--message-queue`
/// (notes/briefkasten-migration.md).
enum class MessageQueue {
  legacy,  ///< the old message-queue: one global threshold (`--threshold`),
           ///< flushes every buffer on overflow; grid through katric's
           ///< own adaptor. Kept for reproducing earlier results.
  briefkasten,  ///< BriefKAsten: a capacity per destination buffer
                ///< (`--buffer-size`), bounded outstanding sends, credit-based
                ///< flow control, its own grid indirection
};
/// BriefKAsten's receive strategy, `--receiver`.
enum class Receiver {
  persistent,  ///< persistent receive requests (BriefKAsten's default)
  probe,       ///< MPI_Improbe, then a receive of the probed size
  posted,      ///< preposted receives
};

/// What runs, `--algorithm`: KaTric, or a competitor behind the same
/// interface (apps/competitors/, each only with its CMake option
/// KATRIC_COMPETITOR_<NAME>, notes/competitors.md).
enum class Algorithm {
  katric,
  tric,
  havoqgt,
  xxtric,
  lcc,
  tripoll,
  tom2d,
  grape
};
/// TriC's counting variant, `--tric-variant`: the classes from TriC's main.cpp
/// (plain is its default build, buffered is `-DAGGR_BUFR`, hash2 is
/// `-DAGGR_HASH2`, inrecv is `-DAGGR_BUFR_INRECV`).
enum class TricVariant {
  plain,     ///< TriangulateAggrFatCompressed (cfastric.hpp)
  buffered,  ///< TriangulateAggrBuffered (bufastric.hpp)
  hash2,     ///< TriangulateAggrBufferedHash2 (hashfastric2.hpp)
  inrecv,    ///< TriangulateAggrBufferedInrecv (inbufastric.hpp): counts
             ///< each triangle once (precedence by vertex id), the variant
             ///< TriC's README recommends
};

/// TriPoll's counting algorithm, `--tripoll-variant` (its tc_push_only and
/// tc_push_pull).
enum class TripollVariant {
  push_only,  ///< every wedge's truncated adjacency list is pushed to q
  push_pull,  ///< hubs' adjacency lists are pulled once per rank instead
};
/// YGM's message routing, `--tripoll-routing` (its YGM_COMM_ROUTING).
enum class TripollRouting {
  none,  ///< direct to the destination rank (YGM's default)
  nr,    ///< node-remote: through one rank of the destination node
  nlnr,  ///< node-local, then node-remote
};

struct Config {
  Algorithm algorithm = Algorithm::katric;
  std::string kagen_option_string;
  std::size_t iterations = 1;
  /// End the run with exit code 3 as soon as an iteration has run longer than
  /// this (seconds; checked while it runs, apps/iteration_watchdog.h): the run
  /// counts as a timeout. The same per-iteration limit for every algorithm;
  /// 0 = no limit
  double max_iteration_time = 0.0;
  bool verify = false;
  CostFunction primary_cost_function = CostFunction::IDPD;
  /// The primary load balancing redistributes only if the cost's max over the
  /// ranks exceeds this times the achievable, max(avg, the largest vertex cost)
  /// (`--rebalance-threshold`; 1 = whenever it can be improved at all)
  double rebalance_threshold = 1.5;
  /// The primary load balancing splits by (1 - β) c(v)/C + β deg(v)/M instead
  /// of the cost c(v) alone (C, M: the global sums of the cost and of the
  /// degrees), `--primary-edge-weight`: each rank then gets at most about
  /// avg / β edges and avg / (1 - β) cost. 0 = the cost alone. Default 0.25
  /// since 2026-12-09 (0 before): twitter / uk-2007-05 at 576 cores -47 % /
  /// -19 %; R-MAT and RHG do not rebalance at 576 or 3072, so no change there
  /// (edge-weight-check)
  double primary_edge_weight = 0.25;
  /// IDPD and IOD only: adds w d+(v) dest(v) to each vertex's cost, the
  /// elements v sends in the global phase (N+(v) to each of the dest(v) ranks
  /// holding a cut out-neighbor, under the input's distribution; without
  /// trimming), with w the cost of a sent element in intersected elements
  /// (`--primary-send-weight`; uk-2007-05 at 576: ~15 ns vs ~2.5-3.5 ns, so
  /// ~5). 0 = the cost alone
  double primary_send_weight = 0.0;
  /// With `--primary-send-weight`: count dest(v) under the split that the cost
  /// alone would give (`--tentative-send-split`), not under the input's
  /// distribution, where a vertex's out-neighbors often sit on few ranks
  bool tentative_send_split = false;
  /// Log the peak RSS (max, avg, rank of the max) after each phase
  /// (`--log-memory`, katric/memory_log.h)
  bool log_memory = false;
  RebalancePrecheck rebalance_precheck = RebalancePrecheck::degree_bound;
  /// CETRIC instead of DiTriC: the ghosts' out-edges in the local phase, only
  /// the cut edges in the global phase
  bool contraction = false;
  Threshold threshold = Threshold::local_nodes;
  double threshold_scale = 1.0;
  CommunicationPolicy communication_policy = CommunicationPolicy::direct;
  /// BriefKAsten since 2026-11-25 (notes/briefkasten-migration.md, step 7)
  MessageQueue message_queue = MessageQueue::briefkasten;
  /// BriefKAsten: capacity of a destination's buffer in bytes (local
  /// threshold); a message larger than it is sent on its own
  std::size_t buffer_size = 4096;
  /// BriefKAsten: sends in flight at once (BriefKAsten's default since #48:
  /// 16; v0.5.0 and katric until 2026-12-09: 8)
  std::size_t request_slots = 16;
  /// BriefKAsten: credit-based flow control (window per peer)
  bool flow_control = true;
  /// BriefKAsten: the credit window per peer, in buffers (BriefKAsten's
  /// default since #48: 16; v0.5.0 and katric until 2026-12-09: 8). With the
  /// grid it also sets the proxy's reserve: a proxy holds up to a window from
  /// every peer.
  std::size_t credit_buffers = 16;
  /// BriefKAsten: what one credit is (`--credit-unit`): a buffer (BriefKAsten's
  /// default since #48; bounds the unexpected messages per peer by the window)
  /// or an element (v0.5.0: bounds only their payload)
  bool credit_unit_buffers = true;
  Receiver receiver = Receiver::persistent;
  /// BriefKAsten: poll only on every n-th sender vertex (1: on every one, as
  /// the legacy queue); BriefKAsten polls on every call anyway while buffers
  /// wait. 100 since 2026-11-25 (`briefkasten-tuning`)
  std::size_t poll_skip = 100;
  bool local_parallel = false;
  bool global_parallel = false;
  bool parallel_compact = false;
  TaskPoolType task_pool_type = TaskPoolType::std_thread;
  bool task_priorities = false;
  bool edge_partitioning = false;
  std::size_t local_degree_of_parallelism = 1;
  std::size_t global_degree_of_parallelism = 1;
  IntersectionMethod intersection_method = IntersectionMethod::merge;
  std::size_t binary_intersection_cutoff = 1000;
  double hybrid_cutoff_scale = 1.0;

  /// grid: equal to dense up to 1536 cores and ahead on GNM at 3072; sparse
  /// (NBX) lost from 1536 cores without locality (GNM at 3072: 1.58 vs 0.51 s
  /// dense)
  GhostExchangeMode degree_exchange = GhostExchangeMode::grid;

  // Competitors (only used with their --algorithm)
  TricVariant tric_variant = TricVariant::plain;
  /// Per-rank buffer size of the buffered TriC variants (TriC's `-s`; its
  /// DEFAULT_BUF_SIZE is 8000)
  std::size_t tric_buffer_size = 8000;
  /// Buffered variants: the neighbour id ranges only of the local vertices and
  /// ghosts, fetched from their owners, instead of TriC's global array of all
  /// 2 n ranges on every rank (katric fork, vertex_ranges.hpp). Same pruning.
  bool tric_sparse_ranges = false;
  /// HavoqGT: vertices with more edges are delegates (split over all ranks);
  /// the default of the fork's old driver
  std::uint64_t havoqgt_delegate_threshold = 1048576;
  /// HavoqGT: edge partitioning passes within a node (capped at ranks/node)
  std::uint64_t havoqgt_partition_passes = 1;
  /// HavoqGT: edges per chunk during graph construction
  std::uint64_t havoqgt_chunk_size = 8192;
  /// HavoqGT: compute and print its diagnostics (allreduces, degree
  /// histograms) between orientation and count, as its own driver does
  bool havoqgt_stats = false;
  /// xxtric's per-rank buffer size (its `-s`); -1, its default, means twice
  /// the number of ghost entries, i.e. no cap
  std::int64_t xxtric_buffer_size = -1;
  /// xxtric: the neighbour id ranges of the ghosts from their owners instead
  /// of the allreduce of all 2n ranges onto every rank (as
  /// --tric-sparse-ranges)
  bool xxtric_sparse_ranges = false;
  /// LCC: bytes per rank for CLaMPI's RMA caches (LCC hard-coded 8 GiB). No
  /// effect, as published (CLaMPI read its sizes before LCC sets them),
  /// unless lcc_apply_cache_size
  std::uint64_t lcc_cache_size = 8589934592ULL;
  /// LCC's -H 1: remove degree-1 vertices first (off by default, as in LCC)
  bool lcc_degree_reduction = false;
  /// katric switch (off: as published): leave out LCC's unread O(N) arrays,
  /// receive buffers sized to the maximum degree instead of N
  bool lcc_trim_memory = false;
  /// katric switch (off: as published, no effect): LCC's cache sizes from
  /// lcc_cache_size take effect
  bool lcc_apply_cache_size = false;
  /// katric switch (off: as published): CLaMPI hashes its cache keys with a
  /// mixing function instead of its linear hash, whose tables grow without
  /// bound when a rank's remote vertices sit on few ranks
  bool lcc_mixed_hash = false;
  /// TriPoll: push-pull (the paper's algorithm, all its results) or push-only
  TripollVariant tripoll_variant = TripollVariant::push_pull;
  /// TriPoll: YGM's routing scheme
  TripollRouting tripoll_routing = TripollRouting::none;
  /// GRAPE: threads per rank (its ParallelEngineSpec); 0 = its default, the
  /// node's hardware threads divided by the ranks on the node
  int grape_threads = 0;
  /// GRAPE: only the global count (katric fork switch), not LCC's per-vertex
  /// counts and their sync superstep
  bool grape_global_count = false;
  /// GRAPE: its local loader (O(local) vertex index, vertices hashed to ranks)
  /// instead of the global vertex map + map partitioner of its published runs
  bool grape_local_vertex_map = false;
  /// GRAPE (katric fork switch, off: as published): the message pool starts
  /// empty instead of preallocated and zeroed (>= 16 MiB * (p + 1) * threads,
  /// capped at 60 % of the node's available memory)
  bool grape_lazy_pool = false;

  bool pseudo2core = false;
  /// Global phase: each rank gets only the part of N+(v) from its first
  /// receiver on (in orientation order), and no message if nothing follows it.
  /// (`--message-trimming`, the default; `--no-message-trimming` turns it off)
  bool message_trimming = true;
  /// The local phase runs inside the global phase, after the send loop and
  /// polling as it works, so that ranks with little local work handle
  /// the arriving messages meanwhile (`--overlap-local-phase`; region
  /// `global_phase/local_phase`). Keeps the handle neighborhoods next to the
  /// global ids until the global phase ends (+8 B per out-edge).
  bool overlap_local_phase = false;
  /// With `--overlap-local-phase`: poll after this many intersected elements
  /// of the local phase (`--overlap-poll-work`; ~2.5 ns each on SuperMUC; 4
  /// local ranks: every 1024 or 16384 elements let the senders stall, 64-256
  /// not)
  std::int64_t overlap_poll_work = 256;
  /// Global phase, with message trimming: send in this many rounds, a
  /// message in round k if its first receiver lies in the k-th of K equal
  /// slices of the destination's vertex range, so that a rank handles mostly
  /// one slice's N+(u) at a time (`--send-windows`; 1 = in vertex order).
  /// The rounds are not synchronized across ranks.
  std::size_t send_windows = 1;
  /// Global phase: local vertices with the same N+ send it once to each rank,
  /// with the ids of all of them (`--share-neighborhoods`); the receiver
  /// intersects it once and records the triangles of every sender. Web crawls
  /// have thousands of such vertices next to each other.
  bool share_neighborhoods = false;
  /// `--share-neighborhoods`: only those with at least this many out-neighbors
  /// (`--share-min-neighbors`; one closes no triangle). Short lists save little
  /// and are most of the search.
  std::size_t share_min_neighbors = 2;
  /// Local phase: per tail v with at least two heads, mark N+(v) once in a
  /// flag array over the local vertices and ghosts and probe each head's
  /// N+(u) (`--local-flags`; work d+(v) + Σ d+(u) instead of the merges'
  /// Σ (d+(v) + d+(u))). Otherwise every edge is merged.
  bool local_flags = false;
  /// Primary load balancing: when the vertices move, move only their out-edges,
  /// with the heads' degrees (`--move-out-edges`), so that preprocessing needs
  /// neither a degree exchange nor an orientation. With CETRIC, the in-neighbors
  /// move as well (without degrees), for the ghosts' out-edges. Not with the
  /// options that need the undirected graph afterwards (see
  /// moves_out_edges(), katric/phases/load_balancing.h).
  bool move_out_edges = false;
  /// Global phase: time the intersections, count the elements they touch and
  /// how often each local vertex is a target (`--handle-diagnostics`;
  /// counters in `global_phase`, see global.h).
  bool handle_diagnostics = false;
  /// Global phase: handle every received message a second time right away,
  /// without counting (`--handle-twice`; counter `handle_again_ns`): the same
  /// intersections with the lists in the cache, i.e. the most that a better
  /// order of the messages could gain. Distorts the total time.
  bool handle_twice = false;
  /// A second redistribution after the primary load balancing, by a cost of
  /// the push as it runs on the moved graph (`--model-rebalance`, see
  /// model_load_balancing()); `--model-send-weight` scales its send terms.
  bool model_rebalance = false;
  double model_send_weight = 1.0;
  /// Hot-target replication (`--replicate-hot-targets F`, 0 = off; DiTriC
  /// without contraction, see katric/phases/hot_targets.h): a rank above F x
  /// the average load offers pairs (target u, sender rank A) with at least
  /// `--hot-target-min-in` in-neighbors of u on A; A accepts up to the average
  /// and intersects for them with a replica of N+(u).
  double hot_target_factor = 0.0;
  std::size_t hot_target_min_in = 4;
  /// `--hot-target-selection hubs` (DiTriC and CETRIC) replicates the
  /// vertices of highest in-degree on every rank, whatever the factor above is,
  /// while their out-neighborhoods fit `--hub-budget` x the average number of
  /// out-edges per rank.
  HotTargetSelection hot_target_selection = HotTargetSelection::load;
  double hub_budget = 0.1;
  /// `--hub-budget-words` W > 0: the budget is W words, whatever the number of
  /// ranks (a budget relative to the out-edges per rank halves the hubs when
  /// the ranks double, while the targets that need them stay the same)
  std::uint64_t hub_budget_words = 0;
  /// Per-rank counters of the handling work replication could move
  /// (`--hot-target-diagnostics`, see hot_target_diagnostics()).
  bool hot_target_diagnostics = false;
  /// Stop after the local phase (`--diagnostics-only`): for the counters of
  /// the preprocessing and the local phase at many ranks; the triangle count
  /// is incomplete.
  bool diagnostics_only = false;
  /// Global phase: build every message, but count it instead of sending it
  /// (`--count-messages-only`): the traffic per rank at many (oversubscribed)
  /// ranks; the triangle count is incomplete.
  bool count_messages_only = false;
  /// What-if counters for the global phase's send imbalance on the final graph
  /// (`--send-diagnostics`, region `send_diagnostics`, DiTriC only; see
  /// katric/phases/send_diagnostics.h). Takes the degree exchange out of
  /// preprocessing.
  bool send_diagnostics = false;

  // Caliper ConfigManager configuration (e.g. "spot"); empty disables Caliper.
  // Output file via caliper_output.
  std::string caliper_config = "";
  std::string caliper_output = "";
  std::size_t num_threads = 1;

  std::string git_commit;

  // name and parsed value of every command line option, recorded as run
  // metadata
  std::vector<std::pair<std::string, std::string>> options;
};

/// Command line spelling of an enum value: its name with `_` written as `-`.
template <typename Enum>
  requires std::is_enum_v<Enum>
std::string cli_name(Enum value) {
  std::string name(magic_enum::enum_name(value));
  std::replace(name.begin(), name.end(), '_', '-');
  return name;
}

}  // namespace katric
