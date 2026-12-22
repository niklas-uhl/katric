// Copyright (c) 2020-2023 Tim Niklas Uhl
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "./parse_config.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <mpi.h>
#include <CLI/CLI.hpp>
#include <CLI/Error.hpp>
#include <CLI/Validators.hpp>
#include <kamping/v2/comm.hpp>
#include <span>

#include "./algorithm.h"
#include "./parse_parameters.h"
#include "git_hash.h"
#include "katric/config.h"

auto parse_config(std::span<char*> argv, kamping::v2::comm_view comm)
    -> katric::Config {
  CLI::App app("Parallel Triangle Counter");
  app.option_defaults()->always_capture_default();
  app.set_config("--config")->expected(0, 3);
  // unknown keys in a --config file are errors instead of being ignored (e.g.
  // options that were removed)
  app.allow_config_extras(CLI::config_extras_mode::error);

  katric::Config conf;
  conf.git_commit = katric::git_hash;

  app.add_option("--kagen_option_string", conf.kagen_option_string,
                 "KaGen generator or file input, e.g. "
                 "\"rgg2d;n=16384;m=131072;seed=7\" or "
                 "\"file;filename=graph.metis;input_format=metis;distribution="
                 "balance-edges\"")
      ->required();

  app.add_option("--iterations", conf.iterations);
  app.add_option("--max-iteration-time", conf.max_iteration_time,
                 "End the run with exit code 3 (a timeout) as soon as an "
                 "iteration has run this many seconds; 0 = no limit")
      ->check(CLI::NonNegativeNumber)
      ->capture_default_str();
  app.add_flag("--verify", conf.verify,
               "Check the triangle count of every iteration against a "
               "sequential count on the graph gathered to rank 0 "
               "(small inputs only); exit with 1 on a mismatch");

  add_enum_option(app, "--primary-cost-function", conf.primary_cost_function);
  app.add_option("--rebalance-threshold", conf.rebalance_threshold,
                 "Redistribute in the primary load balancing only if the "
                 "cost's max over the ranks exceeds this times the "
                 "achievable, max(avg, the largest vertex cost) "
                 "(1 = whenever it can be improved at all); otherwise the "
                 "input graph is kept, with its exchanged degrees and "
                 "orientation")
      ->capture_default_str();
  app.add_option("--primary-edge-weight", conf.primary_edge_weight,
                 "When the primary load balancing redistributes, split by "
                 "(1 - b) cost/total cost + b degree/total degree: at most "
                 "about avg/b edges and avg/(1 - b) cost per rank (0 = the "
                 "cost alone; default 0.25); the rebalance decision stays on the cost")
      ->check(CLI::Range(0.0, 0.99))
      ->capture_default_str();
  app.add_option("--primary-send-weight", conf.primary_send_weight,
                 "IDPD and IOD only: add w * d+(v) * (ranks holding a cut out-neighbor "
                 "of v) to the cost, the elements v sends, at w intersected "
                 "elements each (0 = the cost alone)")
      ->check(CLI::NonNegativeNumber)
      ->capture_default_str();
  app.add_flag("--tentative-send-split", conf.tentative_send_split,
               "With --primary-send-weight: count the ranks under the split "
               "the cost alone would give, not under the input's distribution");
  app.add_flag("--log-memory", conf.log_memory,
               "Log the peak RSS (max and avg over the ranks, rank of the "
               "max) after the input and each phase; synchronizes the ranks "
               "at every phase boundary");
  add_enum_option(app, "--rebalance-precheck", conf.rebalance_precheck)
      ->description(
          "degree-bound: first the cost with each ghost's out-degree bounded "
          "by its degree (IDD for IDPD; needs only the degree exchange), and "
          "keep the input graph if its max/avg does not exceed "
          "--rebalance-threshold; none: exchange the ghosts' out-degrees and "
          "compute the cost always");

  app.add_option("--caliper-config", conf.caliper_config,
                 "Caliper config, e.g. \"katric-timers,katric-counters\" "
                 "(JSON), \"spot,katric-counters\" or "
                 "\"runtime-report\". "
                 "Caliper's CALI_CONFIG environment variable works "
                 "independently of this option.");
  app.add_option(
      "--caliper-output", conf.caliper_output,
      "Output prefix: <prefix>.cali (spot, for Thicket), <prefix>.timers.json "
      "and <prefix>.counters.json. Enables "
      "spot,katric-timers,katric-counters unless --caliper-config is given.");

  app.add_option("--num-threads", conf.num_threads);
  app.add_option("--global-degree-of-parallelism",
                 conf.global_degree_of_parallelism);
  app.add_option("--local-degree-of-parallelism",
                 conf.local_degree_of_parallelism);

  app.add_flag("--pseudo2core", conf.pseudo2core);
  // on by default; kaval omits false flags, so suites turn it off with
  // `no-message-trimming: true`
  app.add_flag("--message-trimming,!--no-message-trimming",
               conf.message_trimming,
               "Global phase: send each rank only the part of N+(v) from its "
               "first receiver on (in orientation order), and "
               "nothing if no entry follows it")
      ->default_str("true");

  app.add_flag("--overlap-local-phase", conf.overlap_local_phase,
               "Run the local phase inside the global phase, after sending, "
               "polling while it works");
  app.add_option("--overlap-poll-work", conf.overlap_poll_work,
                 "With --overlap-local-phase: poll after this many intersected "
                 "elements of the local phase")
      ->check(CLI::PositiveNumber);
  app.add_flag("--share-neighborhoods", conf.share_neighborhoods,
               "Global phase: vertices of a rank with the same out-neighbors "
               "send them once to each rank, with the ids of all of them (not "
               "with --send-windows)");
  app.add_option("--share-min-neighbors", conf.share_min_neighbors,
                 "--share-neighborhoods: only vertices with at least this many "
                 "out-neighbors")
      ->check(CLI::Range(std::size_t{2},
                         std::numeric_limits<std::size_t>::max()));
  app.add_flag("--local-flags", conf.local_flags,
               "Local phase: mark N+(v) once per tail (with >= 2 heads) in a "
               "flag array and probe each head's N+(u), instead of merging "
               "per edge");
  app.add_flag("--move-out-edges", conf.move_out_edges,
               "Primary load balancing: move only the out-edges, with the "
               "heads' degrees, and skip preprocessing's degree exchange and "
               "orientation (with --contraction, the in-neighbors move as "
               "well). No effect with --model-rebalance, "
               "--send-diagnostics, --hot-target-diagnostics, "
               "--replicate-hot-targets (selection load) or cost function N");
  app.add_option("--send-windows", conf.send_windows,
                 "Global phase (with message trimming): send in K rounds, a "
                 "message in round k if its first receiver lies in the k-th "
                 "of K equal slices of the destination's vertex range")
      ->check(CLI::PositiveNumber)
      ->capture_default_str();

  app.add_flag("--model-rebalance", conf.model_rebalance,
               "Second redistribution after the primary load balancing, by "
               "a cost model of the push on the moved graph");
  app.add_option("--model-send-weight", conf.model_send_weight,
                 "--model-rebalance: factor on the send terms")
      ->check(CLI::NonNegativeNumber);
  app.add_option("--replicate-hot-targets", conf.hot_target_factor,
                 "Global phase: ranks above this factor x the average load "
                 "hand the intersections of (target, sender rank) pairs to "
                 "the senders, with a replica of the target's "
                 "out-neighborhood (0: off; DiTriC only)")
      ->check(CLI::NonNegativeNumber);
  app.add_option("--hot-target-min-in", conf.hot_target_min_in,
                 "--replicate-hot-targets: offer a pair only with at least "
                 "this many in-neighbors of the target on the sender rank")
      ->check(CLI::PositiveNumber);
  add_enum_option(app, "--hot-target-selection", conf.hot_target_selection)
      ->description("load: the pairs of --replicate-hot-targets. hubs: the "
                    "vertices of highest in-degree, replicated on every rank "
                    "(--replicate-hot-targets has no effect)");
  app.add_option("--hub-budget", conf.hub_budget,
                 "--hot-target-selection hubs: replicate out-neighborhoods up "
                 "to this fraction of the average number of out-edges per rank")
      ->check(CLI::NonNegativeNumber);
  app.add_option("--hub-budget-words", conf.hub_budget_words,
                 "--hot-target-selection hubs: replicate out-neighborhoods up "
                 "to this many words, whatever the number of ranks (0 = "
                 "--hub-budget)");
  app.add_flag("--hot-target-diagnostics", conf.hot_target_diagnostics,
               "Preprocessing: per-rank counters of the handling work that "
               "replicating targets could move (DiTriC only)");
  app.add_flag("--diagnostics-only", conf.diagnostics_only,
               "Stop after the local phase (counters only; the triangle "
               "count is incomplete)");
  app.add_flag("--count-messages-only", conf.count_messages_only,
               "Global phase: build the messages, but count them instead of "
               "sending them (the triangle count is incomplete)");
  app.add_flag("--handle-twice", conf.handle_twice,
               "Global phase: handle every message a second time, uncounted "
               "(counter handle_again_ns): the cost with cached lists");
  app.add_flag("--handle-diagnostics", conf.handle_diagnostics,
               "Global phase: time the intersections, count the elements "
               "they touch and the targets' hits");
  app.add_flag("--send-diagnostics", conf.send_diagnostics,
               "Before preprocessing: what-if counters for the global phase's "
               "send imbalance (vertex concentration, direction per rank "
               "pair, replicated hubs); DiTriC only");

  add_enum_option(app, "--degree-exchange", conf.degree_exchange);
  app.add_flag("--contraction", conf.contraction,
               "CETRIC: the local phase also finds the triangles with two "
               "local vertices (through the ghosts' out-edges to "
               "local vertices), the global phase sends only the cut edges. "
               "Without: DiTriC");
  add_enum_option(app, "--algorithm", conf.algorithm)
      ->description("katric, or a competitor (each needs "
                    "its CMake option KATRIC_COMPETITOR_<NAME>)");

  add_enum_option(app, "--tric-variant", conf.tric_variant)
      ->group("TriC (--algorithm tric)");
  app.add_option("--tric-buffer-size", conf.tric_buffer_size,
                 "Per-rank buffer size of the buffered variants (TriC's -s)")
      ->check(
          CLI::Range(std::size_t{100}, std::numeric_limits<std::size_t>::max()))
      ->group("TriC (--algorithm tric)");
  app.add_flag("--tric-sparse-ranges", conf.tric_sparse_ranges,
               "Buffered variants: fetch the neighbour id ranges of the ghosts "
               "from their owners instead of TriC's "
               "allreduce of all 2n ranges onto every rank (O(n) memory per "
               "rank); the pruning stays the same")
      ->group("TriC (--algorithm tric)");
  app.add_option("--havoqgt-delegate-threshold",
                 conf.havoqgt_delegate_threshold,
                 "Vertices with a higher degree become delegates (split over "
                 "all ranks)")
      ->capture_default_str()
      ->group("HavoqGT (--algorithm havoqgt)");
  app.add_option("--havoqgt-partition-passes", conf.havoqgt_partition_passes,
                 "Edge partitioning passes during graph construction (at most "
                 "the ranks per node)")
      ->capture_default_str()
      ->check(CLI::PositiveNumber)
      ->group("HavoqGT (--algorithm havoqgt)");
  app.add_option("--havoqgt-chunk-size", conf.havoqgt_chunk_size,
                 "Edges per chunk during graph construction")
      ->capture_default_str()
      ->check(CLI::PositiveNumber)
      ->group("HavoqGT (--algorithm havoqgt)");
  app.add_flag("--havoqgt-stats,!--no-havoqgt-stats", conf.havoqgt_stats,
               "Compute and print HavoqGT's diagnostics (allreduces, degree "
               "histograms) between orientation and count, "
               "as its own driver does")
      ->group("HavoqGT (--algorithm havoqgt)");
  app.add_option("--xxtric-buffer-size", conf.xxtric_buffer_size,
                 "Per-rank buffer size (xxtric's -s); -1: twice the ghost "
                 "entries, i.e. no cap (its default)")
      ->capture_default_str()
      ->group("xxtric (--algorithm xxtric)");
  app.add_flag("--xxtric-sparse-ranges", conf.xxtric_sparse_ranges,
               "Fetch the neighbour id ranges of the ghosts from their owners "
               "instead of xxtric's allreduce of all 2n ranges onto every "
               "rank (O(n) memory per rank); the pruning stays the same")
      ->group("xxtric (--algorithm xxtric)");
  app.add_option("--lcc-cache-size", conf.lcc_cache_size,
                 "Bytes per rank LCC computes CLaMPI's cache sizes from (LCC "
                 "hard-coded 8 GiB). No effect, as published, unless "
                 "--lcc-apply-cache-size: CLaMPI reads its sizes at startup "
                 "from CL_MEM_SIZE / CL_HT_ENTRIES (default 128 MiB, 2000 "
                 "entries, then adaptive)")
      ->capture_default_str()
      ->group("LCC (--algorithm lcc)");
  app.add_flag("--lcc-degree-reduction", conf.lcc_degree_reduction,
               "Remove degree-1 vertices before partitioning (LCC's -H 1)")
      ->group("LCC (--algorithm lcc)");
  app.add_flag("--lcc-trim-memory", conf.lcc_trim_memory,
               "Not in LCC: leave out its O(N) arrays that it never reads, "
               "and size the receive buffers to the maximum degree instead "
               "of N (same count, less memory)")
      ->group("LCC (--algorithm lcc)");
  app.add_flag("--lcc-apply-cache-size", conf.lcc_apply_cache_size,
               "Not in LCC: let the cache sizes LCC computes from "
               "--lcc-cache-size take effect (offsets cache 3.2 N bytes, "
               "O(N) memory per rank); as published they have none")
      ->group("LCC (--algorithm lcc)");
  app.add_flag("--lcc-mixed-hash", conf.lcc_mixed_hash,
               "Not in LCC: CLaMPI's caches hash their keys with a mixing "
               "function; its published hash is linear in (rank, "
               "displacement), so with remote vertices on few ranks the "
               "adaptive hash tables grow without bound (same count)")
      ->group("LCC (--algorithm lcc)");
  add_enum_option(app, "--tripoll-variant", conf.tripoll_variant)
      ->group("TriPoll (--algorithm tripoll)");
  add_enum_option(app, "--tripoll-routing", conf.tripoll_routing)
      ->group("TriPoll (--algorithm tripoll)");
  app.add_option("--grape-threads", conf.grape_threads,
                 "Threads per rank; 0 = GRAPE's default (the node's hardware "
                 "threads / ranks on the node)")
      ->capture_default_str()
      ->group("GRAPE (--algorithm grape)");
  app.add_flag("--grape-global-count", conf.grape_global_count,
               "Only the global count, without LCC's per-vertex counts and "
               "their sync superstep (katric fork switch)")
      ->group("GRAPE (--algorithm grape)");
  app.add_flag("--grape-local-vertex-map", conf.grape_local_vertex_map,
               "GRAPE's local loader (O(local) vertex index, vertices hashed "
               "to ranks) instead of the global vertex map "
               "and map partitioner of its published runs")
      ->group("GRAPE (--algorithm grape)");
  app.add_flag("--grape-lazy-pool", conf.grape_lazy_pool,
               "Message pool starts empty, chunks allocated when used, instead "
               "of preallocating and zeroing >= 16 MiB * (p + 1) * threads "
               "(capped at 60 % of the node's available memory) per rank "
               "(katric fork switch)")
      ->group("GRAPE (--algorithm grape)");

  // `new` was the name of `direct` until 2026-11-20 (job files and configs
  // before); remove once they have run
  add_enum_option(app, "--communication-policy", conf.communication_policy,
                  {{"new", katric::CommunicationPolicy::direct}});

  app.add_flag("--local-parallel", conf.local_parallel);
  app.add_flag("--global-parallel", conf.global_parallel);
  app.add_flag("--parallel-compact", conf.parallel_compact);

  app.add_flag("--edge-partitioning", conf.edge_partitioning);

  add_enum_option(app, "--task-pool-type", conf.task_pool_type);
  app.add_flag("--task-priorities", conf.task_priorities);

  add_enum_option(app, "--message-queue", conf.message_queue);
  // legacy queue only
  add_enum_option(app, "--threshold", conf.threshold);
  app.add_option("--threshold-scale", conf.threshold_scale);
  // BriefKAsten only
  app.add_option("--buffer-size", conf.buffer_size,
                 "BriefKAsten: bytes per destination buffer")
      ->check(CLI::PositiveNumber);
  app.add_option("--request-slots", conf.request_slots,
                 "BriefKAsten: sends in flight at once")
      ->check(CLI::PositiveNumber);
  app.add_flag("--flow-control,!--no-flow-control", conf.flow_control,
               "BriefKAsten: credit-based flow control")
      ->default_str("true");
  app.add_flag("--credit-unit-buffers,!--credit-unit-elements",
               conf.credit_unit_buffers,
               "BriefKAsten: a credit is a buffer (default) or an element "
               "(v0.5.0)")
      ->default_str("true");
  app.add_option("--credit-buffers", conf.credit_buffers,
                 "BriefKAsten: credit window per peer, in buffers")
      ->check(CLI::PositiveNumber);
  add_enum_option(app, "--receiver", conf.receiver);
  app.add_option("--poll-skip", conf.poll_skip,
                 "BriefKAsten: poll after every n-th sender vertex only")
      ->check(CLI::PositiveNumber);

  add_enum_option(app, "--intersection-method", conf.intersection_method);
  app.add_option("--binary-intersection-cutoff",
                 conf.binary_intersection_cutoff);
  app.add_option("--hybrid-cutoff-scale", conf.hybrid_cutoff_scale);

  CLI11_PARSE_MPI(app, argv.size(), argv.data(), comm.rank(), comm.size());
  if (!katric::is_compiled_in(conf.algorithm)) {
    if (comm.rank() == 0) {
      std::string name(magic_enum::enum_name(conf.algorithm));
      std::ranges::transform(name, name.begin(),
                             [](unsigned char c) { return std::toupper(c); });
      std::cerr << "--algorithm " << katric::cli_name(conf.algorithm)
                << " is not compiled in: configure with -DKATRIC_COMPETITOR_"
                << name << "=ON\n";
    }
    MPI_Finalize();
    std::exit(1);
  }
  if (conf.tric_sparse_ranges &&
      conf.tric_variant != katric::TricVariant::buffered &&
      conf.tric_variant != katric::TricVariant::hash2) {
    if (comm.rank() == 0) {
      std::cerr << "--tric-sparse-ranges is implemented only for "
                   "--tric-variant buffered and hash2\n";
    }
    MPI_Finalize();
    std::exit(1);
  }
  // BriefKAsten's grid proxies forward from inside the receive handler and
  // block for a send slot; without credit-based flow control two proxies can
  // wait for each other (notes/briefkasten-migration.md, step 5)
  if (conf.message_queue == katric::MessageQueue::briefkasten &&
      conf.communication_policy == katric::CommunicationPolicy::grid &&
      !conf.flow_control) {
    if (comm.rank() == 0) {
      std::cerr << "--communication-policy grid needs flow control with "
                   "--message-queue briefkasten (drop --no-flow-control)\n";
    }
    MPI_Finalize();
    std::exit(1);
  }
  if (conf.num_threads == 0) {
    conf.num_threads = 1;  // all cores of the hybrid path, see below
  }
  if (conf.num_threads > 1) {
    // the phases are sequential; the options of the hybrid path
    // (--local-parallel, --global-parallel,
    // --edge-partitioning, --task-pool-type, --task-priorities,
    // --*-degree-of-parallelism) stay accepted so that the paper configurations
    // parse, and come back into use when it is re-ported
    // (notes/refactoring-plan.md)
    if (comm.rank() == 0) {
      std::cerr << "--num-threads > 1 is not supported: the hybrid (MPI + TBB) "
                   "path is being re-ported\n";
    }
    MPI_Finalize();
    std::exit(1);
  }
  if (conf.send_windows > 1 && !conf.message_trimming) {
    if (comm.rank() == 0) {
      std::cerr << "--send-windows > 1 needs message trimming\n";
    }
    MPI_Finalize();
    std::exit(1);
  }
  if (conf.caliper_config.empty() && !conf.caliper_output.empty()) {
    conf.caliper_config = "spot,katric-timers,katric-counters";
  }
  conf.options = option_values(app);
  return conf;
}
