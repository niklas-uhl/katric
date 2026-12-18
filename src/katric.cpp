// The algorithm (declared in katric/katric.h), compiled once here so that the
// harness does not instantiate the phases. Each phase function opens its
// Caliper region and reports its counters; a single call gets a block here.
#include "katric/katric.h"

#include <cstddef>
#include <utility>

#include <caliper/cali.h>
#include <kagen.h>
#include <kamping/v2/comm.hpp>

#include "katric/config.h"
#include "katric/graph/graph.h"
#include "katric/memory_log.h"
#include "katric/phases/global.h"
#include "katric/phases/hot_targets.h"
#include "katric/phases/load_balancing.h"
#include "katric/phases/local.h"
#include "katric/phases/preprocessing.h"
#include "katric/phases/send_diagnostics.h"
#include "katric/triangle_counter.h"

namespace katric {

auto count_triangles(kagen::Graph const& input,
                     Config const& conf,
                     kamping::v2::comm_view comm) -> std::size_t {
  TriangleCounter triangles;
  auto G = [&] {
    CALI_CXX_MARK_SCOPE("input_graph");
    return graph::Graph::from_kagen(input, comm);
  }();
  log_memory(conf.log_memory, "input_graph", comm);
  HubLists hubs;  // --hot-target-selection hubs
  G = primary_load_balancing(std::move(G), conf, hubs);  // vertices move: a new graph
  log_memory(conf.log_memory, "primary_load_balancing", comm);
  if (conf.model_rebalance) {
    G = model_load_balancing(std::move(G), conf);
    log_memory(conf.log_memory, "model_load_balancing", comm);
  }
  std::size_t const threshold = get_threshold(G, conf);
  if (conf.send_diagnostics) {
    send_diagnostics(G, conf);
  }
  HotTargets const hot = preprocessing(G, conf, hubs);
  log_memory(conf.log_memory, "preprocessing", comm);
  if (conf.overlap_local_phase) {
    // the local phase runs inside the global phase, on the kept handles
    global_ids(G, conf);
    log_memory(conf.log_memory, "global_ids", comm);
    Replicas const replicas = replicate_hot_targets(G, conf, hot, hubs);
    global_phase(G, conf, threshold, triangles, hot, replicas);
    G.release_handles();
    log_memory(conf.log_memory, "global_phase", comm);
  } else {
    local_phase(G, conf, triangles);
    log_memory(conf.log_memory, "local_phase", comm);
    if (conf.diagnostics_only) {
      // counters only: the global phase is skipped, the count is incomplete
      return reduce(triangles, comm);
    }
    global_ids(G, conf);
    log_memory(conf.log_memory, "global_ids", comm);
    Replicas const replicas = replicate_hot_targets(G, conf, hot, hubs);
    global_phase(G, conf, threshold, triangles, hot, replicas);
    log_memory(conf.log_memory, "global_phase", comm);
  }
  return reduce(triangles, comm);
}

}  // namespace katric
