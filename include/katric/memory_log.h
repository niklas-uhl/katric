// `--log-memory`: one log line per phase boundary with the peak resident set size so far (max and average over the
// ranks, and the rank of the max), so that a run killed for lack of memory shows the last phase it finished. Off by
// default: the allreduce at every boundary synchronizes the ranks, which moves waiting time between phases.
#pragma once


#include <mpi.h>
#include <spdlog/spdlog.h>
#include <sys/resource.h>

#include <kamping/v2/comm.hpp>

namespace katric {

/// The peak resident set size of this process so far, in MiB (ru_maxrss is KiB on Linux, bytes on macOS).
inline auto peak_rss_mib() -> double {
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
#ifdef __APPLE__
  return static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0);
#else
  return static_cast<double>(usage.ru_maxrss) / 1024.0;
#endif
}

/// Collective if `enabled`: logs (rank 0, logger "root") the peak RSS after the phase `after`, and flushes.
inline void log_memory(bool enabled, char const* after, kamping::v2::comm_view comm) {
  if (!enabled) {
    return;
  }
  struct {
    double value;
    int rank;
  } local{peak_rss_mib(), comm.rank()}, max{};
  double sum = 0.0;
  MPI_Allreduce(&local, &max, 1, MPI_DOUBLE_INT, MPI_MAXLOC, comm.mpi_handle());
  MPI_Allreduce(&local.value, &sum, 1, MPI_DOUBLE, MPI_SUM, comm.mpi_handle());
  if (comm.rank() == 0) {
    if (auto const logger = spdlog::get("root")) {
      logger->info("peak RSS after {}: max {:.0f} MiB (rank {}), avg {:.0f} MiB", after, max.value, max.rank,
                   sum / comm.size());
      logger->flush();
    }
  }
}

} // namespace katric
