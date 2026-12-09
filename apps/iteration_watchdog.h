#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>

namespace katric {

/// --max-iteration-time: ends the process with exit code 3 if the iteration it
/// guards (constructor to destructor) is not done within the limit. Checked
/// while the iteration runs, so a slow iteration costs the limit, not its full
/// time. Every rank guards the same iteration, started after a barrier, so all
/// ranks stop at about the same time; mpiexec ends the job on the first exit.
/// No MPI calls from the watchdog thread (the thread level may be funneled).
class IterationWatchdog {
public:
  IterationWatchdog(double limit_seconds, std::size_t iteration,
                    std::size_t iterations, bool report) {
    if (limit_seconds <= 0.0) {
      return;
    }
    auto const deadline =
        std::chrono::steady_clock::now() +
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(limit_seconds));
    thread_ = std::thread([this, deadline, limit_seconds, iteration, iterations,
                           report] {
      std::unique_lock lock(mutex_);
      if (done_cv_.wait_until(lock, deadline, [this] { return done_; })) {
        return;
      }
      if (report) {
        // stdout, not stderr: the job's stdout log is split per run (kaval's
        // Starting / Finished markers), which is where run_status looks; the
        // other ranks only show up there as killed by Hydra
        std::fprintf(stdout,
                     "iteration %zu/%zu exceeds --max-iteration-time %g s, "
                     "stopping\n",
                     iteration + 1, iterations, limit_seconds);
        std::fflush(stdout);
      }
      std::_Exit(3);
    });
  }
  IterationWatchdog(IterationWatchdog const&) = delete;
  IterationWatchdog& operator=(IterationWatchdog const&) = delete;
  IterationWatchdog(IterationWatchdog&&) = delete;
  IterationWatchdog& operator=(IterationWatchdog&&) = delete;
  ~IterationWatchdog() {
    if (!thread_.joinable()) {
      return;
    }
    {
      std::scoped_lock lock(mutex_);
      done_ = true;
    }
    done_cv_.notify_one();
    thread_.join();
  }

private:
  std::mutex mutex_;
  std::condition_variable done_cv_;
  bool done_ = false;
  std::thread thread_;
};

}  // namespace katric
