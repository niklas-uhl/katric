// Reproducer for GRAPE's segfault on RMAT at 12 ranks (doc/competitors.md, GRAPE findings): KaGen's
// RedistributeEdgesByVertexRange exchanges the edges with one MPI_Alltoallv (int counts and displacements, in
// MPI_UINT64_T elements). With one rank per node and KaGen's unscrambled RMAT, the hub ranks (0, 4, 8 at p = 12)
// receive ~3.7 GB in that call, ~310 MB from each peer, and the crash follows in KaGen's FinalizeCSR, as if edges came
// back wrong. This does the same exchange without KaGen and checks every received element.
//
// The volume to each destination follows the RMAT model behind the crash: KaGen sends an edge to the rank of its
// source, and the source id lands on rank id mod p, where id has probability 0.76^(zero bits) * 0.24^(one bits)
// (a = 0.57, b = c = 0.19, 2^log_n ids). Each rank sends --elements (default 2e8 = 1e8 edges as two uint64, as in the
// crashed run) split by these shares.
//
// Build:  mpicxx -O2 -std=c++17 -o alltoallv_large alltoallv_large.cpp
// Run:    mpiexec -n 12 --perhost 1 ./alltoallv_large [--elements N] [--log-n L] [--thread-multiple] [--repeat R]
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

auto encode(std::uint64_t src, std::uint64_t dst, std::uint64_t index) -> std::uint64_t {
  return (src << 56) | (dst << 48) | index;
}

/// Share of RMAT edge sources on each rank, ids mapped to rank id mod p.
auto rmat_shares(int p, int log_n) -> std::vector<double> {
  std::vector<double> share(p, 0.0);
  std::uint64_t const n = std::uint64_t{1} << log_n;
  std::vector<double> weight(log_n + 1);
  for (int ones = 0; ones <= log_n; ++ones) {
    weight[ones] = std::pow(0.76, log_n - ones) * std::pow(0.24, ones);
  }
  for (std::uint64_t id = 0; id < n; ++id) {
    share[id % p] += weight[__builtin_popcountll(id)];
  }
  double const total = std::accumulate(share.begin(), share.end(), 0.0);
  for (auto& s : share) {
    s /= total;
  }
  return share;
}

}  // namespace

int main(int argc, char** argv) {
  long long elements = 200000000;
  int log_n = 25;
  bool thread_multiple = false;
  int repeat = 1;
  for (int i = 1; i < argc; ++i) {
    std::string const arg = argv[i];
    if (arg == "--elements" && i + 1 < argc) {
      elements = std::atoll(argv[++i]);
    } else if (arg == "--log-n" && i + 1 < argc) {
      log_n = std::atoi(argv[++i]);
    } else if (arg == "--thread-multiple") {
      thread_multiple = true;
    } else if (arg == "--repeat" && i + 1 < argc) {
      repeat = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
      return 1;
    }
  }

  int provided = MPI_THREAD_SINGLE;
  MPI_Init_thread(&argc, &argv, thread_multiple ? MPI_THREAD_MULTIPLE : MPI_THREAD_SINGLE, &provided);
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  auto const share = rmat_shares(size, log_n);
  // As KaGen: int counts in elements, int exclusive scans (each count is even, two uint64 per edge)
  std::vector<int> send_counts(size);
  for (int dst = 0; dst < size; ++dst) {
    send_counts[dst] = dst == rank ? 0 : static_cast<int>(std::llround(elements * share[dst] / 2.0) * 2);
  }
  std::vector<int> recv_counts(size);
  MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
  std::vector<int> send_displs(size);
  std::vector<int> recv_displs(size);
  std::exclusive_scan(send_counts.begin(), send_counts.end(), send_displs.begin(), 0);
  std::exclusive_scan(recv_counts.begin(), recv_counts.end(), recv_displs.begin(), 0);
  std::uint64_t const total_send = static_cast<std::uint64_t>(send_displs.back()) + send_counts.back();
  std::uint64_t const total_recv = static_cast<std::uint64_t>(recv_displs.back()) + recv_counts.back();
  // The same sums in 64 bits: the int scans above overflow past 2^31 elements (not the case at the default size)
  std::uint64_t const total_recv_64 =
      std::accumulate(recv_counts.begin(), recv_counts.end(), std::uint64_t{0},
                      [](std::uint64_t sum, int c) { return sum + static_cast<std::uint64_t>(c); });

  if (rank == 0) {
    std::printf("p=%d log_n=%d elements_per_rank=%lld thread_level=%s (provided %d) repeat=%d\n", size, log_n,
                elements, thread_multiple ? "multiple" : "single", provided, repeat);
  }

  std::vector<std::uint64_t> send_buf(total_send);
  for (int dst = 0; dst < size; ++dst) {
    for (int j = 0; j < send_counts[dst]; ++j) {
      send_buf[send_displs[dst] + j] = encode(rank, dst, j);
    }
  }
  std::vector<std::uint64_t> recv_buf(total_recv);

  bool all_ok = true;
  for (int r = 0; r < repeat; ++r) {
    std::fill(recv_buf.begin(), recv_buf.end(), ~std::uint64_t{0});
    MPI_Barrier(MPI_COMM_WORLD);
    double const start = MPI_Wtime();
    MPI_Alltoallv(send_buf.data(), send_counts.data(), send_displs.data(), MPI_UINT64_T, recv_buf.data(),
                  recv_counts.data(), recv_displs.data(), MPI_UINT64_T, MPI_COMM_WORLD);
    double const seconds = MPI_Wtime() - start;

    std::uint64_t errors = 0;
    long long first_error = -1;
    int first_error_src = -1;
    for (int src = 0; src < size; ++src) {
      for (int j = 0; j < recv_counts[src]; ++j) {
        std::uint64_t const pos = static_cast<std::uint64_t>(recv_displs[src]) + j;
        if (recv_buf[pos] != encode(src, rank, j)) {
          if (errors == 0) {
            first_error = static_cast<long long>(pos);
            first_error_src = src;
          }
          ++errors;
        }
      }
    }
    // Per rank, in rank order
    for (int i = 0; i < size; ++i) {
      if (i == rank) {
        std::printf("repeat %d rank %2d: recv %12llu elements (%7.3f GiB, 64-bit sum %llu) send %7.3f GiB "
                    "%7.2f s errors %llu",
                    r, rank, static_cast<unsigned long long>(total_recv), total_recv * 8.0 / (1u << 30),
                    static_cast<unsigned long long>(total_recv_64), total_send * 8.0 / (1u << 30), seconds,
                    static_cast<unsigned long long>(errors));
        if (errors > 0) {
          std::printf(" (first at element %lld from rank %d: got %016llx, expected %016llx)", first_error,
                      first_error_src, static_cast<unsigned long long>(recv_buf[first_error]),
                      static_cast<unsigned long long>(
                          encode(first_error_src, rank, first_error - recv_displs[first_error_src])));
        }
        std::printf("\n");
        std::fflush(stdout);
      }
      MPI_Barrier(MPI_COMM_WORLD);
    }
    std::uint64_t global_errors = 0;
    MPI_Allreduce(&errors, &global_errors, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) {
      std::printf("repeat %d: %s (%llu wrong elements)\n", r, global_errors == 0 ? "OK" : "WRONG DATA",
                  static_cast<unsigned long long>(global_errors));
      std::fflush(stdout);
    }
    all_ok = all_ok && global_errors == 0;
  }

  MPI_Finalize();
  return all_ok ? 0 : 2;
}
