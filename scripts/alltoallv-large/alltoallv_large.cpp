// Reproducer for GRAPE's segfault on RMAT at 12 ranks (notes/competitors.md, GRAPE findings): KaGen's
// RedistributeEdgesByVertexRange exchanges the edges with one MPI_Alltoallv (int counts and displacements, in
// MPI_UINT64_T elements). With one rank per node and KaGen's unscrambled RMAT, the hub ranks (0, 4, 8 at p = 12)
// receive ~3.7 GB in that call, ~310 MB from each peer. This does the same exchange without KaGen and checks every
// received element. Job 6502199: Intel MPI's default and Plum's Alltoallv abort (PSM2 "TID Update: Bad address"),
// Isend/Irecv (I_MPI_ADJUST_ALLTOALLV=1) is correct.
//
// Modes:
//   dense (default): the RMAT volumes. KaGen sends an edge to the rank of its source, and the source id lands on rank
//     id mod p, where id has probability 0.76^(zero bits) * 0.24^(one bits) (a = 0.57, b = c = 0.19, 2^log_n ids).
//     Each rank sends --elements (default 2e8 = 1e8 edges as two uint64, as in the crashed run) by these shares.
//   --sparse: small messages (--sparse-elements per peer, default 1M = 8 MiB), but each receiver puts source s's block
//     at s * stride, so the last blocks start past --sparse-span-gib (default 2.25 GiB) in a mostly unused receive
//     buffer. If only the blocks past 2 GiB fail, a byte displacement is computed in 32 bits (not the volume).
//   --large-count: MPI_Alltoallv_c (MPI_Count counts, MPI_Aint displacements); needs -DALLTOALLV_LARGE_COUNT.
//
// Build:  mpicxx -O2 -std=c++17 -o alltoallv_large alltoallv_large.cpp
//         mpicxx -O2 -std=c++17 -DALLTOALLV_LARGE_COUNT -o alltoallv_large_c alltoallv_large.cpp
// Run:    mpiexec -n 12 --perhost 1 ./alltoallv_large [--elements N] [--log-n L] [--sparse [--sparse-elements N]
//         [--sparse-span-gib G]] [--large-count] [--thread-multiple] [--repeat R]
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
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

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

}  // namespace

int main(int argc, char** argv) {
  long long elements = 200000000;
  int log_n = 25;
  bool sparse = false;
  long long sparse_elements = 1 << 20;
  double sparse_span_gib = 2.25;
  bool large_count = false;
  bool thread_multiple = false;
  int repeat = 1;
  for (int i = 1; i < argc; ++i) {
    std::string const arg = argv[i];
    if (arg == "--elements" && i + 1 < argc) {
      elements = std::atoll(argv[++i]);
    } else if (arg == "--log-n" && i + 1 < argc) {
      log_n = std::atoi(argv[++i]);
    } else if (arg == "--sparse") {
      sparse = true;
    } else if (arg == "--sparse-elements" && i + 1 < argc) {
      sparse_elements = std::atoll(argv[++i]);
    } else if (arg == "--sparse-span-gib" && i + 1 < argc) {
      sparse_span_gib = std::atof(argv[++i]);
    } else if (arg == "--large-count") {
      large_count = true;
    } else if (arg == "--thread-multiple") {
      thread_multiple = true;
    } else if (arg == "--repeat" && i + 1 < argc) {
      repeat = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
      return 1;
    }
  }
#ifndef ALLTOALLV_LARGE_COUNT
  if (large_count) {
    std::fprintf(stderr, "--large-count needs a build with -DALLTOALLV_LARGE_COUNT\n");
    return 1;
  }
#endif

  int provided = MPI_THREAD_SINGLE;
  MPI_Init_thread(&argc, &argv, thread_multiple ? MPI_THREAD_MULTIPLE : MPI_THREAD_SINGLE, &provided);
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  // Counts and displacements in elements, 64 bit here; passed as int (as KaGen) or, with --large-count, as
  // MPI_Count / MPI_Aint
  std::vector<long long> send_counts(size, 0);
  std::vector<long long> recv_counts(size, 0);
  std::vector<long long> send_displs(size, 0);
  std::vector<long long> recv_displs(size, 0);
  if (sparse) {
    for (int peer = 0; peer < size; ++peer) {
      send_counts[peer] = peer == rank ? 0 : sparse_elements;
      recv_counts[peer] = peer == rank ? 0 : sparse_elements;
    }
    // Source s's block at s * stride; the last source's block starts at sparse_span_gib
    long long const stride = static_cast<long long>(sparse_span_gib * kGiB / 8.0) / std::max(size - 1, 1);
    for (int src = 0; src < size; ++src) {
      recv_displs[src] = src * stride;
    }
  } else {
    auto const share = rmat_shares(size, log_n);
    for (int dst = 0; dst < size; ++dst) {
      send_counts[dst] = dst == rank ? 0 : std::llround(elements * share[dst] / 2.0) * 2;
    }
    std::vector<int> send_counts_int(send_counts.begin(), send_counts.end());
    std::vector<int> recv_counts_int(size);
    MPI_Alltoall(send_counts_int.data(), 1, MPI_INT, recv_counts_int.data(), 1, MPI_INT, MPI_COMM_WORLD);
    recv_counts.assign(recv_counts_int.begin(), recv_counts_int.end());
    std::exclusive_scan(recv_counts.begin(), recv_counts.end(), recv_displs.begin(), 0LL);
  }
  std::exclusive_scan(send_counts.begin(), send_counts.end(), send_displs.begin(), 0LL);
  long long const send_size = send_displs.back() + send_counts.back();
  long long recv_size = 0;
  long long recv_volume = 0;
  for (int src = 0; src < size; ++src) {
    recv_size = std::max(recv_size, recv_displs[src] + recv_counts[src]);
    recv_volume += recv_counts[src];
  }
  long long const max_displ = *std::max_element(recv_displs.begin(), recv_displs.end());

  if (rank == 0) {
    std::printf("p=%d mode=%s%s thread_level=%s (provided %d) repeat=%d", size, sparse ? "sparse" : "dense",
                large_count ? " large-count (MPI_Alltoallv_c)" : " (MPI_Alltoallv, int)",
                thread_multiple ? "multiple" : "single", provided, repeat);
    if (sparse) {
      std::printf(" elements_per_peer=%lld span=%.3f GiB\n", sparse_elements, sparse_span_gib);
    } else {
      std::printf(" log_n=%d elements_per_rank=%lld\n", log_n, elements);
    }
  }

  std::vector<std::uint64_t> send_buf(send_size);
  for (int dst = 0; dst < size; ++dst) {
    for (long long j = 0; j < send_counts[dst]; ++j) {
      send_buf[send_displs[dst] + j] = encode(rank, dst, j);
    }
  }
  // Not value-initialized: in sparse mode most of it is never touched
  std::unique_ptr<std::uint64_t[]> recv_buf(new std::uint64_t[recv_size]);

  std::vector<int> send_counts_int(send_counts.begin(), send_counts.end());
  std::vector<int> recv_counts_int(recv_counts.begin(), recv_counts.end());
  std::vector<int> send_displs_int(send_displs.begin(), send_displs.end());
  std::vector<int> recv_displs_int(recv_displs.begin(), recv_displs.end());
#ifdef ALLTOALLV_LARGE_COUNT
  std::vector<MPI_Count> send_counts_c(send_counts.begin(), send_counts.end());
  std::vector<MPI_Count> recv_counts_c(recv_counts.begin(), recv_counts.end());
  std::vector<MPI_Aint> send_displs_c(send_displs.begin(), send_displs.end());
  std::vector<MPI_Aint> recv_displs_c(recv_displs.begin(), recv_displs.end());
#endif

  bool all_ok = true;
  for (int r = 0; r < repeat; ++r) {
    for (int src = 0; src < size; ++src) {
      std::fill_n(recv_buf.get() + recv_displs[src], recv_counts[src], ~std::uint64_t{0});
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double const start = MPI_Wtime();
    if (large_count) {
#ifdef ALLTOALLV_LARGE_COUNT
      MPI_Alltoallv_c(send_buf.data(), send_counts_c.data(), send_displs_c.data(), MPI_UINT64_T, recv_buf.get(),
                      recv_counts_c.data(), recv_displs_c.data(), MPI_UINT64_T, MPI_COMM_WORLD);
#endif
    } else {
      MPI_Alltoallv(send_buf.data(), send_counts_int.data(), send_displs_int.data(), MPI_UINT64_T, recv_buf.get(),
                    recv_counts_int.data(), recv_displs_int.data(), MPI_UINT64_T, MPI_COMM_WORLD);
    }
    double const seconds = MPI_Wtime() - start;

    std::uint64_t errors = 0;
    std::string bad_sources;
    long long first_error = -1;
    int first_error_src = -1;
    for (int src = 0; src < size; ++src) {
      std::uint64_t src_errors = 0;
      for (long long j = 0; j < recv_counts[src]; ++j) {
        long long const pos = recv_displs[src] + j;
        if (recv_buf[pos] != encode(src, rank, j)) {
          if (errors + src_errors == 0) {
            first_error = pos;
            first_error_src = src;
          }
          ++src_errors;
        }
      }
      if (src_errors > 0) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), " %d@%.3fGiB", src, recv_displs[src] * 8.0 / kGiB);
        bad_sources += buf;
      }
      errors += src_errors;
    }
    // Per rank, in rank order
    for (int i = 0; i < size; ++i) {
      if (i == rank) {
        std::printf("repeat %d rank %2d: recv %12lld elements (%7.3f GiB, last block at %7.3f GiB, buffer %7.3f GiB) "
                    "send %7.3f GiB %7.2f s errors %llu",
                    r, rank, recv_volume, recv_volume * 8.0 / kGiB, max_displ * 8.0 / kGiB, recv_size * 8.0 / kGiB,
                    send_size * 8.0 / kGiB, seconds, static_cast<unsigned long long>(errors));
        if (errors > 0) {
          std::printf(" (bad sources@block offset:%s; first at element %lld from rank %d: got %016llx, "
                      "expected %016llx)",
                      bad_sources.c_str(), first_error, first_error_src,
                      static_cast<unsigned long long>(recv_buf[first_error]),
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
