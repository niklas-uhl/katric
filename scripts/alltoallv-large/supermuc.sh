#!/bin/bash
# MPI_Alltoallv past 2 GiB, as KaGen's RMAT redistribution in GRAPE's crashed runs (alltoallv_large.cpp). 12 nodes,
# 1 rank per node. Submit from this directory:
#   sbatch supermuc.sh
# Output: alltoallv-large-<jobid>.log here. Each run prints per-rank volumes and "OK" or "WRONG DATA".
#SBATCH --nodes=12
#SBATCH -o alltoallv-large-%j.log
#SBATCH -e alltoallv-large-%j.log
#SBATCH -J alltoallv-large
#SBATCH --partition=test
#SBATCH --time=0-00:20:00
#SBATCH --get-user-env
#SBATCH --export=NONE
#SBATCH --account=pn72pu
#SBATCH --switches=1
#SBATCH --ear=off

module restore katric
module load slurm_setup
module list 2>&1

set -x
mpicxx -O2 -std=c++17 -o alltoallv_large alltoallv_large.cpp || exit 1
# MPI_Alltoallv_c (MPI 4.0 large count) may not be declared by this MPI: then the large-count runs are skipped
mpicxx -O2 -std=c++17 -DALLTOALLV_LARGE_COUNT -o alltoallv_large_c alltoallv_large.cpp || echo "no MPI_Alltoallv_c"

export I_MPI_JOB_TIMEOUT=300
run() { mpiexec -n 12 --perhost 1 "$@"; echo "exit code $?"; }

# Job 6502199 (the dense runs): the default and Plum's (I_MPI_ADJUST_ALLTOALLV=2) Alltoallv abort when a hub rank
# receives 3.16 GiB, Isend/Irecv (=1) is correct. Here: is it the volume or a 32-bit byte displacement?
# Sparse: 8 MiB per peer, the blocks from ranks 10 and 11 start past 2 GiB (2.05, 2.25 GiB)
run ./alltoallv_large --sparse
I_MPI_ADJUST_ALLTOALLV=1 run ./alltoallv_large --sparse
I_MPI_ADJUST_ALLTOALLV=2 run ./alltoallv_large --sparse
# Control: same, but all blocks below 2 GiB (last at 1.5 GiB)
run ./alltoallv_large --sparse --sparse-span-gib 1.5
# MPI_Alltoallv_c: sparse and the dense volumes of the crash
if [ -x alltoallv_large_c ]; then
  run ./alltoallv_large_c --sparse --large-count
  run ./alltoallv_large_c --large-count
fi
