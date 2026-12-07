#!/bin/bash
# MPI_Alltoallv with > 2 GiB received on the hub ranks, as KaGen's RMAT redistribution in GRAPE's crashed runs
# (alltoallv_large.cpp). 12 nodes, 1 rank per node. Submit from this directory:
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

export I_MPI_JOB_TIMEOUT=300
run() { mpiexec -n "$1" --perhost 1 ./alltoallv_large "${@:2}"; echo "exit code $?"; }

# As the crashed runs: 2e8 elements per rank, hub ranks receive ~3.4 GiB
run 12
# GRAPE's runs requested MPI_THREAD_MULTIPLE
run 12 --thread-multiple
# Intel MPI's two Alltoallv algorithms (1: Isend/Irecv + Waitall, 2: Plum's)
I_MPI_ADJUST_ALLTOALLV=1 run 12
I_MPI_ADJUST_ALLTOALLV=2 run 12
# Control: half the volume, hub ranks receive ~1.7 GiB (< 2 GiB)
run 12 --elements 100000000
# Control: 3 ranks (balanced, ~1 GiB each), where GRAPE ran
run 3
