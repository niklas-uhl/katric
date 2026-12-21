# Experiments through kaval (https://github.com/niklas-uhl/kaval), checked out into ./kaval at a pinned commit.
# Build first with the `experiments` preset (binary at build/apps/katric). `just --list` shows the recipes.

set dotenv-load := true

export KATRIC_DIR := justfile_directory()

# kaval main (merge of #33, suites with unset env vars are skipped until used)
kaval_rev := "3d3fec56f767d8e1a09126f71cde56d553787a5d"  # kaval PR #36 (node-size-pow2-sqr), unmerged

kaval := "uv run kaval/run-experiments.py --search-dirs ./experiments"

# Clone kaval into ./kaval, or check out the pinned commit in an existing clone
kaval:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ ! -d kaval ]; then git clone https://github.com/niklas-uhl/kaval.git kaval; fi
    git -C kaval fetch --quiet origin
    git -C kaval -c advice.detachedHead=false checkout --quiet {{ kaval_rev }}

# List the experiment suites
list: kaval
    {{ kaval }} --list

# Run the smoke suite (small inputs, --verify) locally with mpiexec
run-local suite="smoke" +args="": kaval
    uv run kaval/run-experiments.py --search-dirs ./experiments/local --machine shared {{ suite }} {{ args }}

# Generate (and submit) SLURM jobs for SuperMUC-NG (as KaCCv2; at least one node, the suite's max_cores applies)
run-supermuc-experiment experiment +args="": kaval
    {{ kaval }} --machine supermuc --module-config katric --command-template ./kaval/command-templates/supermuc-IntelMPI-OpenMP.txt --min-cores 48 {{ experiment }} {{ args }}

# Generate SLURM job files for the institute's single-node machines (spack env `katric`: gcc 15.2, Intel MPI,
# cmake). One build dir per node (-march=native): a CMakeUserPresets.json preset inheriting `experiments` with
# binaryDir build-$env{SLURMD_NODENAME}, configured and built in a job on that node; then BUILD_DIR=<that dir>.
# Graphs: WORK_pn72pu (e.g. in .env) must hold graphs/ in the SuperMUC layout. Slurm counts hardware threads: one rank
# per physical core is -n <cores> --ntasks-per-core=1. Submit a job file with
#   sbatch -p <node> --exclusive -N 1 -n <cores> --ntasks-per-core=1 <jobfile>
run-i10-experiment experiment +args="": kaval
    {{ kaval }} --machine generic-job-file --module-restore-cmd ". /nfs/spack/setup-nocomp.sh && spack env activate" --module-config katric --command-template ./experiments/command-templates/i10-IntelMPI-OpenMP.txt {{ experiment }} {{ args }}

# Generate (and submit) SLURM jobs for HoreKa (as KaCCv2: power-of-two multiples of a node)
run-horeka-experiment experiment +args="": kaval
    {{ kaval }} --machine horeka --module-config katric --command-template ./kaval/command-templates/horeka-IntelMPI.txt --cores node-size-pow2 --min-cores 64 {{ experiment }} {{ args }}

# Generate (and submit) SLURM jobs for HoreKa2
run-horeka2-experiment experiment +args="": kaval
    {{ kaval }} --machine horeka2 --module-config katric --cores node-size-pow2 --min-cores 64 {{ experiment }} {{ args }}

# Copy experiment output from a cluster into eval/data/<cluster> (job binaries excluded)
fetch-from-supermuc:
    rsync -aP --exclude 'bin/' supermuc:cetric/experiment_data/ eval/data/supermuc

fetch-from-horeka:
    rsync -aP --exclude 'bin/' horeka:katric/experiment_data/ eval/data/horeka

fetch-from-horeka2:
    rsync -aP --exclude 'bin/' horeka2:cetric/experiment_data/ eval/data/horeka2

# Summarize experiment directories (kaval's <suite>_<date>): mean of the maximum "total" time per configuration
summary +dirs:
    uv run --group eval eval/katric_eval.py {{ dirs }}

# Open a marimo notebook from eval/ (default explore.py: scaling and phase breakdown of chosen experiment directories)
notebook name="explore":
    uv run --group eval marimo edit --watch eval/{{ name }}.py
