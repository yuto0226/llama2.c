#!/usr/bin/env bash
# Data parallel scaling across nodes. Build on the compute node: -march=native
# on the login node emits code whose first MPI collective deadlocks on the
# allocated ones. Launch with
#   srun --nodes=N --ntasks=N --cpus-per-task=8 bash bench/mpi.sh <model> [tokens] [batch]
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH=/opt/nova/openmpi/5.0.10/bin:$PATH
export LD_LIBRARY_PATH=/opt/nova/openmpi/5.0.10/lib:${LD_LIBRARY_PATH:-}
if [ "${SLURM_PROCID:-0}" -eq 0 ]; then
  mpicc -Ofast -march=native -pthread -DUSE_MPI -o run_mpi_node run.c -lm || exit 1
fi
sleep 15                                    # let rank 0 finish the build
for r in 1 2 3; do
  ./run_mpi_node "$1" -t 0 -n "${2:-64}" -s 42 -b "${3:-32}" 2>&1 >/dev/null \
    | grep -E "aggregate" || true            # only rank 0 prints; grep must not fail the rank
done
