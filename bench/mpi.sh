#!/usr/bin/env bash
# One node against two, inside the same allocation so the ratio does not mix
# jobs. Build on the compute node: -march=native on the login node emits code
# whose first MPI collective deadlocks on the allocated ones. Launch with
#   srun --nodes=2 --ntasks=2 --cpus-per-task=8 --time=00:10:00 bash bench/mpi.sh
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH=/opt/nova/openmpi/5.0.10/bin:$PATH
export LD_LIBRARY_PATH=/opt/nova/openmpi/5.0.10/lib:${LD_LIBRARY_PATH:-}
M=${1:-stories110M.bin}; N=${2:-64}; B=${3:-32}
FLAG=.mpi_single_done.$SLURM_JOB_ID
if [ "${SLURM_PROCID:-0}" -eq 0 ]; then
  gcc -Ofast -march=native -pthread -o run_single run.c -lm || exit 1
  mpicc -Ofast -march=native -pthread -DUSE_MPI -o run_mpi_node run.c -lm || exit 1
  # rank 1 waits, so this node runs alone
  v=$(for r in 1 2 3 4 5; do POOL_THREADS=8 ./run_single $M -t 0 -n $N -s 42 -b $B 2>&1 \
        | grep -oE 'aggregate tok/s: [0-9.]*' | awk '{print $NF}'; done | sort -g | awk '{a[NR]=$0} END{print a[3]}')
  echo "single_node=$v"
  touch "$FLAG"
else
  while [ ! -f "$FLAG" ]; do sleep 1; done
fi
for r in 1 2 3 4 5; do
  POOL_THREADS=8 ./run_mpi_node $M -t 0 -n $N -s 42 -b $B 2>&1 >/dev/null | grep -E "aggregate" || true
done
[ "${SLURM_PROCID:-0}" -eq 0 ] && rm -f "$FLAG"
true
