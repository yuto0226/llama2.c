#!/usr/bin/env bash
# Thread-scaling sweep over the upstream baselines, median of REPS runs.
#   REPS=9 THREADS="1 2 4 8" bench/baseline.sh stories110M.bin 128
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${1:-stories110M.bin}"
N="${2:-64}"
REPS="${REPS:-5}"
SEED=42
cd "$ROOT"

NCPU=$(nproc)
THREADS="${THREADS:-$(awk -v n="$NCPU" 'BEGIN{
  for (t = 1; t <= n; t *= 2) printf "%d ", t
  if (t / 2 != n) printf "%d ", n
  printf "%d", 2 * n            # oversubscribed, to show negative scaling
}')}"

# median, min and max of REPS runs of "$1 $MODEL"
stats() {
  local bin="$1" v
  local -a xs=()
  for ((r = 0; r < REPS; r++)); do
    v=$("./$bin" "$MODEL" -t 0 -n "$N" -s "$SEED" 2>&1 \
        | grep -o 'achieved tok/s: [0-9.]*' | awk '{print $NF}')
    [ -n "$v" ] && xs+=("$v")
  done
  [ ${#xs[@]} -eq 0 ] && { echo "0 0 0"; return; }
  printf '%s\n' "${xs[@]}" | sort -g | awk '{a[NR]=$0}
    END{ printf "%.2f %.2f %.2f", (NR%2 ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2), a[1], a[NR] }'
}

row() {  # $1 label, $2 threads, $3.. stats
  printf "%-22s %8s %9.2f %9.2f %9.2f %8.2fx\n" "$1" "$2" "$3" "$4" "$5" \
    "$(awk -v a="$3" -v b="$BASE" 'BEGIN{print b ? a/b : 0}')"
}

echo "host=$(hostname) nproc=$NCPU model=$MODEL tokens=$N reps=$REPS seed=$SEED"
printf "%-22s %8s %9s %9s %9s %9s\n" config threads median min max speedup
BASE=0
read -r m lo hi <<<"$(stats run_O3)";    BASE="$m"; row "gcc -O3" 1 "$m" "$lo" "$hi"
read -r m lo hi <<<"$(stats run_Ofast)"; row "gcc -Ofast" 1 "$m" "$lo" "$hi"
for T in $THREADS; do
  export OMP_NUM_THREADS=$T
  read -r m lo hi <<<"$(stats run_omp)"; row "+ -fopenmp" "$T" "$m" "$lo" "$hi"
done
