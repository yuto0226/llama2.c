# Shared by every script in bench/. Source it first; it parses the common
# arguments, moves to the repo root, and defines med().
set -u
MODEL="${1:-stories110M.bin}"
N="${2:-64}"
REPS="${REPS:-5}"
SEED=42
cd "$(cd "$(dirname "${BASH_SOURCE[1]}")/.." && pwd)"

# Median tok/s over REPS runs of the given command. Reads the aggregate figure
# when the binary prints one, so B > 1 reports total throughput.
med() {
  local r v
  local -a xs=()
  for ((r = 0; r < REPS; r++)); do
    v=$("$@" 2>&1 | grep -oE '(aggregate|achieved) tok/s: [0-9.]*' | tail -1 | awk '{print $NF}')
    [ -n "$v" ] && xs+=("$v")
  done
  [ ${#xs[@]} -eq 0 ] && { printf "0"; return; }
  printf '%s\n' "${xs[@]}" | sort -g \
    | awk '{a[NR]=$0} END{printf "%.2f", (NR%2 ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2)}'
}

hdr() { echo "host=$(hostname) nproc=$(nproc) model=$MODEL tokens=$N reps=$REPS seed=$SEED"; }
