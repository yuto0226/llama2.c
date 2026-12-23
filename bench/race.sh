#!/usr/bin/env bash
# Side-by-side demo on two identical nodes, in one tmux window:
#   left : upstream llama2.c (OpenMP, 8 threads) serving USERS requests one after another
#   right: this run.c serving all USERS requests in one batch, viewed with bench/viewer.py
# Every request is the same prompt with its own sampling, STEPS tokens long.
# Run on the login node, from the project directory:
#   bash bench/race.sh            (USERS=32 STEPS=256 NODES=nova-c01,nova-c02)
# One Enter starts both sides; the panes stop listening to each other after that.
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
USERS=${USERS:-32}; STEPS=${STEPS:-256}; NODES=${NODES:-nova-c01,nova-c02}
PROMPT=${PROMPT:-Once upon a time}
L=${NODES%%,*}; R=${NODES##*,}
if ! command -v salloc >/dev/null; then   # on a laptop: sync and run on the cluster
  [ -x scripts/cluster.sh ] || { echo "[-] no salloc here and no scripts/cluster.sh: run this on nova"; exit 1; }
  echo "[*] no salloc here: syncing to nova"
  scripts/cluster.sh rsync -az run.c REMOTE:llama2-pp/ >/dev/null &&
  scripts/cluster.sh rsync -az bench/race.sh bench/viewer.py REMOTE:llama2-pp/bench/ >/dev/null || { echo "[-] sync failed"; exit 1; }
  exec scripts/cluster.sh ssh -tt "cd llama2-pp && stty cols $(tput cols) rows $(tput lines) && USERS=$USERS STEPS=$STEPS NODES=$NODES PROMPT='$PROMPT' bash bench/race.sh"
fi
if [ -z "${SLURM_JOB_ID:-}" ]; then
  echo "[*] requesting $NODES"
  exec salloc -N 2 -w "$NODES" --exclusive --time=00:10:00 bash "$0"
fi
D=demo-bin
mkdir -p $D
src() { if git rev-parse --git-dir >/dev/null 2>&1; then git show upstream/master:run.c; else cat bench/.src/up.c; fi; }
src > $D/up.c
echo "[*] building on $R"
srun -N1 -w "$R" bash -c "gcc -Ofast -march=native -fopenmp -o $D/up $D/up.c -lm && gcc -Ofast -march=native -pthread -o $D/run run.c -lm" || { echo "[-] build failed"; exit 1; }
echo "[+] built upstream and ours"
cat > $D/left.sh <<EOF
read -p "[*] press Enter to start " _
tmux -L race set-option -w synchronize-panes off >/dev/null 2>&1
clear
srun -N1 -w $L -u bash -c '
  t0=\$(date +%s%N); el() { echo \$(( (\$(date +%s%N) - t0) / 100000000 )) | sed "s/.\$/.&/;s/^\./0./"; }
  for k in \$(seq 1 $USERS); do
    printf "\n\033[36m[*] upstream: user %d / %d, %s s\033[0m\n" \$k $USERS \$(el)
    OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores $D/up stories110M.bin -t 1 -s \$k -n $STEPS -i "$PROMPT" 2>/dev/null
  done
  printf "\n\033[32m[+] upstream: %d users done in %s s\033[0m\n" $USERS \$(el)'
read -p "" _
EOF
cat > $D/right.sh <<EOF
read -p "[*] press Enter to start " _
srun -N1 -w $R --pty env POOL_THREADS=8 python3 bench/viewer.py $D/run stories110M.bin -b $USERS -n $STEPS -t 1 -s 1 -i "$PROMPT"
EOF
tmux -L race kill-session -t race 2>/dev/null
tmux -L race new-session -d -s race -x "$(tput cols)" -y "$(tput lines)" "bash $D/left.sh"
tmux -L race split-window -h -t race "bash $D/right.sh"
tmux -L race set-option -w -t race synchronize-panes on
tmux -L race set-option -t race status-left "[upstream: one user at a time | ours: $USERS users at once] "
tmux -L race set-option -t race status-left-length 80
tmux -L race attach -t race
