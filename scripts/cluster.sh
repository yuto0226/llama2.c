#!/usr/bin/env bash
# SSH/rsync to the CPU cluster. Host and credentials come from .env
# (CLUSTER_HOST, CLUSTER_USER, CULSTER_PASSWORD, optional CLUSTER_PORT).
#   scripts/cluster.sh ssh squeue --me
#   scripts/cluster.sh rsync -avz run_pool.c REMOTE:~/llama2.c/
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REMOTE_LABEL=cluster \
REMOTE_HOST_VAR=CLUSTER_HOST \
REMOTE_USER_VAR=CLUSTER_USER \
REMOTE_PASSWORD_VAR=CULSTER_PASSWORD \
REMOTE_PORT_VAR=CLUSTER_PORT \
REMOTE_WRAPPER="scripts/$(basename "${BASH_SOURCE[0]}")" \
  exec "$script_dir/remote.sh" "$@"
