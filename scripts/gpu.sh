#!/usr/bin/env bash
# SSH/rsync to the GPU server. Host and credentials come from .env
# (GPU_HOST, GPU_USER, GPU_PASSWORD, optional GPU_PORT).
#   scripts/gpu.sh ssh sinfo
#   scripts/gpu.sh rsync -avz run_cuda.cu REMOTE:~/llama2.c/
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REMOTE_LABEL=gpu \
REMOTE_HOST_VAR=GPU_HOST \
REMOTE_USER_VAR=GPU_USER \
REMOTE_PASSWORD_VAR=GPU_PASSWORD \
REMOTE_PORT_VAR=GPU_PORT \
REMOTE_WRAPPER="scripts/$(basename "${BASH_SOURCE[0]}")" \
  exec "$script_dir/remote.sh" "$@"
