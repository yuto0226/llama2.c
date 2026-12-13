#!/usr/bin/env bash
# SSH/rsync implementation shared by cluster.sh and gpu.sh. Call a wrapper, not
# this: the wrapper names the .env keys holding that machine's credentials.
# Subcommands: ssh [cmd...] | rsync <args...>  ("REMOTE:" stands in for user@host)
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"
env_file="$repo_root/.env"

# shellcheck disable=SC1091
source "$script_dir/log.sh"

: "${REMOTE_LABEL:?REMOTE_LABEL not set (called directly instead of via a wrapper?)}"
: "${REMOTE_HOST_VAR:?REMOTE_HOST_VAR not set}"
: "${REMOTE_USER_VAR:?REMOTE_USER_VAR not set}"
: "${REMOTE_PASSWORD_VAR:?REMOTE_PASSWORD_VAR not set}"
port_var="${REMOTE_PORT_VAR:-}"

required="$REMOTE_HOST_VAR, $REMOTE_USER_VAR, $REMOTE_PASSWORD_VAR"
if [[ ! -f "$env_file" ]]; then
  log_error "missing $env_file (needs $required)"
  exit 1
fi

set -a
# shellcheck disable=SC1090
source "$env_file"
set +a

for var in "$REMOTE_HOST_VAR" "$REMOTE_USER_VAR" "$REMOTE_PASSWORD_VAR"; do
  if [[ -z "${!var:-}" ]]; then
    log_error "$var not set in .env (needs $required)"
    exit 1
  fi
done

export SSHPASS="${!REMOTE_PASSWORD_VAR}"
remote="${!REMOTE_USER_VAR}@${!REMOTE_HOST_VAR}"
ssh_cmd=(ssh -o StrictHostKeyChecking=accept-new)
if [[ -n "$port_var" && -n "${!port_var:-}" ]]; then
  ssh_cmd+=(-p "${!port_var}")
fi

subcmd="${1:-}"
[[ $# -gt 0 ]] && shift

case "$subcmd" in
  ssh)
    log_info "connecting to $remote ($REMOTE_LABEL)"
    # ssh doesn't forward env vars; pass NO_COLOR explicitly
    if [[ -n "${NO_COLOR:-}" ]]; then
      exec sshpass -e "${ssh_cmd[@]}" "$remote" "NO_COLOR=$NO_COLOR" "$@"
    else
      exec sshpass -e "${ssh_cmd[@]}" "$remote" "$@"
    fi
    ;;
  rsync)
    args=()
    for a in "$@"; do
      args+=("${a//REMOTE:/$remote:}")
    done
    # rsync's last arg is the destination: REMOTE: there means upload
    if [[ "${args[-1]:-}" == *"$remote:"* ]]; then
      log_upload "rsync -> $remote ($REMOTE_LABEL)"
    else
      log_download "rsync <- $remote ($REMOTE_LABEL)"
    fi
    exec rsync -e "sshpass -e ${ssh_cmd[*]}" "${args[@]}"
    ;;
  *)
    log_error "usage: ${REMOTE_WRAPPER:-$(basename "$0")} {ssh|rsync} ..."
    exit 2
    ;;
esac
