# Log helpers: log_info [*] / log_error [-] / log_warning [!] / log_success [+]
# / log_upload [<] / log_download [>] / log_debug [#] (needs DEBUG).
# Set NO_COLOR to disable colour; there is no tty detection, so cluster.sh and
# gpu.sh forward a locally-set NO_COLOR to the remote command.
if [[ -z "${NO_COLOR:-}" ]]; then
  _log_reset=$'\033[0m'
  _log_c_info=$'\033[36m'
  _log_c_error=$'\033[31m'
  _log_c_warning=$'\033[33m'
  _log_c_success=$'\033[32m'
  _log_c_upload=$'\033[34m'
  _log_c_download=$'\033[35m'
  _log_c_debug=$'\033[90m'
else
  _log_reset=""
  _log_c_info=""
  _log_c_error=""
  _log_c_warning=""
  _log_c_success=""
  _log_c_upload=""
  _log_c_download=""
  _log_c_debug=""
fi

log_info()     { printf '%s[*]%s %s\n' "$_log_c_info" "$_log_reset" "$*"; }
log_error()    { printf '%s[-]%s %s\n' "$_log_c_error" "$_log_reset" "$*" >&2; }
log_warning()  { printf '%s[!]%s %s\n' "$_log_c_warning" "$_log_reset" "$*" >&2; }
log_success()  { printf '%s[+]%s %s\n' "$_log_c_success" "$_log_reset" "$*"; }
log_upload()   { printf '%s[<]%s %s\n' "$_log_c_upload" "$_log_reset" "$*"; }
log_download() { printf '%s[>]%s %s\n' "$_log_c_download" "$_log_reset" "$*"; }
log_debug()    { [[ -n "${DEBUG:-}" ]] && printf '%s[#]%s %s\n' "$_log_c_debug" "$_log_reset" "$*" >&2; return 0; }
