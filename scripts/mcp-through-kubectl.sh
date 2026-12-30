#!/bin/sh
# belt's tools for an agent on this machine, when belt runs in a cluster and has no
# address outside it. Opens a private tunnel with kubectl, then starts the MCP server.
#
# An agent client starts this as a command. For Claude Code, from the repo:
#
#   claude mcp add belt -- /path/to/belt/scripts/mcp-through-kubectl.sh
#
# The token is read from a file, so it is never on a command line or in a config file:
#
#   BELT_TOKEN_FILE   default ~/.config/belt/token   (one line, the client's token)
#   BELT_NAMESPACE    default belt
#   BELT_LOCAL_PORT   default 8031
#
# Nothing may be printed to standard output here: the agent reads it as MCP.
set -eu

here=$(cd "$(dirname "$0")/.." && pwd)
namespace=${BELT_NAMESPACE:-belt}
port=${BELT_LOCAL_PORT:-8031}
token_file=${BELT_TOKEN_FILE:-$HOME/.config/belt/token}
url="http://127.0.0.1:$port"

if [ ! -r "$token_file" ]; then
  echo "No token at $token_file. Make one with 'python -m belt.clients add' where belt runs." >&2
  exit 1
fi

answers() { curl -s -o /dev/null --max-time 2 "$url/healthz"; }

tunnel=
if ! answers; then
  # The tunnel ends whenever belt restarts, so open it again until this script ends.
  (while :; do
     kubectl -n "$namespace" port-forward svc/belt "$port":8000 >/dev/null 2>&1 || true
     sleep 2
   done) &
  tunnel=$!
  # Ends the loop first, then the port-forward it leaves behind.
  trap 'kill "$tunnel" 2>/dev/null; pkill -f "port-forward svc/belt $port:8000" 2>/dev/null || true' EXIT INT TERM
  n=0
  until answers; do
    n=$((n + 1))
    if [ "$n" -gt 30 ]; then
      echo "belt did not answer through kubectl (namespace $namespace) within 30 seconds." >&2
      exit 1
    fi
    sleep 1
  done
fi

BELT_URL=$url BELT_TOKEN=$(cat "$token_file") uv run --quiet --project "$here" python -m belt.mcp_server
