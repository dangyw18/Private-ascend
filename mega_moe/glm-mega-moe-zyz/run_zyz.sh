#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -d "/home/dyw/tilelang" ]]; then
  export PYTHONPATH="/home/dyw/tilelang:${PYTHONPATH:-}"
fi

export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-data0.172}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-data0.172}"
export TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-data0.172}"
export HCCL_IF_IP="${HCCL_IF_IP:-${NODE_IP:-}}"
export MASTER_ADDR="${MASTER_ADDR:-172.27.9.101}"
export MASTER_PORT="${MASTER_PORT:-29861}"
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-/tmp/tl_zyz_cache}"
export OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/ep64_out}"

exec bash "${SCRIPT_DIR}/run_ep64_node.sh" "$@"
