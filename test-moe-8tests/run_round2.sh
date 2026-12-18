#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "${ASCEND_HOME_PATH:-}" ]] || [[ ! -x "${ASCEND_HOME_PATH}/bin/bisheng" ]]; then
  for cand in \
    /usr/local/Ascend/ascend-toolkit/set_env.sh \
    /usr/local/Ascend/cann-9.3.0/set_env.sh \
    /usr/local/Ascend/cann-9.3.0-beta.1/set_env.sh \
    /usr/local/Ascend/cann/set_env.sh; do
    if [[ -f "${cand}" ]]; then
      set +u
      source "${cand}"
      set -u
      break
    fi
  done
fi

export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-data0.172}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-data0.172}"
export TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-data0.172}"

if [[ -z "${HCCL_IF_IP:-}" ]]; then
  LOCAL_IF_IP="$(python3 - "${HCCL_SOCKET_IFNAME}" <<'PY'
import fcntl, socket, struct, sys
ifname = sys.argv[1].encode("utf-8")
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    ip = socket.inet_ntoa(fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", ifname[:15]))[20:24])
    print(ip)
except Exception:
    h = socket.gethostname()
    if h.startswith("rack09os") and h[8:].isdigit():
        idx = int(h[8:])
        if 1 <= idx <= 8:
            print(f"172.27.9.{100 + idx}")
PY
)"
  if [[ -n "${LOCAL_IF_IP}" ]]; then
    export HCCL_IF_IP="${LOCAL_IF_IP}"
  fi
fi

if [[ -z "${NODE_RANK:-}" ]] && [[ -n "${HCCL_IF_IP:-}" ]]; then
  LAST_OCTET="${HCCL_IF_IP##*.}"
  if [[ "${LAST_OCTET}" -ge 101 && "${LAST_OCTET}" -le 108 ]]; then
    NODE_RANK="$((LAST_OCTET - 101))"
  fi
fi

export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-0}"
export PYTHONUNBUFFERED=1
export TORCH_CPP_LOG_LEVEL="${TORCH_CPP_LOG_LEVEL:-ERROR}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-/tmp/tl_round2_opt_cache}"
mkdir -p "${TILELANG_CACHE_DIR}"

NNODES="${NNODES:-8}"
LOCAL_WORLD_SIZE="${LOCAL_WORLD_SIZE:-8}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-172.27.9.101}"
MASTER_PORT="${MASTER_PORT:-29885}"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/out}"
mkdir -p "${OUT_DIR}"

if [[ "${1:-}" == "--dry-run" ]]; then
  echo "DRY_RUN: host=$(hostname) node_rank=${NODE_RANK}/${NNODES} ip=${HCCL_IF_IP:-<unset>} master=${MASTER_ADDR}:${MASTER_PORT}"
  exit 0
fi

LOG_FILE="${OUT_DIR}/node${NODE_RANK}.log"
echo "=== [EP64 Round-2 8-WAY RUN] node_rank=${NODE_RANK}/${NNODES} ip=${HCCL_IF_IP:-auto} master=${MASTER_ADDR}:${MASTER_PORT} host=$(hostname) ==="
python3 -u "${SCRIPT_DIR}/bench_round2.py" \
  --node-rank "${NODE_RANK}" \
  --num-nodes "${NNODES}" \
  --local-world-size "${LOCAL_WORLD_SIZE}" \
  --master-addr "${MASTER_ADDR}" \
  --master-port "${MASTER_PORT}" \
  --out-dir "${OUT_DIR}" \
  "$@" 2>&1 | tee "${LOG_FILE}"
