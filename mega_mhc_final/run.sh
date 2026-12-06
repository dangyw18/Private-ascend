#!/usr/bin/env bash
set -euo pipefail

# 可按目标服务器路径覆盖 PYTHON / TOKENS / HIDDEN / OUT_DIR
PYTHON="${PYTHON:-python3}"
TOKENS="${TOKENS:-4096}"
HIDDEN="${HIDDEN:-7168}"
OUT_DIR="${OUT_DIR:-./msprof_out}"

echo "============================================================"
echo " Step 1: 精度校验 (T=${TOKENS}, H=${HIDDEN})"
echo "============================================================"
"${PYTHON}" test.py --mode acc --tokens "${TOKENS}" --hidden "${HIDDEN}"

echo ""
echo "============================================================"
echo " Step 2: 独立冷 L2 Event 端到端性能测试 (T=${TOKENS}, H=${HIDDEN})"
echo "============================================================"
"${PYTHON}" test.py --mode prof --tokens "${TOKENS}" --hidden "${HIDDEN}" --warmup 3 --iters 7

echo ""
echo "============================================================"
echo " Step 3: msprof op 硬件采集 (T=${TOKENS}, H=${HIDDEN})"
echo "============================================================"
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"

msprof op \
  --output="${OUT_DIR}" \
  --aic-metrics=BasicInfo,Memory \
  --kernel-name="mhc_post_pre_norm_quant|tf32_hc_prenorm_gemm|mhc_shifted_mix_epilogue" \
  --launch-count=6 \
  --warm-up=1 \
  --replay-mode=kernel \
  "${PYTHON}" test.py --mode prof --tokens "${TOKENS}" --hidden "${HIDDEN}" --warmup 1 --iters 1

echo ""
echo "============================================================"
echo " Step 4: 解析 Task Duration、Memory_*.csv 流量与 BWU"
echo "============================================================"
"${PYTHON}" test.py --parse-msprof "${OUT_DIR}" --tokens "${TOKENS}" --hidden "${HIDDEN}"
