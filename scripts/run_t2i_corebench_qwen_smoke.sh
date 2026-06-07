#!/usr/bin/env bash
set -euo pipefail

cd /t2ieval-dev/T2IEval-test

# 自动判断 C.MI full 结果目录在哪
if [ -d "results_t2i_corebench_C_MI_full" ]; then
  INPUT_DIR="results_t2i_corebench_C_MI_full"
elif [ -d "results/results_t2i_corebench_C_MI_full" ]; then
  INPUT_DIR="results/results_t2i_corebench_C_MI_full"
else
  echo "[ERROR] Cannot find C.MI full input dir."
  echo "Expected one of:"
  echo "  results_t2i_corebench_C_MI_full"
  echo "  results/results_t2i_corebench_C_MI_full"
  exit 1
fi

uv run python scripts/qwen_eval_t2i_corebench_split.py \
  --split C.MI \
  --input_dir "$INPUT_DIR" \
  --output_dir results_t2i_corebench_qwen_smoke \
  --max_samples 2

echo
echo "Qwen smoke result:"
cat results_t2i_corebench_qwen_smoke/summary.json
