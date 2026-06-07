#!/usr/bin/env bash
set -euo pipefail

cd /t2ieval-dev/T2IEval-test

mkdir -p logs

SPLITS=(
  "C.MI"
  "C.MA"
  "C.MR"
  "C.TR"
  "R.LR"
  "R.BR"
  "R.HR"
  "R.PR"
  "R.GR"
  "R.AR"
  "R.CR"
  "R.RR"
)

for SPLIT in "${SPLITS[@]}"; do
  SAFE_SPLIT="${SPLIT//./_}"

  INPUT_DIR="results_t2i_corebench_${SAFE_SPLIT}_full"
  OUTPUT_DIR="results_t2i_corebench_qwen_${SAFE_SPLIT}_sample5"
  LOG_PATH="logs/qwen_eval_${SAFE_SPLIT}_sample5.log"

  echo "===== Qwen-VL evaluating split ${SPLIT}, sample5 ====="
  echo "INPUT : ${INPUT_DIR}"
  echo "OUTPUT: ${OUTPUT_DIR}"
  echo "LOG   : ${LOG_PATH}"

  uv run python scripts/qwen_eval_t2i_corebench_split.py \
    --split "${SPLIT}" \
    --input_dir "${INPUT_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --max_samples 5 \
    2>&1 | tee "${LOG_PATH}"

  echo "===== Finished ${SPLIT} ====="
  echo
done
