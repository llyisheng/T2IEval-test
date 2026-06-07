#!/usr/bin/env bash
set -euo pipefail

cd /t2ieval-dev/T2IEval-test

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

mkdir -p examples/t2i_corebench_full
mkdir -p logs

for SPLIT in "${SPLITS[@]}"; do
  SAFE_SPLIT="${SPLIT//./_}"
  YAML_PATH="examples/t2i_corebench_full/run_t2i_corebench_${SAFE_SPLIT}_full.yaml"
  OUT_DIR="results_t2i_corebench_${SAFE_SPLIT}_full"
  LOG_PATH="logs/t2i_corebench_${SAFE_SPLIT}_full.log"

  cat > "$YAML_PATH" <<YAML
model: diffusers
model_args:
  pretrained: stabilityai/stable-diffusion-xl-base-1.0
  dtype: float16
  disable_safety_checker: true

generation:
  steps: 20
  guidance_scale: 7.5
  seed: 42
  width: 1024
  height: 1024
  num_images_per_prompt: 1

evaluations:
  t2i_corebench:
    eval_args:
      split: ${SPLIT}
      seed: 1001
      scorer: vqa
      vqa_model_id: Salesforce/blip-vqa-base
      vqa_local_files_only: false
      sample_dir: ${OUT_DIR}/samples
YAML

  echo "===== Running T2I-CoReBench split ${SPLIT} ====="
  echo "YAML: $YAML_PATH"
  echo "OUT : $OUT_DIR"
  echo "LOG : $LOG_PATH"

  uv run t2i-eval -f "$YAML_PATH" -o "$OUT_DIR" 2>&1 | tee "$LOG_PATH"

  echo "===== Finished ${SPLIT} ====="
  echo
done
