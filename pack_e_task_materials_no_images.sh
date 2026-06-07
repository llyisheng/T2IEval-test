#!/usr/bin/env bash
set -e

cd /t2ieval-dev/T2IEval-test

OUT=/t2ieval-dev/t2ieval_e_task_materials_no_images.tar.gz

echo "[1/4] Removing old package if exists..."
rm -f "$OUT"

echo "[2/4] Creating no-image package for Task E..."

tar \
  --exclude='*/__pycache__' \
  --exclude='*/.ipynb_checkpoints' \
  --exclude='*.png' \
  --exclude='*.jpg' \
  --exclude='*.jpeg' \
  --exclude='*.webp' \
  --exclude='*.gif' \
  --exclude='*.bmp' \
  --exclude='*.tiff' \
  --exclude='*.log' \
  --exclude='results_ella_dpg_full/samples' \
  --exclude='results_genaibench_full/samples' \
  --exclude='results_ella_dpg_smoke/samples' \
  --exclude='results_genaibench_smoke/samples' \
  -czf "$OUT" \
  src/t2i_eval/core/schema.py \
  src/t2i_eval/core/registry.py \
  src/t2i_eval/core/evaluator.py \
  src/t2i_eval/cli/runner.py \
  src/t2i_eval/cli/main.py \
  src/t2i_eval/eval/__init__.py \
  src/t2i_eval/eval/simple_evaluator.py \
  src/t2i_eval/eval/loader.py \
  src/t2i_eval/eval/processor.py \
  src/t2i_eval/eval/postprocessor.py \
  src/t2i_eval/eval/aggregator.py \
  src/t2i_eval/eval/geneval \
  src/t2i_eval/eval/ella \
  src/t2i_eval/eval/genaibench \
  src/t2i_eval/model \
  examples/run_basic.yaml \
  examples/run_ella_dpg_full.yaml \
  examples/run_ella_dpg_smoke.yaml \
  examples/run_genaibench_full.yaml \
  examples/run_genaibench_smoke.yaml \
  results_basic \
  results_ella_dpg_full \
  results_ella_dpg_smoke \
  results_genaibench_full \
  results_genaibench_smoke \
  README.md \
  README_SUBMISSION.md \
  pyproject.toml \
  uv.lock \
  justfile \
  LICENSE

echo "[3/4] Package created:"
ls -lh "$OUT"

echo "[4/4] Checking whether images are included..."
if tar -tzf "$OUT" | grep -E '\.(png|jpg|jpeg|webp|gif|bmp|tiff)$' >/tmp/e_task_image_check.txt; then
  echo "[WARNING] Image files found in package:"
  cat /tmp/e_task_image_check.txt
  exit 1
else
  echo "[OK] No image files included."
fi

echo
echo "Package path:"
echo "$OUT"

echo
echo "Preview:"
tar -tzf "$OUT" | head -n 80
