# GenAI-Bench Parameters

GenAI-Bench evaluates text-image alignment with VQAScore-style local scoring. The evaluator is implemented in `src/t2i_eval/eval/genaibench/evaluator.py`.

## Evaluator args (`-E genaibench:key=value`)

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `dataset_name` | str | `Vertsineu/genaibench` | Hugging Face dataset path. |
| `data_path` | str \| null | `null` | Optional local `.json`/`.jsonl`/`.csv` file; overrides HF dataset. |
| `dataset_config_name` | str | `image_generation` | Dataset subset config. Aliases: `image_1600`, `image_527` → `image_generation`. |
| `split` | str | `test_v1` | Dataset split. |
| `num_samples` | int \| null | `null` | Limit number of prompts for quick tests/debugging. |
| `dedupe_prompts` | bool | `true` | Drop duplicate prompts before generation (useful for pairwise ranking splits). |
| `scorer` | str | `vqa` | `vqa` (VQAScore-style BLIP-VQA) or `clip` (OpenCLIP cosine proxy). |
| `score_batch_size` | int | `16` | Batch size knob for VQA scoring. |
| `seed` | int | `1001` | Evaluator-level seed used for sampling/shuffling. |
| `vqa_model_id` | str | `Salesforce/blip-vqa-base` | Local VQA model for `scorer=vqa`. |
| `vqa_local_files_only` | bool | `false` | Use only cached VQA weights. |
| `device` | str | `cuda` | Device used by evaluator/scoring stage. |
| `sample_dir` | str \| null | `null` | If set, save generated samples for inspection. |

## Per-eval generation overrides (`-G genaibench:key=value`)

Default template comes from `GenAIBenchGenerationConfig`.

| Key | Default | Notes |
| --- | --- | --- |
| `steps` | `50` | Diffusion steps. Lower values speed up smoke tests. |
| `guidance_scale` | `9.0` | CFG scale used by default for this benchmark. |
| `width`, `height` | `512`, `512` | Default image size; use `1024` for SDXL. |
| `seed` | `42` | Generation seed inside generation config. |
| `num_images_per_prompt` | `1` | Number of generated images per prompt. |
| `negative_prompt` | `null` | Optional prompt suppression string. |

## Sample commands

SD1.5 smoke test:

```bash
uv run t2i-eval \
  -m diffusers \
  -a pretrained=runwayml/stable-diffusion-v1-5 \
  -e genaibench -E dataset_config_name=image_generation,split=test_v1,num_samples=16 \
  -G steps=30,guidance_scale=9.0 \
  -o results_genaibench
```

SD 2.1 config-file run:

```bash
uv run t2i-eval -f examples/run_genaibench_sd21.yaml -o results_genaibench_sd21
```

SDXL config-file run:

```bash
uv run t2i-eval -f examples/run_genaibench_submit.yaml -o results_genaibench
```

## Scoring note

The default VQA scorer asks:

`Does this figure show '{prompt}'?`

This follows the official VQAScore question template. The local BLIP-VQA implementation uses binary yes/no matching as a lightweight proxy; it is not identical to CLIP-FlanT5 probability-based VQAScore.

## Result fields

Result JSON includes:

- `metrics.score`: overall mean alignment score
- `metrics.category_scores`: grouped by dataset `task`/category field
