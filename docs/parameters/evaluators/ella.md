# ELLA Parameters

ELLA measures alignment between long prompts and generated images using DPG-style question-answer evaluation. The evaluator is implemented in `src/t2i_eval/eval/ella/evaluator.py`.

## Evaluator args (`-E ella:key=value`)

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `dataset_name` | str | `Vertsineu/ella` | Hugging Face dataset hosting prompts and `questions`. |
| `data_path` | str \| null | `null` | Optional local `.json`/`.jsonl`/`.csv` file; overrides HF dataset. |
| `split` | str | `validation` | Dataset split. |
| `num_samples` | int \| null | `null` | Number of prompts to evaluate (after filtering). |
| `seed` | int | `1001` | Sampling RNG. |
| `scorer` | str | `vqa` | `vqa` (DPG-style BLIP-VQA) or `clip` (OpenCLIP cosine proxy). |
| `vqa_model_id` | str | `Salesforce/blip-vqa-base` | Local VQA model for `scorer=vqa`. |
| `vqa_local_files_only` | bool | `false` | Use only cached VQA weights. |
| `score_batch_size` | int | `8` | Reserved batch size knob for VQA scoring. |
| `image_score_reduction` | str | `max` | Aggregate multi-image scores with `max` (DPG best-of-N) or `mean`. |
| `clip_model_name` | str | `ViT-B-32` | OpenCLIP model when `scorer=clip`. |
| `clip_pretrained` | str | `openai` | OpenCLIP checkpoint when `scorer=clip`. |
| `device` | str | `cuda` | Evaluation device. |
| `sample_dir` | str \| null | `null` | If set, save generated samples for inspection. |

## Generation overrides

ELLA uses `EllaGenerationConfig` defaults:

| Key | Default | Notes |
| --- | --- | --- |
| `steps` | `50` | Diffusion steps. |
| `guidance_scale` | `12.0` | ELLA default guidance scale. |
| `width`, `height` | `512`, `512` | Default image size for ELLA. |
| `num_images_per_prompt` | `4` | Number of images generated per prompt. |
| `seed` | `null` | Optional generation seed; evaluator sampling seed is controlled by `-E seed`. |

## Sample commands

Minimal smoke test with DPG-style VQA scorer:

```bash
uv run t2i-eval \
  -m diffusers \
  -a pretrained=runwayml/stable-diffusion-v1-5 \
  -g steps=20,seed=42,width=512,height=512,num_images_per_prompt=4 \
  -e ella -E num_samples=4,scorer=vqa \
  -o results_ella
```

Config-file run:

```bash
uv run t2i-eval -f examples/run_ella_dpg_submit.yaml -o results_ella_dpg
```

## Result fields

Result JSON includes:

- `metrics.score`: overall mean alignment score
- `metrics.category_scores`: grouped by dataset category
- `metrics.skill_scores`: grouped by ELLA question `category_broad` (entity/relation/attribute/...)

Each sample uses the dataset `questions` column when available. If a row has no QA annotations, the evaluator falls back to coarse prompt-clause questions.
