import json
from pathlib import Path

splits = [
    "C.MI", "C.MA", "C.MR", "C.TR",
    "R.LR", "R.BR", "R.HR", "R.PR",
    "R.GR", "R.AR", "R.CR", "R.RR",
]

rows = []
all_scores = []

for split in splits:
    safe = split.replace(".", "_")
    path = Path(f"results_t2i_corebench_{safe}_full/results_t2i_corebench_diffusers.json")

    if not path.exists():
        rows.append({
            "split": split,
            "status": "missing",
            "score": None,
            "result_file": str(path),
        })
        continue

    data = json.loads(path.read_text())
    score = data.get("metrics", {}).get("score")
    metrics = data.get("metrics", {})
    eval_args = data.get("evaluation_config", {}).get("eval_args", {})

    if score is not None:
        all_scores.append(float(score))

    rows.append({
        "split": split,
        "status": "ok" if data.get("error") is None else "error",
        "score": score,
        "main_class_scores": metrics.get("main_class_scores"),
        "sub_class_scores": metrics.get("sub_class_scores"),
        "sample_dir": eval_args.get("sample_dir"),
        "result_file": str(path),
        "error": data.get("error"),
    })

summary = {
    "benchmark": "t2i_corebench",
    "model": "stabilityai/stable-diffusion-xl-base-1.0",
    "generation_config": {
        "steps": 20,
        "guidance_scale": 7.5,
        "seed": 42,
        "width": 1024,
        "height": 1024,
        "num_images_per_prompt": 1,
    },
    "scorer": "local BLIP-VQA",
    "scope": "12 official splits full evaluation",
    "note": (
        "This is a full-coverage local BLIP-VQA evaluation. "
        "It covers all 12 T2I-CoReBench splits, but it is not the official Gemini/Qwen MLLM evaluation."
    ),
    "mean_score_across_finished_splits": sum(all_scores) / len(all_scores) if all_scores else None,
    "num_finished_splits": len(all_scores),
    "splits": rows,
}

out_dir = Path("results_t2i_corebench_full_12splits_summary")
out_dir.mkdir(exist_ok=True)
(out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

print(json.dumps(summary, indent=2, ensure_ascii=False))
