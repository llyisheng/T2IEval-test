import json
from pathlib import Path

splits = [
    "C.MI", "C.MA", "C.MR", "C.TR",
    "R.LR", "R.BR", "R.HR", "R.PR",
    "R.GR", "R.AR", "R.CR", "R.RR",
]

rows = []
scores = []

for split in splits:
    safe = split.replace(".", "_")
    path = Path(f"results_t2i_corebench_qwen_{safe}_sample5/summary.json")

    if not path.exists():
        rows.append({
            "split": split,
            "status": "missing",
            "summary_file": str(path),
        })
        continue

    data = json.loads(path.read_text())
    score = data.get("mean_score")
    if score is not None:
        scores.append(float(score))

    rows.append({
        "split": split,
        "status": "ok",
        "mean_score": score,
        "num_samples": data.get("num_samples"),
        "num_questions": data.get("num_questions"),
        "scorer": data.get("scorer"),
        "summary_file": str(path),
    })

summary = {
    "benchmark": "t2i_corebench",
    "model": "stabilityai/stable-diffusion-xl-base-1.0",
    "scorer": "Qwen2.5-VL-7B-Instruct",
    "scope": "12 official splits, 5 generated images sampled per split",
    "num_finished_splits": len(scores),
    "mean_score_across_finished_splits": sum(scores) / len(scores) if scores else None,
    "note": (
        "This is a Qwen-VL local MLLM re-evaluation on sampled generated images. "
        "It is closer to the official MLLM-based evaluation than BLIP-VQA, "
        "but it is still an efficiency-oriented sampled version, not the full official evaluation."
    ),
    "splits": rows,
}

out_dir = Path("results_t2i_corebench_qwen_sample5_summary")
out_dir.mkdir(exist_ok=True)
(out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

print(json.dumps(summary, indent=2, ensure_ascii=False))
