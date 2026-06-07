import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info


def normalize_yes_no(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-zA-Z ]", " ", text)
    text = " ".join(text.split())

    if text.startswith("yes") or " yes " in f" {text} ":
        return "yes"
    if text.startswith("no") or " no " in f" {text} ":
        return "no"
    return text


def ask_qwen(model, processor, image_path: Path, question: str) -> str:
    prompt = (
        "You are an image evaluator for a text-to-image benchmark. "
        "Look at the image carefully. "
        "Answer the following question using only one word: yes or no.\n"
        f"Question: {question}"
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    return output_text.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, help="Example: C.MI")
    parser.add_argument("--input_dir", required=True, help="Example: results_t2i_corebench_C_MI_full")
    parser.add_argument("--output_dir", required=True, help="Example: results_t2i_corebench_qwen_C_MI")
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0, help="Start from this sample index for resume.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    sample_dir = input_dir / "samples"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_folders = sorted([p for p in sample_dir.iterdir() if p.is_dir()])
    if args.max_samples is not None:
        sample_folders = sample_folders[: args.max_samples]

    print(f"Split: {args.split}")
    print(f"Input sample_dir: {sample_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Num samples to evaluate: {len(sample_folders)}")
    print(f"Model: {args.model_id}")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(args.model_id)

    sample_results = []
    all_question_scores = []

    for idx, folder in enumerate(sample_folders):

        if idx < args.start_index:

            continue
        image_path = folder / "00.png"
        metadata_path = folder / "metadata.json"

        if not image_path.exists() or not metadata_path.exists():
            print(f"[SKIP] Missing image or metadata: {folder}")
            continue

        metadata = json.loads(metadata_path.read_text())
        checklist = metadata.get("checklist", [])

        question_results = []
        question_scores = []

        print(f"\n[{idx+1}/{len(sample_folders)}] {folder.name}, checklist={len(checklist)}")

        for q_idx, item in enumerate(checklist):
            question = item.get("question") if isinstance(item, dict) else None
            if not question:
                continue

            raw_answer = ask_qwen(model, processor, image_path, question)
            norm_answer = normalize_yes_no(raw_answer)
            correct = norm_answer == "yes"
            score = 1.0 if correct else 0.0

            question_scores.append(score)
            all_question_scores.append(score)

            question_results.append(
                {
                    "question_index": q_idx,
                    "question": question,
                    "target_answer": "yes",
                    "raw_answer": raw_answer,
                    "normalized_answer": norm_answer,
                    "correct": correct,
                    "score": score,
                }
            )

            print(f"  Q{q_idx}: {norm_answer} | {question[:80]}")

        sample_score = sum(question_scores) / len(question_scores) if question_scores else 0.0

        sample_results.append(
            {
                "sample_id": folder.name,
                "image_path": str(image_path),
                "metadata_path": str(metadata_path),
                "prompt": metadata.get("prompt"),
                "main_class": metadata.get("main_class"),
                "sub_class": metadata.get("sub_class"),
                "num_questions": len(question_scores),
                "sample_score": sample_score,
                "question_results": question_results,
            }
        )

        # 每个样本结束就落盘，避免中途中断后全丢
        (output_dir / "details.json").write_text(
            json.dumps(sample_results, indent=2, ensure_ascii=False)
        )

    mean_score = sum(all_question_scores) / len(all_question_scores) if all_question_scores else 0.0

    summary = {
        "benchmark": "t2i_corebench",
        "split": args.split,
        "input_dir": str(input_dir),
        "sample_dir": str(sample_dir),
        "model_id": args.model_id,
        "scorer": "Qwen2.5-VL-7B-Instruct",
        "num_samples": len(sample_results),
        "num_questions": len(all_question_scores),
        "mean_score": mean_score,
        "note": (
            "Qwen-VL local MLLM re-evaluation on generated images. "
            "This is closer to the official MLLM-based evaluation than BLIP-VQA, "
            "but it is still not exactly the official Gemini/Qwen script."
        ),
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )

    print("\nDONE")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
