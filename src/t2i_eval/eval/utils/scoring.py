"""Shared scoring utilities for ELLA and GenAI-Bench evaluators."""

from __future__ import annotations

import json
from typing import Any, Literal

import open_clip
import torch
from PIL import Image

ImageReduction = Literal["max", "mean"]


def first_existing(row: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return default


def to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            return str(value)
    return str(value)


def normalize_answer(text: Any) -> str:
    text = str(text).strip().lower()
    for ch in [".", ",", "!", "?", ";", ":", "\"", "'"]:
        text = text.replace(ch, "")
    text = " ".join(text.split())
    if text in {"yeah", "yep", "true", "correct", "right"}:
        return "yes"
    if text in {"nope", "false", "incorrect", "wrong"}:
        return "no"
    return text


def is_answer_correct(pred: str, target: str) -> bool:
    pred_n = normalize_answer(pred)
    target_n = normalize_answer(target)

    if target_n in {"yes", "no"}:
        return pred_n == target_n

    if pred_n == target_n:
        return True

    if target_n and (target_n in pred_n or pred_n in target_n):
        return True

    return False


def build_vqascore_question(prompt: str) -> str:
    """Official VQAScore-style question template."""
    return f"Does this figure show '{prompt}'?"


def aggregate_image_scores(
    scores: list[float],
    reduction: ImageReduction = "mean",
) -> float:
    if not scores:
        return 0.0
    if reduction == "max":
        return float(max(scores))
    return float(sum(scores) / len(scores))


def parse_qa_pairs(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Parse question-answer annotations from benchmark rows.

    Supports ELLA ``questions`` column and several DPG/DSG-style aliases.
    """

    candidates = [
        "questions",
        "qa_pairs",
        "qas",
        "qa",
        "question_answer_pairs",
        "questions_answers",
        "dpg_questions",
        "dsg_questions",
        "evaluation_questions",
    ]

    qa_obj = None
    for key in candidates:
        if key in raw and raw[key] is not None:
            qa_obj = raw[key]
            break

    pairs: list[dict[str, Any]] = []

    if isinstance(qa_obj, str):
        try:
            qa_obj = json.loads(qa_obj)
        except Exception:
            qa_obj = None

    if isinstance(qa_obj, dict):
        if "question" in qa_obj:
            pairs.append(_qa_item_from_dict(qa_obj))
        else:
            for q, a in qa_obj.items():
                if isinstance(a, dict):
                    item = dict(a)
                    item.setdefault("question", q)
                    pairs.append(_qa_item_from_dict(item))
                else:
                    pairs.append({"question": str(q), "answer": str(a)})

    if isinstance(qa_obj, list):
        for item in qa_obj:
            if isinstance(item, dict):
                question = first_existing(
                    item,
                    ["question", "query", "q", "prompt"],
                    default=None,
                )
                if question is None:
                    continue
                pairs.append(_qa_item_from_dict(item, question=str(question)))
            elif isinstance(item, (list, tuple)) and len(item) >= 1:
                question = str(item[0])
                answer = str(item[1]) if len(item) > 1 else "yes"
                pairs.append({"question": question, "answer": answer})

    question = first_existing(raw, ["question", "query", "q"], default=None)
    answer = first_existing(raw, ["answer", "label", "a", "target"], default=None)
    if question is not None:
        pairs.append({"question": str(question), "answer": str(answer or "yes")})

    clean: list[dict[str, Any]] = []
    seen: set[str] = set()
    for pair in pairs:
        q = str(pair["question"]).strip()
        if not q or q in seen:
            continue
        seen.add(q)
        clean.append(
            {
                "question": q,
                "answer": str(pair.get("answer", "yes")),
                "category_broad": pair.get("category_broad"),
                "category_detailed": pair.get("category_detailed"),
            }
        )

    return clean


def _qa_item_from_dict(item: dict[str, Any], question: str | None = None) -> dict[str, Any]:
    question = question or str(
        first_existing(item, ["question", "query", "q", "prompt"], default="")
    )
    answer = first_existing(item, ["answer", "label", "a", "target"], default="yes")
    return {
        "question": question,
        "answer": str(answer),
        "category_broad": item.get("category_broad"),
        "category_detailed": item.get("category_detailed"),
    }


def fallback_prompt_questions(prompt: str) -> list[dict[str, Any]]:
    """Fallback QA pairs when dataset rows do not provide annotations."""

    prompt = prompt.replace("\n", " ")
    chunks: list[str] = []
    for sep in [".", ";"]:
        tmp: list[str] = []
        for part in (chunks if chunks else [prompt]):
            tmp.extend(part.split(sep))
        chunks = tmp

    final_chunks: list[str] = []
    for chunk in chunks:
        for part in chunk.split(","):
            part = " ".join(part.split()).strip()
            if len(part) >= 12:
                final_chunks.append(part)

    final_chunks = final_chunks[:6]
    if not final_chunks:
        final_chunks = [prompt[:120]]

    return [
        {
            "question": f"Does the image show this detail: {chunk}?",
            "answer": "yes",
            "category_broad": "fallback",
            "category_detailed": None,
        }
        for chunk in final_chunks
    ]


class OpenCLIPScorer:
    """OpenCLIP cosine similarity scorer."""

    def __init__(
        self,
        device: str | torch.device,
        clip_model_name: str = "ViT-B-32",
        clip_pretrained: str = "openai",
    ):
        self.device = torch.device(device)
        self.clip_model_name = clip_model_name
        self.clip_pretrained = clip_pretrained
        self.model = None
        self.preprocess = None
        self.tokenizer = None

    def _load_model(self) -> None:
        if self.model is not None:
            return
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.clip_model_name,
            pretrained=self.clip_pretrained,
            device=self.device,
        )
        model.eval()
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(self.clip_model_name)

    def _unload_model(self) -> None:
        self.model = None
        self.preprocess = None
        self.tokenizer = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def score_prompt_images(self, prompt: str, images: list[Image.Image]) -> list[float]:
        self._load_model()
        assert self.model is not None
        assert self.preprocess is not None
        assert self.tokenizer is not None

        text = self.tokenizer([prompt]).to(self.device)
        text_features = self.model.encode_text(text)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        scores: list[float] = []
        for image in images:
            image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
            image_features = self.model.encode_image(image_tensor)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            scores.append(float((image_features @ text_features.T).item()))

        self._unload_model()
        return scores


class BlipVQAScorer:
    """Local BLIP-VQA scorer with optional batching."""

    def __init__(
        self,
        device: str | torch.device,
        vqa_model_id: str = "Salesforce/blip-vqa-base",
        vqa_local_files_only: bool = False,
        score_batch_size: int = 8,
    ):
        self.device = torch.device(device)
        self.vqa_model_id = vqa_model_id
        self.vqa_local_files_only = vqa_local_files_only
        self.score_batch_size = max(1, score_batch_size)
        self.processor = None
        self.model = None

    def _load_model(self) -> None:
        if self.model is not None:
            return

        from transformers import BlipForQuestionAnswering, BlipProcessor

        self.processor = BlipProcessor.from_pretrained(
            self.vqa_model_id,
            local_files_only=self.vqa_local_files_only,
        )
        self.model = BlipForQuestionAnswering.from_pretrained(
            self.vqa_model_id,
            local_files_only=self.vqa_local_files_only,
        ).to(self.device)
        self.model.eval()

    def _unload_model(self) -> None:
        self.processor = None
        self.model = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def answer(self, image: Image.Image, question: str) -> str:
        self._load_model()
        assert self.processor is not None
        assert self.model is not None

        inputs = self.processor(image, question, return_tensors="pt").to(self.device)
        output = self.model.generate(**inputs, max_new_tokens=10)
        return self.processor.decode(output[0], skip_special_tokens=True).strip()

    @torch.no_grad()
    def score_binary(
        self,
        image: Image.Image,
        question: str,
        target_answer: str = "yes",
    ) -> float:
        pred = self.answer(image, question)
        return 1.0 if is_answer_correct(pred, target_answer) else 0.0

    @torch.no_grad()
    def score_qa_pairs_on_images(
        self,
        images: list[Image.Image],
        qa_pairs: list[dict[str, Any]],
        image_reduction: ImageReduction = "max",
    ) -> tuple[float, list[dict[str, Any]], list[float]]:
        """
        Score QA pairs on multiple images.

        DPG-style: for each question, take max/mean over images, then average questions.
        """

        if not qa_pairs:
            return 0.0, [], []

        per_image_scores: list[float] = []
        per_image_details: list[list[dict[str, Any]]] = []

        for image in images:
            details: list[dict[str, Any]] = []
            correct_count = 0
            for qa in qa_pairs:
                question = str(qa["question"])
                target = str(qa.get("answer", "yes"))
                pred = self.answer(image, question)
                correct = is_answer_correct(pred, target)
                correct_count += int(correct)
                details.append(
                    {
                        "question": question,
                        "target_answer": target,
                        "pred_answer": pred,
                        "correct": bool(correct),
                        "category_broad": qa.get("category_broad"),
                        "category_detailed": qa.get("category_detailed"),
                    }
                )
            image_score = float(correct_count / len(qa_pairs))
            per_image_scores.append(image_score)
            per_image_details.append(details)

        per_question_scores: list[dict[str, Any]] = []
        for qi, qa in enumerate(qa_pairs):
            q_scores = [
                1.0 if detail[qi]["correct"] else 0.0 for detail in per_image_details
            ]
            per_question_scores.append(
                {
                    "question": qa["question"],
                    "score": aggregate_image_scores(q_scores, image_reduction),
                    "category_broad": qa.get("category_broad") or "all",
                    "category_detailed": qa.get("category_detailed"),
                }
            )

        prompt_score = (
            float(sum(item["score"] for item in per_question_scores) / len(qa_pairs))
            if qa_pairs
            else 0.0
        )
        return prompt_score, per_question_scores, per_image_scores

    @torch.no_grad()
    def score_prompt_images(
        self,
        prompt: str,
        images: list[Image.Image],
        question: str | None = None,
        target_answer: str = "yes",
        image_reduction: ImageReduction = "mean",
    ) -> tuple[float, list[float], list[dict[str, Any]]]:
        """VQAScore-style single-question scoring for GenAI-Bench."""

        vqa_question = question or build_vqascore_question(prompt)
        per_image_scores: list[float] = []
        per_image_details: list[dict[str, Any]] = []

        for image in images:
            pred = self.answer(image, vqa_question)
            correct = is_answer_correct(pred, target_answer)
            score = 1.0 if correct else 0.0
            per_image_scores.append(score)
            per_image_details.append(
                {
                    "question": vqa_question,
                    "target_answer": target_answer,
                    "pred_answer": pred,
                    "correct": bool(correct),
                    "score": score,
                }
            )

        final_score = aggregate_image_scores(per_image_scores, image_reduction)
        return final_score, per_image_scores, per_image_details
