from functools import partial
from typing import Any

import open_clip
import torch
from pydantic import Field

from ...core.registry import register_evaluator
from ...core.schema import GenerationConfig, GenerationResult
from .. import aggregator, processor
from ..aggregator import Reduction
from ..loader import load_hf_records
from ..simple_evaluator import SimpleEvalConfig, SimpleEvaluator


class EllaConfig(SimpleEvalConfig):
    """Configuration for ELLA evaluator."""

    dataset_name: str = "Vertsineu/ella"
    split: str = "validation"
    seed: int = 1001
    num_samples: int | None = None

    # scorer options:
    # clip: lightweight OpenCLIP cosine score
    # vqa: DPG-style local VQA scorer, closer to ELLA/DPG-Bench question-answer evaluation
    scorer: str = "clip"

    # OpenCLIP scorer settings
    clip_model_name: str = "ViT-B-32"
    clip_pretrained: str = "openai"

    # VQA scorer settings
    vqa_model_id: str = "Salesforce/blip-vqa-base"
    vqa_local_files_only: bool = False

    generation_config: "EllaGenerationConfig" = Field(
        default_factory=lambda: EllaGenerationConfig()
    )


class EllaGenerationConfig(GenerationConfig):
    """Default generation config template for ELLA runs."""

    steps: int = 50
    guidance_scale: float = 12.0
    negative_prompt: str | None = None
    width: int | None = 512
    height: int | None = 512
    num_images_per_prompt: int = 4


def _first_existing(row: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return default


def _to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            return str(value)
    return str(value)


def _normalize_answer(text: Any) -> str:
    text = str(text).strip().lower()
    for ch in [".", ",", "!", "?", ";", ":", "\"", "'"]:
        text = text.replace(ch, "")
    text = " ".join(text.split())
    if text in {"yeah", "yep", "true", "correct", "right"}:
        return "yes"
    if text in {"nope", "false", "incorrect", "wrong"}:
        return "no"
    return text


def _parse_qa_pairs(raw: dict[str, Any]) -> list[dict[str, str]]:
    """
    Parse possible question-answer annotations from ELLA/DPG-style rows.

    This function is intentionally tolerant because benchmark mirrors may store
    QA annotations under different column names.
    """

    candidates = [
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

    pairs: list[dict[str, str]] = []

    if isinstance(qa_obj, str):
        # Try JSON-like string first.
        try:
            import json

            qa_obj = json.loads(qa_obj)
        except Exception:
            qa_obj = None

    if isinstance(qa_obj, dict):
        # Case 1: {"question": "...", "answer": "..."}
        if "question" in qa_obj:
            pairs.append(
                {
                    "question": str(qa_obj.get("question")),
                    "answer": str(qa_obj.get("answer", "yes")),
                }
            )
        else:
            # Case 2: {"q1": "a1", "q2": "a2"}
            for q, a in qa_obj.items():
                if isinstance(a, dict):
                    question = a.get("question", q)
                    answer = a.get("answer", a.get("label", "yes"))
                else:
                    question = q
                    answer = a
                pairs.append({"question": str(question), "answer": str(answer)})

    if isinstance(qa_obj, list):
        for item in qa_obj:
            if isinstance(item, dict):
                question = _first_existing(
                    item,
                    ["question", "query", "q", "prompt"],
                    default=None,
                )
                answer = _first_existing(
                    item,
                    ["answer", "label", "a", "target"],
                    default="yes",
                )
                if question is not None:
                    pairs.append({"question": str(question), "answer": str(answer)})
            elif isinstance(item, (list, tuple)) and len(item) >= 1:
                question = str(item[0])
                answer = str(item[1]) if len(item) > 1 else "yes"
                pairs.append({"question": question, "answer": answer})

    # Fallback: independent question / answer columns
    question = _first_existing(raw, ["question", "query", "q"], default=None)
    answer = _first_existing(raw, ["answer", "label", "a", "target"], default=None)
    if question is not None:
        pairs.append({"question": str(question), "answer": str(answer or "yes")})

    # Deduplicate
    clean: list[dict[str, str]] = []
    seen: set[str] = set()
    for p in pairs:
        q = p["question"].strip()
        a = p["answer"].strip()
        if not q or q in seen:
            continue
        seen.add(q)
        clean.append({"question": q, "answer": a})

    return clean


def _fallback_prompt_questions(prompt: str) -> list[dict[str, str]]:
    """
    Fallback when the dataset row does not provide DPG/DSG QA annotations.

    It creates coarse yes/no questions from sentence-level clauses. This is not
    official DPG annotation, but it is closer to QA-style evaluation than a
    global CLIP cosine score.
    """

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
        }
        for chunk in final_chunks
    ]


def _ella_row_to_eval_items(
    row: dict[str, Any],
    config: GenerationConfig,
) -> list[tuple[GenerationConfig, dict[str, Any]]]:
    prompt = _first_existing(row, ["prompt", "text", "caption", "instruction"])
    if prompt is None:
        raise KeyError(
            f"ELLA row has no prompt-like column. Available columns: {list(row.keys())}"
        )

    prompt = str(prompt)
    config.prompt = prompt

    category = _first_existing(
        row,
        ["category", "type", "skill", "dimension", "tag", "source"],
        default="all",
    )

    qa_pairs = _parse_qa_pairs(row)
    if not qa_pairs:
        qa_pairs = _fallback_prompt_questions(prompt)

    metadata = {
        "benchmark": "ella",
        "prompt": prompt,
        "category": str(category) if category is not None else "all",
        "qa_pairs": qa_pairs,
        "qa_source": "dataset" if _parse_qa_pairs(row) else "fallback_prompt_chunks",
        "raw": _to_jsonable(row),
    }

    return [(config, metadata)]


class EllaClipPostprocessor:
    """OpenCLIP cosine scorer."""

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

    def _load_model(self):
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

    def _unload_model(self):
        self.model = None
        self.preprocess = None
        self.tokenizer = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def __call__(
        self,
        eval_results: list[tuple[GenerationResult, dict[str, Any]]],
    ) -> list[tuple[GenerationResult, dict[str, Any]]]:
        self._load_model()
        assert self.model is not None
        assert self.preprocess is not None
        assert self.tokenizer is not None

        result: list[tuple[GenerationResult, dict[str, Any]]] = []

        for gen_result, metadata in eval_results:
            prompt = metadata["prompt"]

            text = self.tokenizer([prompt]).to(self.device)
            text_features = self.model.encode_text(text)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            per_image_scores: list[float] = []
            for image in gen_result.images:
                image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
                image_features = self.model.encode_image(image_tensor)
                image_features = image_features / image_features.norm(
                    dim=-1, keepdim=True
                )
                cosine_score = (image_features @ text_features.T).item()
                per_image_scores.append(float(cosine_score))

            alignment_score = (
                float(sum(per_image_scores) / len(per_image_scores))
                if per_image_scores
                else 0.0
            )

            metadata["num_images"] = len(per_image_scores)
            metadata["per_image_alignment_score"] = per_image_scores
            metadata["alignment_score"] = alignment_score
            metadata["score"] = alignment_score
            metadata["scorer"] = {
                "name": "open_clip_cosine",
                "clip_model_name": self.clip_model_name,
                "clip_pretrained": self.clip_pretrained,
            }

            result.append((gen_result, metadata))

        self._unload_model()
        return result


class EllaVQAPostprocessor:
    """
    DPG-style local VQA scorer.

    It evaluates generated images with question-answer pairs. If the dataset
    provides DPG/DSG-style QA annotations, they are used directly. Otherwise,
    fallback yes/no questions are derived from prompt clauses.
    """

    def __init__(
        self,
        device: str | torch.device,
        vqa_model_id: str = "Salesforce/blip-vqa-base",
        vqa_local_files_only: bool = False,
    ):
        self.device = torch.device(device)
        self.vqa_model_id = vqa_model_id
        self.vqa_local_files_only = vqa_local_files_only
        self.processor = None
        self.model = None

    def _load_model(self):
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

    def _unload_model(self):
        self.processor = None
        self.model = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _answer(self, image: Any, question: str) -> str:
        assert self.processor is not None
        assert self.model is not None

        inputs = self.processor(image, question, return_tensors="pt").to(self.device)
        output = self.model.generate(**inputs, max_new_tokens=10)
        answer = self.processor.decode(output[0], skip_special_tokens=True)
        return answer.strip()

    def _is_correct(self, pred: str, target: str) -> bool:
        pred_n = _normalize_answer(pred)
        target_n = _normalize_answer(target)

        if target_n in {"yes", "no"}:
            return pred_n == target_n

        if pred_n == target_n:
            return True

        # Allow simple containment for non-binary answers.
        if target_n and (target_n in pred_n or pred_n in target_n):
            return True

        return False

    @torch.no_grad()
    def __call__(
        self,
        eval_results: list[tuple[GenerationResult, dict[str, Any]]],
    ) -> list[tuple[GenerationResult, dict[str, Any]]]:
        self._load_model()

        result: list[tuple[GenerationResult, dict[str, Any]]] = []

        for gen_result, metadata in eval_results:
            qa_pairs: list[dict[str, str]] = metadata.get("qa_pairs", [])

            per_image_scores: list[float] = []
            per_image_details: list[list[dict[str, Any]]] = []

            for image in gen_result.images:
                details: list[dict[str, Any]] = []
                correct_count = 0

                for qa in qa_pairs:
                    question = qa["question"]
                    target = qa.get("answer", "yes")
                    pred = self._answer(image, question)
                    correct = self._is_correct(pred, target)
                    correct_count += int(correct)

                    details.append(
                        {
                            "question": question,
                            "target_answer": target,
                            "pred_answer": pred,
                            "correct": bool(correct),
                        }
                    )

                image_score = (
                    float(correct_count / len(qa_pairs)) if len(qa_pairs) > 0 else 0.0
                )
                per_image_scores.append(image_score)
                per_image_details.append(details)

            dpg_score = (
                float(sum(per_image_scores) / len(per_image_scores))
                if per_image_scores
                else 0.0
            )

            metadata["num_images"] = len(per_image_scores)
            metadata["num_questions"] = len(qa_pairs)
            metadata["per_image_vqa_score"] = per_image_scores
            metadata["vqa_details"] = per_image_details
            metadata["alignment_score"] = dpg_score
            metadata["score"] = dpg_score
            metadata["scorer"] = {
                "name": "dpg_style_local_vqa",
                "vqa_model_id": self.vqa_model_id,
                "qa_source": metadata.get("qa_source", "unknown"),
                "note": "Local DPG-style VQA scorer. Uses dataset QA annotations if available; otherwise uses prompt-clause fallback questions.",
            }

            result.append((gen_result, metadata))

        self._unload_model()
        return result


@register_evaluator("ella")
class EllaEvaluator(SimpleEvaluator):
    """
    Evaluator implementation for ELLA.

    It supports:
    - scorer=clip: OpenCLIP cosine proxy scorer
    - scorer=vqa: DPG-style local VQA scorer
    """

    def __init__(self, **kwargs):
        config = EllaConfig(**kwargs)

        config.loader = partial(
            load_hf_records,
            dataset_name=config.dataset_name,
            default_config=config.generation_config,
            row_to_eval_items=_ella_row_to_eval_items,
            split=config.split,
            seed=config.seed,
        )

        config.preprocessor = []
        if config.num_samples is not None:
            config.preprocessor.append(
                partial(
                    processor.sample,
                    seed=config.seed,
                    sample_size=config.num_samples,
                )
            )

        if config.accelerator is not None:
            device = config.accelerator.device
        else:
            device = config.device

        scorer = config.scorer.lower().strip()
        if scorer == "clip":
            config.postprocessor = [
                EllaClipPostprocessor(
                    device=device,
                    clip_model_name=config.clip_model_name,
                    clip_pretrained=config.clip_pretrained,
                )
            ]
        elif scorer in {"vqa", "dpg", "dpg_vqa"}:
            config.postprocessor = [
                EllaVQAPostprocessor(
                    device=device,
                    vqa_model_id=config.vqa_model_id,
                    vqa_local_files_only=config.vqa_local_files_only,
                )
            ]
        else:
            raise ValueError(
                f"Unsupported ELLA scorer '{config.scorer}'. Supported: clip, vqa."
            )

        config.aggregator = [
            partial(
                aggregator.aggregate_metric,
                value_key="alignment_score",
                output_key="category_scores",
                reduction=Reduction.MEAN,
                group_by="category",
            ),
            partial(
                aggregator.aggregate_metric,
                value_key="alignment_score",
                output_key="score",
                reduction=Reduction.MEAN,
            ),
        ]

        super().__init__(config)
