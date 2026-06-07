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


class GenAIBenchConfig(SimpleEvalConfig):
    """Configuration for GenAI-Bench evaluator."""

    dataset_name: str = "Vertsineu/genaibench"
    # HuggingFace dataset config. Options include: image_generation, image_edition, video_generation.
    dataset_config_name: str = "image_generation"
    split: str = "validation"

    seed: int = 1001
    num_samples: int | None = None

    # scorer options:
    # vqa: VQAScore-style local BLIP-VQA scorer
    # clip: OpenCLIP cosine proxy scorer
    scorer: str = "vqa"

    # OpenCLIP scorer settings
    clip_model_name: str = "ViT-B-32"
    clip_pretrained: str = "openai"

    # VQA scorer settings
    vqa_model_id: str = "Salesforce/blip-vqa-base"
    vqa_local_files_only: bool = False

    generation_config: "GenAIBenchGenerationConfig" = Field(
        default_factory=lambda: GenAIBenchGenerationConfig()
    )


class GenAIBenchGenerationConfig(GenerationConfig):
    """Default generation config template for GenAI-Bench runs."""

    steps: int = 30
    guidance_scale: float = 7.5
    negative_prompt: str | None = None
    width: int | None = 512
    height: int | None = 512
    num_images_per_prompt: int = 1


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


def _build_vqa_question(prompt: str) -> str:
    return f"Does this image accurately depict the following description: {prompt}?"


def _genaibench_row_to_eval_items(
    row: dict[str, Any],
    config: GenerationConfig,
) -> list[tuple[GenerationConfig, dict[str, Any]]]:
    prompt = _first_existing(
        row,
        [
            "prompt",
            "text",
            "caption",
            "instruction",
            "description",
            "input",
        ],
    )
    if prompt is None:
        raise KeyError(
            f"GenAI-Bench row has no prompt-like column. Available columns: {list(row.keys())}"
        )

    prompt = str(prompt)
    config.prompt = prompt

    category = _first_existing(
        row,
        [
            "category",
            "skill",
            "task",
            "tag",
            "type",
            "capability",
            "dimension",
        ],
        default="all",
    )

    subcategory = _first_existing(
        row,
        [
            "subcategory",
            "sub_category",
            "subskill",
            "sub_task",
            "domain",
        ],
        default=None,
    )

    question = _first_existing(row, ["question", "query", "q"], default=None)
    answer = _first_existing(row, ["answer", "label", "target", "a"], default=None)

    if question is None:
        question = _build_vqa_question(prompt)
    if answer is None:
        answer = "yes"

    metadata = {
        "benchmark": "genaibench",
        "prompt": prompt,
        "category": str(category) if category is not None else "all",
        "subcategory": str(subcategory) if subcategory is not None else None,
        "vqa_question": str(question),
        "vqa_answer": str(answer),
        "raw": _to_jsonable(row),
    }

    return [(config, metadata)]


class GenAIBenchClipPostprocessor:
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
                score = (image_features @ text_features.T).item()
                per_image_scores.append(float(score))

            final_score = (
                float(sum(per_image_scores) / len(per_image_scores))
                if per_image_scores
                else 0.0
            )

            metadata["num_images"] = len(per_image_scores)
            metadata["per_image_alignment_score"] = per_image_scores
            metadata["alignment_score"] = final_score
            metadata["score"] = final_score
            metadata["scorer"] = {
                "name": "open_clip_cosine",
                "clip_model_name": self.clip_model_name,
                "clip_pretrained": self.clip_pretrained,
            }

            result.append((gen_result, metadata))

        self._unload_model()
        return result


class GenAIBenchVQAPostprocessor:
    """
    VQAScore-style local VQA scorer.

    For each image, it asks whether the image accurately depicts the prompt.
    The target answer is yes unless the dataset provides a specific answer.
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
            question = metadata["vqa_question"]
            target_answer = metadata.get("vqa_answer", "yes")

            per_image_scores: list[float] = []
            per_image_details: list[dict[str, Any]] = []

            for image in gen_result.images:
                pred_answer = self._answer(image, question)
                correct = self._is_correct(pred_answer, target_answer)
                score = 1.0 if correct else 0.0

                per_image_scores.append(score)
                per_image_details.append(
                    {
                        "question": question,
                        "target_answer": target_answer,
                        "pred_answer": pred_answer,
                        "correct": bool(correct),
                        "score": score,
                    }
                )

            final_score = (
                float(sum(per_image_scores) / len(per_image_scores))
                if per_image_scores
                else 0.0
            )

            metadata["num_images"] = len(per_image_scores)
            metadata["per_image_vqa_score"] = per_image_scores
            metadata["vqa_details"] = per_image_details
            metadata["alignment_score"] = final_score
            metadata["score"] = final_score
            metadata["scorer"] = {
                "name": "genaibench_vqascore_style_local_vqa",
                "vqa_model_id": self.vqa_model_id,
                "note": "Local VQA-style scorer for GenAI-Bench. It asks whether the generated image accurately depicts the prompt.",
            }

            result.append((gen_result, metadata))

        self._unload_model()
        return result


@register_evaluator("genaibench")
class GenAIBenchEvaluator(SimpleEvaluator):
    """
    Evaluator implementation for GenAI-Bench.

    Supports:
    - scorer=vqa: VQAScore-style local VQA scorer
    - scorer=clip: OpenCLIP cosine scorer
    """

    def __init__(self, **kwargs):
        config = GenAIBenchConfig(**kwargs)

        config.loader = partial(
            load_hf_records,
            dataset_name=config.dataset_name,
            dataset_config_name=config.dataset_config_name,
            default_config=config.generation_config,
            row_to_eval_items=_genaibench_row_to_eval_items,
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
                GenAIBenchClipPostprocessor(
                    device=device,
                    clip_model_name=config.clip_model_name,
                    clip_pretrained=config.clip_pretrained,
                )
            ]
        elif scorer in {"vqa", "vqascore"}:
            config.postprocessor = [
                GenAIBenchVQAPostprocessor(
                    device=device,
                    vqa_model_id=config.vqa_model_id,
                    vqa_local_files_only=config.vqa_local_files_only,
                )
            ]
        else:
            raise ValueError(
                f"Unsupported GenAI-Bench scorer '{config.scorer}'. Supported: vqa, clip."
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
