from functools import partial
from typing import Any

from pydantic import Field

from ...core.registry import register_evaluator
from ...core.schema import GenerationConfig, GenerationResult
from .. import aggregator, processor
from ..aggregator import Reduction
from ..loader import load_hf_records
from ..local_loader import load_local_records
from ..simple_evaluator import SimpleEvalConfig, SimpleEvaluator
from ..utils.scoring import (
    BlipVQAScorer,
    OpenCLIPScorer,
    aggregate_image_scores,
    fallback_prompt_questions,
    first_existing,
    parse_qa_pairs,
    to_jsonable,
)


class EllaConfig(SimpleEvalConfig):
    """Configuration for ELLA evaluator."""

    dataset_name: str = "Vertsineu/ella"
    data_path: str | None = None
    split: str = "validation"
    seed: int = 1001
    num_samples: int | None = None

    # clip: OpenCLIP cosine proxy scorer
    # vqa: DPG-style local BLIP-VQA scorer (recommended, uses dataset questions)
    scorer: str = "vqa"

    clip_model_name: str = "ViT-B-32"
    clip_pretrained: str = "openai"

    vqa_model_id: str = "Salesforce/blip-vqa-base"
    vqa_local_files_only: bool = False
    score_batch_size: int = 8

    # DPG-style best-of-N aggregation across generated images
    image_score_reduction: str = "max"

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


def _ella_row_to_eval_items(
    row: dict[str, Any],
    config: GenerationConfig,
) -> list[tuple[GenerationConfig, dict[str, Any]]]:
    prompt = first_existing(row, ["prompt", "text", "caption", "instruction"])
    if prompt is None:
        raise KeyError(
            f"ELLA row has no prompt-like column. Available columns: {list(row.keys())}"
        )

    prompt = str(prompt)
    config.prompt = prompt

    category = first_existing(
        row,
        ["category", "type", "skill", "dimension", "tag", "source"],
        default="all",
    )

    qa_pairs = parse_qa_pairs(row)
    qa_source = "dataset"
    if not qa_pairs:
        qa_pairs = fallback_prompt_questions(prompt)
        qa_source = "fallback_prompt_chunks"

    metadata = {
        "benchmark": "ella",
        "item_id": first_existing(row, ["item_id", "id"], default=None),
        "prompt": prompt,
        "category": str(category) if category is not None else "all",
        "qa_pairs": qa_pairs,
        "qa_source": qa_source,
        "num_questions": len(qa_pairs),
        "raw": to_jsonable(row),
    }

    return [(config, metadata)]


class EllaClipPostprocessor:
    """OpenCLIP cosine scorer."""

    def __init__(
        self,
        device: str,
        clip_model_name: str = "ViT-B-32",
        clip_pretrained: str = "openai",
        image_score_reduction: str = "mean",
    ):
        self.scorer = OpenCLIPScorer(
            device=device,
            clip_model_name=clip_model_name,
            clip_pretrained=clip_pretrained,
        )
        self.image_score_reduction = image_score_reduction

    def __call__(
        self,
        eval_results: list[tuple[GenerationResult, dict[str, Any]]],
    ) -> list[tuple[GenerationResult, dict[str, Any]]]:
        result: list[tuple[GenerationResult, dict[str, Any]]] = []

        for gen_result, metadata in eval_results:
            prompt = metadata["prompt"]
            per_image_scores = self.scorer.score_prompt_images(prompt, gen_result.images)
            alignment_score = aggregate_image_scores(
                per_image_scores,
                self.image_score_reduction,  # type: ignore[arg-type]
            )

            metadata["num_images"] = len(per_image_scores)
            metadata["per_image_alignment_score"] = per_image_scores
            metadata["alignment_score"] = alignment_score
            metadata["score"] = alignment_score
            metadata["scorer"] = {
                "name": "open_clip_cosine",
                "clip_model_name": self.scorer.clip_model_name,
                "clip_pretrained": self.scorer.clip_pretrained,
                "image_score_reduction": self.image_score_reduction,
            }
            result.append((gen_result, metadata))

        return result


class EllaVQAPostprocessor:
    """DPG-style local VQA scorer using ELLA dataset question annotations."""

    def __init__(
        self,
        device: str,
        vqa_model_id: str = "Salesforce/blip-vqa-base",
        vqa_local_files_only: bool = False,
        score_batch_size: int = 8,
        image_score_reduction: str = "max",
    ):
        self.scorer = BlipVQAScorer(
            device=device,
            vqa_model_id=vqa_model_id,
            vqa_local_files_only=vqa_local_files_only,
            score_batch_size=score_batch_size,
        )
        self.image_score_reduction = image_score_reduction

    def __call__(
        self,
        eval_results: list[tuple[GenerationResult, dict[str, Any]]],
    ) -> list[tuple[GenerationResult, dict[str, Any]]]:
        result: list[tuple[GenerationResult, dict[str, Any]]] = []

        for gen_result, metadata in eval_results:
            qa_pairs: list[dict[str, Any]] = metadata.get("qa_pairs", [])

            prompt_score, question_scores, per_image_scores = (
                self.scorer.score_qa_pairs_on_images(
                    gen_result.images,
                    qa_pairs,
                    image_reduction=self.image_score_reduction,  # type: ignore[arg-type]
                )
            )

            metadata["num_images"] = len(per_image_scores)
            metadata["num_questions"] = len(qa_pairs)
            metadata["per_image_vqa_score"] = per_image_scores
            metadata["question_scores"] = question_scores
            metadata["alignment_score"] = prompt_score
            metadata["score"] = prompt_score
            metadata["scorer"] = {
                "name": "dpg_style_local_vqa",
                "vqa_model_id": self.scorer.vqa_model_id,
                "qa_source": metadata.get("qa_source", "unknown"),
                "image_score_reduction": self.image_score_reduction,
                "note": (
                    "Local DPG-style VQA scorer. Uses ELLA dataset `questions` when "
                    "available; otherwise falls back to prompt-clause questions."
                ),
            }
            result.append((gen_result, metadata))

        self.scorer._unload_model()
        return result


@register_evaluator("ella")
class EllaEvaluator(SimpleEvaluator):
    """
    Evaluator implementation for ELLA.

    Supports:
    - scorer=clip: OpenCLIP cosine proxy scorer
    - scorer=vqa: DPG-style local VQA scorer (default)
    """

    def __init__(self, **kwargs):
        config = EllaConfig(**kwargs)

        if config.data_path:
            config.loader = partial(
                load_local_records,
                data_path=config.data_path,
                default_config=config.generation_config,
                row_to_eval_items=_ella_row_to_eval_items,
                seed=config.seed,
            )
        else:
            config.loader = partial(
                load_hf_records,
                dataset_name=config.dataset_name,
                default_config=config.generation_config,
                row_to_eval_items=_ella_row_to_eval_items,
                split=config.split,
                seed=config.seed,
                deserialize_columns=["questions"],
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

        image_reduction = config.image_score_reduction.lower().strip()
        if image_reduction not in {"max", "mean"}:
            raise ValueError(
                f"Unsupported image_score_reduction '{config.image_score_reduction}'. "
                "Supported: max, mean."
            )

        scorer = config.scorer.lower().strip()
        if scorer == "clip":
            config.postprocessor = [
                EllaClipPostprocessor(
                    device=device,
                    clip_model_name=config.clip_model_name,
                    clip_pretrained=config.clip_pretrained,
                    image_score_reduction=image_reduction,
                )
            ]
        elif scorer in {"vqa", "dpg", "dpg_vqa"}:
            config.postprocessor = [
                EllaVQAPostprocessor(
                    device=device,
                    vqa_model_id=config.vqa_model_id,
                    vqa_local_files_only=config.vqa_local_files_only,
                    score_batch_size=config.score_batch_size,
                    image_score_reduction=image_reduction,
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
                aggregator.aggregate_metric_from_list,
                list_key="question_scores",
                value_key="score",
                output_key="skill_scores",
                reduction=Reduction.MEAN,
                group_by="category_broad",
            ),
            partial(
                aggregator.aggregate_metric,
                value_key="alignment_score",
                output_key="score",
                reduction=Reduction.MEAN,
            ),
        ]

        super().__init__(config)
