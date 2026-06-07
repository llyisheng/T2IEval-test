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
    build_vqascore_question,
    first_existing,
    to_jsonable,
)

# Docs mention image_1600/image_527; HF mirror exposes image_generation.
_DATASET_CONFIG_ALIASES: dict[str, str] = {
    "image_1600": "image_generation",
    "image_527": "image_generation",
}


class GenAIBenchConfig(SimpleEvalConfig):
    """Configuration for GenAI-Bench evaluator."""

    dataset_name: str = "Vertsineu/genaibench"
    data_path: str | None = None
    dataset_config_name: str = "image_generation"
    split: str = "test_v1"

    seed: int = 1001
    num_samples: int | None = None

    # Drop duplicate prompts in pairwise ranking splits before generation.
    dedupe_prompts: bool = True

    scorer: str = "vqa"

    clip_model_name: str = "ViT-B-32"
    clip_pretrained: str = "openai"

    vqa_model_id: str = "Salesforce/blip-vqa-base"
    vqa_local_files_only: bool = False
    score_batch_size: int = 16

    generation_config: "GenAIBenchGenerationConfig" = Field(
        default_factory=lambda: GenAIBenchGenerationConfig()
    )


class GenAIBenchGenerationConfig(GenerationConfig):
    """Default generation config template for GenAI-Bench runs."""

    steps: int = 50
    guidance_scale: float = 9.0
    seed: int = 42
    negative_prompt: str | None = None
    width: int | None = 512
    height: int | None = 512
    num_images_per_prompt: int = 1


def _resolve_dataset_config_name(name: str) -> str:
    return _DATASET_CONFIG_ALIASES.get(name, name)


def _genaibench_row_to_eval_items(
    row: dict[str, Any],
    config: GenerationConfig,
) -> list[tuple[GenerationConfig, dict[str, Any]]]:
    prompt = first_existing(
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
            "GenAI-Bench row has no prompt-like column. "
            f"Available columns: {list(row.keys())}"
        )

    prompt = str(prompt)
    config.prompt = prompt

    category = first_existing(
        row,
        [
            "task",
            "category",
            "skill",
            "tag",
            "type",
            "capability",
            "dimension",
        ],
        default="all",
    )

    subcategory = first_existing(
        row,
        [
            "subcategory",
            "sub_category",
            "subskill",
            "sub_task",
            "domain",
            "skill_tag",
            "tag",
        ],
        default=None,
    )

    question = first_existing(row, ["question", "query", "q"], default=None)
    answer = first_existing(row, ["answer", "label", "target", "a"], default=None)

    if question is None:
        question = build_vqascore_question(prompt)
    if answer is None:
        answer = "yes"

    metadata = {
        "benchmark": "genaibench",
        "idx": first_existing(row, ["idx", "id"], default=None),
        "prompt": prompt,
        "category": str(category) if category is not None else "all",
        "subcategory": str(subcategory) if subcategory is not None else None,
        "vqa_question": str(question),
        "vqa_answer": str(answer),
        "raw": to_jsonable(row),
    }

    return [(config, metadata)]


class GenAIBenchClipPostprocessor:
    """OpenCLIP cosine scorer."""

    def __init__(
        self,
        device: str,
        clip_model_name: str = "ViT-B-32",
        clip_pretrained: str = "openai",
    ):
        self.scorer = OpenCLIPScorer(
            device=device,
            clip_model_name=clip_model_name,
            clip_pretrained=clip_pretrained,
        )

    def __call__(
        self,
        eval_results: list[tuple[GenerationResult, dict[str, Any]]],
    ) -> list[tuple[GenerationResult, dict[str, Any]]]:
        result: list[tuple[GenerationResult, dict[str, Any]]] = []

        for gen_result, metadata in eval_results:
            prompt = metadata["prompt"]
            per_image_scores = self.scorer.score_prompt_images(prompt, gen_result.images)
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
                "clip_model_name": self.scorer.clip_model_name,
                "clip_pretrained": self.scorer.clip_pretrained,
            }
            result.append((gen_result, metadata))

        return result


class GenAIBenchVQAPostprocessor:
    """VQAScore-style local BLIP-VQA scorer."""

    def __init__(
        self,
        device: str,
        vqa_model_id: str = "Salesforce/blip-vqa-base",
        vqa_local_files_only: bool = False,
        score_batch_size: int = 16,
    ):
        self.scorer = BlipVQAScorer(
            device=device,
            vqa_model_id=vqa_model_id,
            vqa_local_files_only=vqa_local_files_only,
            score_batch_size=score_batch_size,
        )

    def __call__(
        self,
        eval_results: list[tuple[GenerationResult, dict[str, Any]]],
    ) -> list[tuple[GenerationResult, dict[str, Any]]]:
        result: list[tuple[GenerationResult, dict[str, Any]]] = []

        for gen_result, metadata in eval_results:
            prompt = metadata["prompt"]
            question = metadata["vqa_question"]
            target_answer = metadata.get("vqa_answer", "yes")

            final_score, per_image_scores, per_image_details = (
                self.scorer.score_prompt_images(
                    prompt=prompt,
                    images=gen_result.images,
                    question=question,
                    target_answer=target_answer,
                    image_reduction="mean",
                )
            )

            metadata["num_images"] = len(per_image_scores)
            metadata["per_image_vqa_score"] = per_image_scores
            metadata["vqa_details"] = per_image_details
            metadata["alignment_score"] = final_score
            metadata["score"] = final_score
            metadata["scorer"] = {
                "name": "genaibench_vqascore_style_local_vqa",
                "vqa_model_id": self.scorer.vqa_model_id,
                "question_template": "Does this figure show '{prompt}'?",
                "note": (
                    "Local VQAScore-style scorer using BLIP-VQA. "
                    "Binary yes/no match; for probability-based VQAScore use CLIP-FlanT5."
                ),
            }
            result.append((gen_result, metadata))

        self.scorer._unload_model()
        return result


@register_evaluator("genaibench")
class GenAIBenchEvaluator(SimpleEvaluator):
    """
    Evaluator implementation for GenAI-Bench.

    Supports:
    - scorer=vqa: VQAScore-style local BLIP-VQA scorer (default)
    - scorer=clip: OpenCLIP cosine scorer
    """

    def __init__(self, **kwargs):
        config = GenAIBenchConfig(**kwargs)
        dataset_config_name = _resolve_dataset_config_name(config.dataset_config_name)

        if config.data_path:
            config.loader = partial(
                load_local_records,
                data_path=config.data_path,
                default_config=config.generation_config,
                row_to_eval_items=_genaibench_row_to_eval_items,
                seed=config.seed,
            )
        else:
            config.loader = partial(
                load_hf_records,
                dataset_name=config.dataset_name,
                dataset_config_name=dataset_config_name,
                default_config=config.generation_config,
                row_to_eval_items=_genaibench_row_to_eval_items,
                split=config.split,
                seed=config.seed,
            )

        config.preprocessor = []
        if config.dedupe_prompts:
            config.preprocessor.append(
                partial(processor.dedupe_by_key, key="prompt", keep="first")
            )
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
                    score_batch_size=config.score_batch_size,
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
