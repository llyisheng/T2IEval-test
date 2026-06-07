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

    # ELLA benchmark dataset on Hugging Face.
    dataset_name: str = "Vertsineu/ella"
    split: str = "validation"

    # Evaluator-level seed for sampling.
    seed: int = 1001

    # Number of prompts to evaluate. None means full split.
    num_samples: int | None = None

    # CLIP scorer settings. This is a lightweight local scorer for smoke test.
    clip_model_name: str = "ViT-B-32"
    clip_pretrained: str = "openai"

    # Generation settings are managed by a dedicated GenerationConfig subclass.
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
    if isinstance(value, list):
        return [_to_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            return str(value)
    return str(value)


def _ella_row_to_eval_items(
    row: dict[str, Any],
    config: GenerationConfig,
) -> list[tuple[GenerationConfig, dict[str, Any]]]:
    """
    Convert one ELLA dataset row into one generation config and metadata.

    The exam dataset may contain fields such as prompt/text/caption and optional
    category/question metadata. This function is intentionally tolerant so that
    the evaluator does not depend on one hard-coded column layout.
    """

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

    metadata = {
        "benchmark": "ella",
        "prompt": prompt,
        "category": str(category) if category is not None else "all",
        "raw": _to_jsonable(row),
    }

    return [(config, metadata)]


class EllaClipPostprocessor:
    """
    Lightweight ELLA postprocessor.

    It computes image-text alignment using CLIP cosine similarity. This is a
    local, reproducible proxy scorer for the minimum closed loop. If an official
    ELLA QA-style scorer is later added, this class can be replaced without
    changing the evaluator registration or model interface.
    """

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

            if len(per_image_scores) == 0:
                alignment_score = 0.0
            else:
                alignment_score = float(sum(per_image_scores) / len(per_image_scores))

            metadata["num_images"] = len(per_image_scores)
            metadata["per_image_alignment_score"] = per_image_scores
            metadata["alignment_score"] = alignment_score
            metadata["score"] = alignment_score
            metadata["scorer"] = {
                "name": "open_clip_cosine",
                "clip_model_name": self.clip_model_name,
                "clip_pretrained": self.clip_pretrained,
                "note": "Local CLIPScore proxy for ELLA smoke test; official QA-style scorer can replace this postprocessor.",
            }

            result.append((gen_result, metadata))

        self._unload_model()
        return result


@register_evaluator("ella")
class EllaEvaluator(SimpleEvaluator):
    """
    Evaluator implementation for ELLA.

    This implementation follows the same SimpleEvaluator style as Geneval:
    loader -> preprocessor -> generation -> postprocessor -> aggregator.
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

        config.postprocessor = [
            EllaClipPostprocessor(
                device=device,
                clip_model_name=config.clip_model_name,
                clip_pretrained=config.clip_pretrained,
            )
        ]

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
