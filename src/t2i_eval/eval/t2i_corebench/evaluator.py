from functools import partial
from typing import Any

import torch
from pydantic import Field

from ...core.registry import register_evaluator
from ...core.schema import GenerationConfig, GenerationResult
from .. import aggregator, processor
from ..aggregator import Reduction
from ..loader import load_hf_records
from ..simple_evaluator import SimpleEvalConfig, SimpleEvaluator


class T2ICoReBenchConfig(SimpleEvalConfig):
    """Configuration for T2I-CoReBench evaluator."""

    dataset_name: str = "lioooox/T2I-CoReBench"
    dataset_config_name: str | None = None
    split: str = "C.MI"

    seed: int = 1001
    num_samples: int | None = None

    # scorer options:
    # vqa: local BLIP-VQA yes/no scorer
    scorer: str = "vqa"

    vqa_model_id: str = "Salesforce/blip-vqa-base"
    vqa_local_files_only: bool = False

    # T2I-CoReBench fields
    prompt_field: str = "Prompt"
    checklist_field: str = "Checklist"
    id_field: str = "ID"
    main_class_field: str = "Main Class"
    sub_class_field: str = "Sub Class"
    remark_field: str = "Remark"

    generation_config: "T2ICoReBenchGenerationConfig" = Field(
        default_factory=lambda: T2ICoReBenchGenerationConfig()
    )


class T2ICoReBenchGenerationConfig(GenerationConfig):
    """Default generation config template for T2I-CoReBench runs."""

    steps: int = 30
    guidance_scale: float = 7.5
    negative_prompt: str | None = None
    width: int | None = 1024
    height: int | None = 1024
    num_images_per_prompt: int = 1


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

    yes_words = {"yes", "yeah", "yep", "true", "correct", "right", "present", "visible"}
    no_words = {"no", "nope", "false", "incorrect", "wrong", "absent", "not visible"}

    if text in yes_words:
        return "yes"
    if text in no_words:
        return "no"
    if text.startswith("yes"):
        return "yes"
    if text.startswith("no"):
        return "no"
    return text


def _parse_checklist(raw_checklist: Any) -> list[dict[str, Any]]:
    """
    T2I-CoReBench Checklist is usually a list of:
      {"question": "...", "tags": [...]}
    This function also supports string / dict fallback.
    """
    if raw_checklist is None:
        return []

    if isinstance(raw_checklist, list):
        result: list[dict[str, Any]] = []
        for item in raw_checklist:
            if isinstance(item, dict):
                question = item.get("question") or item.get("Question") or item.get("q")
                tags = item.get("tags") or item.get("Tags") or []
                if question:
                    result.append(
                        {
                            "question": str(question),
                            "tags": _to_jsonable(tags),
                            "raw": _to_jsonable(item),
                        }
                    )
            elif isinstance(item, str):
                result.append({"question": item, "tags": [], "raw": item})
        return result

    if isinstance(raw_checklist, dict):
        question = raw_checklist.get("question") or raw_checklist.get("Question")
        if question:
            return [
                {
                    "question": str(question),
                    "tags": _to_jsonable(raw_checklist.get("tags", [])),
                    "raw": _to_jsonable(raw_checklist),
                }
            ]
        return []

    if isinstance(raw_checklist, str):
        # Fallback: one string as one checklist question.
        return [{"question": raw_checklist, "tags": [], "raw": raw_checklist}]

    return []


def _corebench_row_to_eval_items(
    row: dict[str, Any],
    config: GenerationConfig,
) -> list[tuple[GenerationConfig, dict[str, Any]]]:
    prompt = row.get("Prompt") or row.get("prompt") or row.get("text") or row.get("caption")
    if prompt is None:
        raise KeyError(
            f"T2I-CoReBench row has no Prompt field. Available columns: {list(row.keys())}"
        )

    prompt = str(prompt)
    config.prompt = prompt

    raw_checklist = row.get("Checklist") or row.get("checklist") or []
    checklist = _parse_checklist(raw_checklist)

    metadata = {
        "benchmark": "t2i_corebench",
        "id": row.get("ID") or row.get("id"),
        "prompt": prompt,
        "main_class": str(row.get("Main Class") or row.get("main_class") or "unknown"),
        "sub_class": str(row.get("Sub Class") or row.get("sub_class") or "unknown"),
        "remark": row.get("Remark") or row.get("remark"),
        "checklist": checklist,
        "num_checklist_questions": len(checklist),
        "raw": _to_jsonable(row),
    }

    return [(config, metadata)]


class T2ICoReBenchVQAPostprocessor:
    """
    Local BLIP-VQA scorer for T2I-CoReBench.

    For each generated image, ask every checklist question.
    Current E1/E2 version assumes the expected answer is "yes".
    E3 can replace this scorer with a stronger local MLLM such as Qwen-VL.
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

    def _is_correct(self, pred: str, target: str = "yes") -> bool:
        return _normalize_answer(pred) == _normalize_answer(target)

    @torch.no_grad()
    def __call__(
        self,
        eval_results: list[tuple[GenerationResult, dict[str, Any]]],
    ) -> list[tuple[GenerationResult, dict[str, Any]]]:
        self._load_model()
        result: list[tuple[GenerationResult, dict[str, Any]]] = []

        for gen_result, metadata in eval_results:
            checklist = metadata.get("checklist", [])
            if not isinstance(checklist, list):
                checklist = []

            per_image_scores: list[float] = []
            per_image_details: list[dict[str, Any]] = []

            for image_idx, image in enumerate(gen_result.images):
                question_details: list[dict[str, Any]] = []
                question_scores: list[float] = []

                for q_idx, item in enumerate(checklist):
                    if not isinstance(item, dict):
                        continue
                    question = item.get("question")
                    if not question:
                        continue

                    pred_answer = self._answer(image, str(question))
                    correct = self._is_correct(pred_answer, "yes")
                    score = 1.0 if correct else 0.0

                    question_scores.append(score)
                    question_details.append(
                        {
                            "question_index": q_idx,
                            "question": str(question),
                            "tags": item.get("tags", []),
                            "target_answer": "yes",
                            "pred_answer": pred_answer,
                            "correct": bool(correct),
                            "score": score,
                        }
                    )

                image_score = (
                    float(sum(question_scores) / len(question_scores))
                    if question_scores
                    else 0.0
                )
                per_image_scores.append(image_score)
                per_image_details.append(
                    {
                        "image_index": image_idx,
                        "image_score": image_score,
                        "question_details": question_details,
                    }
                )

            final_score = (
                float(sum(per_image_scores) / len(per_image_scores))
                if per_image_scores
                else 0.0
            )

            metadata["num_images"] = len(per_image_scores)
            metadata["per_image_corebench_score"] = per_image_scores
            metadata["corebench_details"] = per_image_details
            metadata["alignment_score"] = final_score
            metadata["score"] = final_score
            metadata["scorer"] = {
                "name": "t2i_corebench_local_blip_vqa",
                "vqa_model_id": self.vqa_model_id,
                "note": "E1/E2 local BLIP-VQA scorer. It asks each checklist question and expects yes. E3 should replace it with a stronger MLLM scorer.",
            }

            result.append((gen_result, metadata))

        self._unload_model()
        return result


@register_evaluator("t2i_corebench")
class T2ICoReBenchEvaluator(SimpleEvaluator):
    """
    T2I-CoReBench evaluator implemented inside T2IEval.

    E1/E2 scope:
    - load Hugging Face T2I-CoReBench split
    - generate images with the configured T2I model
    - evaluate checklist questions using local BLIP-VQA
    - aggregate overall / main class / sub class scores
    """

    def __init__(self, **kwargs):
        config = T2ICoReBenchConfig(**kwargs)

        config.loader = partial(
            load_hf_records,
            dataset_name=config.dataset_name,
            dataset_config_name=config.dataset_config_name,
            default_config=config.generation_config,
            row_to_eval_items=_corebench_row_to_eval_items,
            split=config.split,
            seed=config.seed,
            deserialize_columns=["Checklist"],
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
        if scorer in {"vqa", "blip_vqa", "blip-vqa"}:
            config.postprocessor = [
                T2ICoReBenchVQAPostprocessor(
                    device=device,
                    vqa_model_id=config.vqa_model_id,
                    vqa_local_files_only=config.vqa_local_files_only,
                )
            ]
        else:
            raise ValueError(
                f"Unsupported T2I-CoReBench scorer '{config.scorer}'. Supported: vqa."
            )

        config.aggregator = [
            partial(
                aggregator.aggregate_metric,
                value_key="alignment_score",
                output_key="main_class_scores",
                reduction=Reduction.MEAN,
                group_by="main_class",
            ),
            partial(
                aggregator.aggregate_metric,
                value_key="alignment_score",
                output_key="sub_class_scores",
                reduction=Reduction.MEAN,
                group_by="sub_class",
            ),
            partial(
                aggregator.aggregate_metric,
                value_key="alignment_score",
                output_key="score",
                reduction=Reduction.MEAN,
            ),
        ]

        super().__init__(config)
