"""Unit tests for ELLA and GenAI-Bench row parsing / preprocessing."""

from t2i_eval.core.schema import GenerationConfig
from t2i_eval.eval.ella.evaluator import _ella_row_to_eval_items
from t2i_eval.eval.genaibench.evaluator import (
    _genaibench_row_to_eval_items,
    _resolve_dataset_config_name,
)
from t2i_eval.eval.processor import dedupe_by_key
from t2i_eval.eval.utils.scoring import build_vqascore_question, parse_qa_pairs


def test_parse_ella_questions_column():
    row = {
        "prompt": "A cat on a mat.",
        "questions": [
            {
                "qid": 1,
                "question": "Is there a cat?",
                "category_broad": "entity",
                "category_detailed": "whole",
            },
            {
                "qid": 2,
                "question": "Is there a mat?",
                "category_broad": "entity",
                "category_detailed": "whole",
            },
        ],
    }
    pairs = parse_qa_pairs(row)
    assert len(pairs) == 2
    assert pairs[0]["question"] == "Is there a cat?"
    assert pairs[0]["answer"] == "yes"
    assert pairs[0]["category_broad"] == "entity"


def test_ella_row_to_eval_items_uses_dataset_questions():
    row = {
        "item_id": "demo-1",
        "prompt": "A red car.",
        "questions": [{"question": "Is there a car?", "category_broad": "entity"}],
    }
    config = GenerationConfig()
    _, metadata = _ella_row_to_eval_items(row, config)[0]
    assert metadata["qa_source"] == "dataset"
    assert len(metadata["qa_pairs"]) == 1
    assert metadata["qa_pairs"][0]["question"] == "Is there a car?"


def test_genaibench_row_uses_vqascore_question():
    row = {"task": "image_generation", "prompt": "A dog on grass."}
    config = GenerationConfig()
    _, metadata = _genaibench_row_to_eval_items(row, config)[0]
    assert metadata["vqa_question"] == build_vqascore_question("A dog on grass.")
    assert metadata["category"] == "image_generation"


def test_dedupe_prompts_keeps_first():
    config = GenerationConfig()
    data = [
        (config, {"prompt": "same prompt", "idx": 0}),
        (config, {"prompt": "same prompt", "idx": 1}),
        (config, {"prompt": "other prompt", "idx": 2}),
    ]
    deduped = dedupe_by_key(data, key="prompt", keep="first")
    assert len(deduped) == 2
    assert deduped[0][1]["idx"] == 0


def test_dataset_config_alias():
    assert _resolve_dataset_config_name("image_1600") == "image_generation"
    assert _resolve_dataset_config_name("image_generation") == "image_generation"
