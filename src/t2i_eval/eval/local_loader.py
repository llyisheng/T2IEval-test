from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable

from ..core.schema import GenerationConfig


def _read_json(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        # Common formats:
        # {"data": [...]}
        # {"records": [...]}
        # {"samples": [...]}
        for key in ["data", "records", "samples", "items"]:
            if key in data and isinstance(data[key], list):
                rows = data[key]
                break
        else:
            rows = [data]
    else:
        raise ValueError(f"Unsupported JSON root type: {type(data)}")

    return [dict(row) for row in rows]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(dict(json.loads(line)))
        except Exception as exc:
            raise ValueError(f"Invalid JSONL line {line_no} in {path}: {exc}") from exc
    return rows


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def read_local_records(data_path: str | Path) -> list[dict[str, Any]]:
    path = Path(data_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Local data file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        return _read_json(path)
    if suffix in {".jsonl", ".ndjson"}:
        return _read_jsonl(path)
    if suffix == ".csv":
        return _read_csv(path)

    raise ValueError(
        f"Unsupported local data format '{suffix}'. Supported: .json, .jsonl, .csv"
    )


def load_local_records(
    data_path: str | Path,
    default_config: GenerationConfig,
    row_to_eval_items: Callable[[dict[str, Any], GenerationConfig], list[tuple[GenerationConfig, dict[str, Any]]]],
    seed: int | None = None,
) -> list[tuple[GenerationConfig, dict[str, Any]]]:
    """
    Load local prompt/data records and convert them into evaluation items.

    Expected local row examples:
    JSONL:
      {"prompt": "a red car on the street", "category": "custom"}

    CSV:
      prompt,category
      a red car on the street,custom

    The benchmark-specific row_to_eval_items function is reused so that local
    data follows the same prompt organization logic as HuggingFace data.
    """
    rows = read_local_records(data_path)
    items: list[tuple[GenerationConfig, dict[str, Any]]] = []

    for row in rows:
        cfg = default_config.model_copy(deep=True)
        items.extend(row_to_eval_items(row, cfg))

    return items
