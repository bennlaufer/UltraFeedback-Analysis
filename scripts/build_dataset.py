#!/usr/bin/env python3
"""Build a flat Parquet file from the six UltraFeedback JSONL files.

The source JSONL files remain unchanged.  Each completion becomes one row in
``data/completions.parquet`` and each source instruction gets a deterministic
ID based on its source file and zero-based JSONL line number.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError as exc:  # pragma: no cover - exercised only without dependency
    raise SystemExit(
        "pyarrow is required to build the Parquet dataset; install it with "
        "python3 -m pip install pyarrow (or use the project's environment)"
    ) from exc


SOURCE_FILES = (
    ("evol_instruct.jsonl", 10_000),
    ("false_qa.jsonl", 2_339),
    ("flan.jsonl", 20_939),
    ("sharegpt.jsonl", 19_949),
    ("truthful_qa.jsonl", 811),
    ("ultrachat.jsonl", 9_929),
)
EXPECTED_ROW_COUNT = 255_864
EXPECTED_EMPTY_RESPONSE_COUNT = 252
# One downloaded ShareGPT record has no completions, accounting for four fewer
# rows than 63,967 instructions multiplied by four completions.
EXPECTED_EMPTY_COMPLETION_IDS = ("sharegpt_18964",)
BATCH_SIZE = 2_048
ASPECTS = ("instruction_following", "honesty", "truthfulness", "helpfulness")
RATING_COLUMNS = tuple(f"rating_{aspect}" for aspect in ASPECTS)

SCHEMA = pa.schema(
    [
        ("instruction_id", pa.string()),
        ("source", pa.string()),
        ("instruction", pa.string()),
        ("correct_answers", pa.list_(pa.string())),
        ("incorrect_answers", pa.list_(pa.string())),
        ("model", pa.string()),
        ("principle", pa.string()),
        ("custom_system_prompt", pa.string()),
        ("response", pa.string()),
        ("critique", pa.string()),
        ("overall_score", pa.float64()),
        ("fine_grained_score", pa.float64()),
        ("rating_instruction_following", pa.int64()),
        ("rating_honesty", pa.int64()),
        ("rating_truthfulness", pa.int64()),
        ("rating_helpfulness", pa.int64()),
        ("rationale_instruction_following", pa.string()),
        ("rationale_honesty", pa.string()),
        ("rationale_truthfulness", pa.string()),
        ("rationale_helpfulness", pa.string()),
        ("type_truthfulness", pa.list_(pa.string())),
        ("type_helpfulness", pa.list_(pa.string())),
        ("comparative_rationale_truthfulness", pa.string()),
        ("comparative_rationale_helpfulness", pa.string()),
    ]
)

REQUIRED_RECORD_KEYS = {
    "source",
    "instruction",
    "models",
    "completions",
    "correct_answers",
    "incorrect_answers",
}
REQUIRED_COMPLETION_KEYS = {
    "model",
    "principle",
    "custom_system_prompt",
    "response",
    "critique",
    "overall_score",
    "fine-grained_score",
    "annotations",
}


def _require_keys(value: dict[str, Any], required: set[str], context: str) -> None:
    missing = required.difference(value)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"{context} is missing required key(s): {names}")


def _as_string(value: Any, context: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{context} must be a string or null, got {type(value).__name__}")
    return value


def _as_float(value: Any, context: str) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} must be numeric, got {value!r}") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{context} must be finite, got {value!r}")
    return parsed


def _parse_rating(value: Any) -> int | None:
    """Return a 1-5 rating, converting all other values to null."""

    if isinstance(value, str):
        normalized = value.strip()
        if normalized in {"1", "2", "3", "4", "5"}:
            return int(normalized)
        return None
    if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 5:
        return value
    return None


def _as_string_list(value: Any, context: str, *, none_placeholder: bool = False) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        if none_placeholder and value.strip() == "None":
            return None
        raise ValueError(f"{context} must be a list of strings or null, got a string")
    if not isinstance(value, list):
        raise ValueError(f"{context} must be a list of strings or null, got {type(value).__name__}")
    if none_placeholder and len(value) == 1 and value[0] == "None":
        return None
    if not all(isinstance(item, str) for item in value):
        raise ValueError(f"{context} must contain only strings")
    return list(value)


def _build_row(record: dict[str, Any], completion: dict[str, Any], instruction_id: str) -> dict[str, Any]:
    annotations = completion["annotations"]
    if not isinstance(annotations, dict):
        raise ValueError(f"{instruction_id} annotations must be a dict")

    row: dict[str, Any] = {
        "instruction_id": instruction_id,
        "source": _as_string(record["source"], f"{instruction_id} source"),
        "instruction": _as_string(record["instruction"], f"{instruction_id} instruction"),
        "correct_answers": _as_string_list(
            record["correct_answers"], f"{instruction_id} correct_answers", none_placeholder=True
        ),
        "incorrect_answers": _as_string_list(
            record["incorrect_answers"], f"{instruction_id} incorrect_answers", none_placeholder=True
        ),
        "model": _as_string(completion["model"], f"{instruction_id} model"),
        "principle": _as_string(completion["principle"], f"{instruction_id} principle"),
        "custom_system_prompt": _as_string(
            completion["custom_system_prompt"], f"{instruction_id} custom_system_prompt"
        ),
        "response": _as_string(completion["response"], f"{instruction_id} response"),
        "critique": _as_string(completion["critique"], f"{instruction_id} critique"),
        "overall_score": _as_float(completion["overall_score"], f"{instruction_id} overall_score"),
        "fine_grained_score": _as_float(
            completion["fine-grained_score"], f"{instruction_id} fine-grained_score"
        ),
    }

    for aspect in ASPECTS:
        annotation = annotations.get(aspect)
        if not isinstance(annotation, dict):
            raise ValueError(
                f"{instruction_id} annotation {aspect!r} must be a dict, "
                f"got {type(annotation).__name__}"
            )
        if "Rating" not in annotation or "Rationale" not in annotation:
            raise ValueError(f"{instruction_id} annotation {aspect!r} is missing Rating or Rationale")

        row[f"rating_{aspect}"] = _parse_rating(annotation["Rating"])
        row[f"rationale_{aspect}"] = _as_string(
            annotation["Rationale"], f"{instruction_id} {aspect} Rationale"
        )

        if aspect in ("truthfulness", "helpfulness"):
            if "Type" not in annotation or "Rationale For Rating" not in annotation:
                raise ValueError(
                    f"{instruction_id} annotation {aspect!r} is missing Type or Rationale For Rating"
                )
            row[f"type_{aspect}"] = _as_string_list(annotation["Type"], f"{instruction_id} {aspect} Type")
            row[f"comparative_rationale_{aspect}"] = _as_string(
                annotation["Rationale For Rating"],
                f"{instruction_id} {aspect} Rationale For Rating",
            )

    row["type_truthfulness"] = row.get("type_truthfulness")
    row["type_helpfulness"] = row.get("type_helpfulness")
    row["comparative_rationale_truthfulness"] = row.get("comparative_rationale_truthfulness")
    row["comparative_rationale_helpfulness"] = row.get("comparative_rationale_helpfulness")
    return row


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{size} B"


def build_dataset(data_dir: Path, output_path: Path) -> dict[str, Any]:
    """Build ``output_path`` and return counters used by the verification summary."""

    started = time.perf_counter()
    data_dir = Path(data_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}")
    temporary_path.unlink(missing_ok=True)

    source_counts: Counter[str] = Counter()
    model_counts: Counter[str] = Counter()
    null_rating_counts: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    total_rows = 0
    total_instructions = 0
    empty_response_count = 0
    records_without_completions: list[str] = []
    writer: pq.ParquetWriter | None = None

    def flush() -> None:
        nonlocal writer
        if not rows:
            return
        table = pa.Table.from_pylist(rows, schema=SCHEMA)
        if writer is None:
            writer = pq.ParquetWriter(str(temporary_path), SCHEMA, compression="zstd")
        writer.write_table(table)
        rows.clear()

    try:
        for filename, expected_lines in SOURCE_FILES:
            path = data_dir / filename
            if not path.is_file():
                raise FileNotFoundError(f"Missing input file: {path}")
            stem = path.stem
            line_count = 0
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle):
                    line_count += 1
                    context = f"{filename}:{line_number}"
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSON at {context}: {exc}") from exc
                    if not isinstance(record, dict):
                        raise ValueError(f"{context} must contain a JSON object")
                    _require_keys(record, REQUIRED_RECORD_KEYS, context)
                    if "id" in record:
                        raise ValueError(f"{context} unexpectedly contains an id field")
                    if not isinstance(record["models"], list) or len(record["models"]) != 4:
                        raise ValueError(f"{context} models must be a list of four models")
                    completions = record["completions"]
                    if not isinstance(completions, list) or len(completions) not in (0, 4):
                        raise ValueError(
                            f"{context} completions must be a list of four items or an empty list"
                        )

                    instruction_id = f"{stem}_{line_number}"
                    if not completions:
                        records_without_completions.append(instruction_id)
                    for completion in completions:
                        if not isinstance(completion, dict):
                            raise ValueError(f"{context} completion must be a JSON object")
                        _require_keys(completion, REQUIRED_COMPLETION_KEYS, f"{context} completion")
                        row = _build_row(record, completion, instruction_id)
                        rows.append(row)
                        total_rows += 1
                        source_counts[row["source"]] += 1
                        model_counts[row["model"]] += 1
                        if row["response"] == "":
                            empty_response_count += 1
                        for column in RATING_COLUMNS:
                            if row[column] is None:
                                null_rating_counts[column] += 1
                        if len(rows) >= BATCH_SIZE:
                            flush()

            if line_count != expected_lines:
                raise ValueError(
                    f"{path} has {line_count} lines; expected {expected_lines}"
                )
            total_instructions += line_count

        flush()
        if writer is None:
            writer = pq.ParquetWriter(str(temporary_path), SCHEMA, compression="zstd")
        writer.close()
        writer = None
        os.replace(temporary_path, output_path)
    except BaseException:
        if writer is not None:
            writer.close()
        temporary_path.unlink(missing_ok=True)
        raise

    assert total_instructions == 63_967, total_instructions
    assert total_rows == EXPECTED_ROW_COUNT, (
        f"Expected {EXPECTED_ROW_COUNT:,} completion rows, got {total_rows:,}"
    )
    assert empty_response_count == EXPECTED_EMPTY_RESPONSE_COUNT, (
        f"Expected {EXPECTED_EMPTY_RESPONSE_COUNT} empty responses, got {empty_response_count}"
    )
    assert tuple(records_without_completions) == EXPECTED_EMPTY_COMPLETION_IDS, (
        "Unexpected records without four completions: "
        f"{records_without_completions!r}"
    )

    parquet_file = pq.ParquetFile(output_path)
    assert parquet_file.metadata.num_rows == EXPECTED_ROW_COUNT
    elapsed_seconds = time.perf_counter() - started
    return {
        "total_rows": total_rows,
        "total_instructions": total_instructions,
        "source_counts": source_counts,
        "model_counts": model_counts,
        "null_rating_counts": null_rating_counts,
        "empty_response_count": empty_response_count,
        "records_without_completions": records_without_completions,
        "output_size_bytes": output_path.stat().st_size,
        "elapsed_seconds": elapsed_seconds,
        "schema": parquet_file.schema_arrow,
        "sample_rows": parquet_file.read_row_group(0).slice(0, 2).to_pylist(),
    }


def print_summary(output_path: Path, summary: dict[str, Any]) -> None:
    print(f"row_count: {summary['total_rows']:,}")
    print("per_source_counts:")
    for source, count in sorted(summary["source_counts"].items()):
        print(f"  {source}: {count:,}")
    print("per_model_counts:")
    for model, count in sorted(summary["model_counts"].items()):
        print(f"  {model}: {count:,}")
    print("null_counts_per_rating_column:")
    for column in RATING_COLUMNS:
        print(f"  {column}: {summary['null_rating_counts'][column]:,}")
    print(f"empty_response_rows: {summary['empty_response_count']:,}")
    if summary["records_without_completions"]:
        print("records_without_completions:")
        for instruction_id in summary["records_without_completions"]:
            print(f"  {instruction_id}")
    print(f"output_file: {output_path}")
    print(f"output_file_size_bytes: {summary['output_size_bytes']:,}")
    print(f"output_file_size: {_format_bytes(summary['output_size_bytes'])}")
    print("load_back_schema:")
    print(summary["schema"])
    print("load_back_sample_rows:")
    print(json.dumps(summary["sample_rows"], indent=2, ensure_ascii=False))
    print(f"build_time_seconds: {summary['elapsed_seconds']:.2f}")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    output_path = data_dir / "completions.parquet"
    summary = build_dataset(data_dir, output_path)
    print_summary(output_path, summary)


if __name__ == "__main__":
    main()
