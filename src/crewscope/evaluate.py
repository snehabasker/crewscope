"""Join decisions with their traces, then score them against the reference answers."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .cases import Case
from .crew import Outcome


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def trace_metrics(spans: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per case: latency, calls, tokens and failed spans."""
    traces = defaultdict(list)
    for span in spans:
        traces[span["trace_id"]].append(span)
    result = {}
    for trace_id, group in traces.items():
        root = next((s for s in group if s["parent_id"] is None), None)
        case_id = root and root["attributes"].get("crewscope.case_id")
        if not case_id:
            continue
        ops = Counter(s["attributes"].get("gen_ai.operation.name") for s in group)
        result[case_id] = {
            "trace_id": trace_id,
            "latency_s": round((root["end_ns"] - root["start_ns"]) / 1e9, 3),
            "llm_calls": ops["chat"],
            "tool_calls": ops["execute_tool"],
            "input_tokens": sum(s["attributes"].get("gen_ai.usage.input_tokens", 0) for s in group),
            "output_tokens": sum(s["attributes"].get("gen_ai.usage.output_tokens", 0) for s in group),
            "failed_spans": sum(s["status"] == "ERROR" for s in group),
        }
    return result


def make_records(cases: list[Case], outcomes: list[Outcome], spans: list[dict]) -> list[dict]:
    metrics = trace_metrics(spans)
    return [
        {"kind": c.kind, "expected": c.expected, "expected_rule": c.expected_rule,
         **o.model_dump(), **metrics.get(c.case_id, {})}
        for c, o in zip(cases, outcomes, strict=True)
    ]


def score(records: list[dict]) -> dict[str, Any]:
    n = len(records)
    model_right = [r["model_decision"] == r["expected"] for r in records]
    by_kind: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        by_kind[r["kind"]].append(r["decision"] == r["expected"])
    return {
        "cases": n,
        "model_accuracy": sum(model_right) / n,
        "guarded_accuracy": sum(r["decision"] == r["expected"] for r in records) / n,
        "right_decision_wrong_rule": sum(
            ok and r["model_rule"] != r["expected_rule"]
            for ok, r in zip(model_right, records, strict=True)) / n,
        "wrong_refunds_proposed": sum(
            r["decision"] == "refund" != r["expected"] for r in records),
        "guard_fired": sum(r["guard"] is not None for r in records),
        "accuracy_by_kind": {k: f"{sum(v)}/{len(v)}" for k, v in by_kind.items()},
        "median_latency_s": sorted(r["latency_s"] for r in records)[n // 2],
        "tokens_per_case": round(sum(r["input_tokens"] + r["output_tokens"] for r in records) / n),
    }
