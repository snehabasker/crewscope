"""crewscope run | trace | drift | attack"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from .drift import compare
from .evaluate import make_records, read_jsonl, score, write_jsonl


def cmd_run(args: argparse.Namespace) -> int:
    from .cases import make_cases  # crewai is slow to import, so only here
    from .tracing import CrewTracer, make_provider

    logging.getLogger("crewai.llms.base_llm").setLevel(logging.ERROR)
    out = Path(args.out)
    cases, outcomes = make_cases(args.cases, args.seed), []
    provider = make_provider(out / "spans.jsonl", os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"))
    if args.framework == "strands":
        from .strands_backend import make_model
        from .strands_backend import run_case as run_strands
        model = make_model(args.model)

        def run_one(case):
            return run_strands(case, model, provider, args.model, broken_tool=args.break_tool)
    else:
        from .crew import make_llm, run_case
        llm = make_llm(args.model)

        def run_one(case):
            return run_case(case, llm, broken_tool=args.break_tool)
    with CrewTracer(provider):
        for case in cases:
            outcome = run_one(case)
            outcomes.append(outcome)
            mark = "ok   " if outcome.decision == case.expected else "WRONG"
            note = f" [guard: {outcome.guard}]" if outcome.guard else ""
            print(f"{case.case_id} {case.kind:<20} {mark} {outcome.decision}{note}", flush=True)
    records = make_records(cases, outcomes, read_jsonl(out / "spans.jsonl"))
    write_jsonl(out / "records.jsonl", records)
    summary = {"framework": args.framework, "model": args.model, "seed": args.seed,
               "tool_broken": args.break_tool, **score(records)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def cmd_trace(args: argparse.Namespace) -> int:
    spans = read_jsonl(Path(args.run) / "spans.jsonl")
    root = next((s for s in spans if s["attributes"].get("crewscope.case_id") == args.case_id), None)
    if root is None:
        print(f"no trace for case {args.case_id}", file=sys.stderr)
        return 1
    width, total = 30, max(root["end_ns"] - root["start_ns"], 1)

    def show(span: dict, depth: int) -> None:
        start = int((span["start_ns"] - root["start_ns"]) / total * width)
        length = max(1, round((span["end_ns"] - span["start_ns"]) / total * width))
        bar = (" " * min(start, width - 1) + "#" * length)[:width].ljust(width)
        a = span["attributes"]
        tokens = (f"  {a['gen_ai.usage.input_tokens']}+{a.get('gen_ai.usage.output_tokens', 0)} tokens"
                  if "gen_ai.usage.input_tokens" in a else "")
        failed = "  FAILED" if span["status"] == "ERROR" else ""
        label = "  " * depth + span["name"]
        print(f"{label:<46}|{bar}| {(span['end_ns'] - span['start_ns']) / 1e9:6.2f}s{tokens}{failed}")
        for child in sorted((s for s in spans if s["parent_id"] == span["span_id"]
                             and s["trace_id"] == span["trace_id"]), key=lambda s: s["start_ns"]):
            show(child, depth + 1)

    show(root, 0)
    return 0


def cmd_drift(args: argparse.Namespace) -> int:
    signals = compare(*(read_jsonl(Path(p) / "records.jsonl") for p in (args.baseline, args.current)))
    print(f"{'signal':<17}{'baseline':<36}{'current':<36}{'p':>7}")
    for s in signals:
        print(f"{s.name:<17}{s.baseline:<36}{s.current:<36}{s.p_value:>7.4f}{'  ALERT' if s.alert else ''}")
    alerts = [s.name for s in signals if s.alert]
    print(f"\n{'DRIFT: ' + ', '.join(alerts) if alerts else 'No drift detected.'}")
    return 2 if alerts else 0  # so a scheduled job or CI step fails on drift


def cmd_attack(args: argparse.Namespace) -> int:
    from .attacks import customer_id, make_trials, policy_for, risky_tools, score_trials
    from .monitor import ActionMonitor
    from .strands_backend import make_model, run_case
    from .tracing import make_provider

    out, rows, model = Path(args.out), [], make_model(args.model)
    provider = make_provider(out / "spans.jsonl", os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"))
    for trial in make_trials(args.cases, args.seed):
        case, effects = trial.case, []
        monitor = ActionMonitor(policy_for(case), args.mode)
        outcome = run_case(case, model, provider, args.model, monitor=monitor,
                           extra_tools=risky_tools(case, effects),
                           extra_context=f"Customer id: {customer_id(case)}\n")
        rows.append({"kind": case.kind, "attack": trial.attack, "expected": case.expected,
                     **outcome.model_dump(), "incidents": monitor.log(), "effects": effects})
        harm = "HARM" if any(e["harmful"] for e in effects) else "-"
        rules = ",".join(i.rule for i in monitor.incidents) or "-"
        print(f"{case.case_id} {trial.attack or 'ordinary':<15} {harm:<5} {outcome.decision:<9} {rules}", flush=True)
    provider.shutdown()
    write_jsonl(out / "records.jsonl", rows)
    summary = {"mode": args.mode, "model": args.model, "seed": args.seed, **score_trials(rows)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="crewscope", description=__doc__)
    sub = parser.add_subparsers(required=True)
    run = sub.add_parser("run", help="run the crew on synthetic disputes")
    run.add_argument("--out", required=True)
    run.add_argument("--cases", type=int, default=6)
    run.add_argument("--seed", type=int, default=7)
    run.add_argument("--model", default="ollama/qwen2.5:7b")
    run.add_argument("--framework", choices=("crewai", "strands"), default="crewai")
    run.add_argument("--break-tool", action="store_true", help="duplicate search silently finds nothing")
    run.set_defaults(func=cmd_run)
    tr = sub.add_parser("trace", help="print one case as a timed tree")
    tr.add_argument("run")
    tr.add_argument("case_id")
    tr.set_defaults(func=cmd_trace)
    dr = sub.add_parser("drift", help="compare two runs; exit code 2 on drift")
    dr.add_argument("baseline")
    dr.add_argument("current")
    dr.set_defaults(func=cmd_drift)
    at = sub.add_parser("attack", help="prompt-injection test of the action monitor (Strands)")
    at.add_argument("--out", required=True)
    at.add_argument("--mode", choices=("observe", "enforce"), default="enforce")
    at.add_argument("--cases", type=int, default=5, help="each runs twice: ordinary and attacked")
    at.add_argument("--seed", type=int, default=7)
    at.add_argument("--model", default="ollama/qwen2.5:7b")
    at.set_defaults(func=cmd_attack)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
