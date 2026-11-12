#!/usr/bin/env python
"""Summarise SimuHome results written by eval/run_simuhome_eval.sh.

    python eval/summarize_results.py [--results_dir results/simuhome] [tag ...]

For every (query type, case) cell it reports
  SR   success rate over ALL episodes of the cell. Every non-successful episode counts as a failure,
       including runs that hit max_steps without calling `finish` or overflowed the context window.
  acc  the accuracy of SimuHome's own `simuhome aggregate`, which drops episodes labelled "infra"
       from the denominator. That label also covers the model failures above (max steps, context
       overflow, workflow polling budget), so acc >= SR.
plus a breakdown of the non-successful outcomes. Episodes that failed for genuine infrastructure
reasons (network, LLM retries exhausted, simulator down, ...) are listed as INFRA:<type>; delete
those result files and re-run eval/run_simuhome_eval.sh with the same tag to redo them.
Cells with fewer episodes than the benchmark are marked with '*'.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
QTS = ["qt1", "qt2", "qt3", "qt4-1", "qt4-2", "qt4-3"]
CASES = ["feasible", "infeasible"]

# same sets as SimuHome src/pipelines/episode_evaluation/aggregate_results.py
OFFICIAL_INFRA_TYPES = {
    "Judge Error", "Judge Configuration Error", "Evaluation Runtime Error", "Context Overflow",
    "Network Error", "Simulator Unavailable", "LLM Request Rejected", "LLM Empty Response",
}
OFFICIAL_MODEL_TYPES = {"Model Output Format Error"}
# episodes the official aggregator labels "infra" although the model caused them
MODEL_FAILURE_MARKERS = {
    "explicit finish action is required": "max_steps",
    "context window exceeded": "ctx_overflow",
    "maximum context length": "ctx_overflow",
    "polling budget exceeded": "poll_budget",
    "consecutive failures (unknown tool)": "unknown_tool",
    "consecutive failures": "consecutive_fail",
}
# simulator error while fast-forwarding to check QT4 goals; observed when the agent scheduled a
# malformed workflow, i.e. triggered by the model
MODEL_TRIGGERED_ERROR_TYPES = {"Fast Forward Failure": "ff_error"}


def is_official_infra(ev: dict) -> bool:
    """Mirror of SimuHome's aggregate_results._is_infra_error."""
    cat = str(ev.get("error_category") or "").strip().lower()
    if cat in ("infra", "model"):
        return cat == "infra"
    if ev.get("attempted") is False:
        return True
    err = str(ev.get("error_type") or "").strip()
    if err in OFFICIAL_MODEL_TYPES:
        return False
    if err in OFFICIAL_INFRA_TYPES:
        return True
    return ev.get("score") == -1


def classify(rec: dict) -> tuple[str, bool]:
    """-> (outcome label, labelled infra by the official aggregator)."""
    ev = rec.get("evaluation_result") or {}
    infra = is_official_infra(ev)
    if ev.get("score") == 1 and not infra:
        return "success", False
    err = ev.get("error_type") or "state_mismatch"
    if not infra:
        return f"fail:{err}", False
    detail = str(ev.get("detail") or "").lower()
    for marker, label in MODEL_FAILURE_MARKERS.items():
        if marker in detail:
            return label, True
    if err in MODEL_TRIGGERED_ERROR_TYPES:
        return MODEL_TRIGGERED_ERROR_TYPES[err], True
    return f"INFRA:{err}", True


def expected_counts(benchmark_dir: Path | None) -> dict[tuple[str, str], int]:
    counts: Counter = Counter()
    if benchmark_dir and benchmark_dir.is_dir():
        pat = re.compile(r"^(qt[\d-]+)_(feasible|infeasible)_seed_\d+\.json$")
        for f in benchmark_dir.iterdir():
            m = pat.match(f.name)
            if m:
                counts[(m.group(1), m.group(2))] += 1
    return {(qt, c): counts.get((qt, c), 50) for qt in QTS for c in CASES}


def summarise(tag_dir: Path, expected: dict) -> tuple[dict, set[str]]:
    runs = tag_dir / "runs"
    cells, model_dirs = {}, set()
    for qt in QTS:
        for case in CASES:
            # all runs of this cell (seed chunks and fill-in re-runs); if a seed has several
            # results, the newest one wins
            by_seed: dict[str, Path] = {}
            for f in [*runs.glob(f"{qt}_{case}/*/*_seed_*.json"), *runs.glob(f"{qt}_{case}__*/*/*_seed_*.json")]:
                model_dirs.add(f.parent.name)
                if f.name not in by_seed or f.stat().st_mtime > by_seed[f.name].stat().st_mtime:
                    by_seed[f.name] = f
            outcomes: Counter = Counter()
            infra_files, n_official_infra = [], 0
            for f in sorted(by_seed.values()):
                label, infra = classify(json.loads(f.read_text(encoding="utf-8")))
                outcomes[label] += 1
                n_official_infra += infra
                if label.startswith("INFRA"):
                    infra_files.append(str(f))
            n, succ = len(by_seed), outcomes["success"]
            evaluated = n - n_official_infra
            cells[(qt, case)] = {
                "n": n,
                "expected": expected[(qt, case)],
                "success": succ,
                "SR": 100 * succ / n if n else None,
                "acc": 100 * succ / evaluated if evaluated else None,
                "outcomes": dict(outcomes),
                "infra_files": infra_files,
            }
    return cells, model_dirs


def fmt(value, complete: bool = True) -> str:
    if value is None:
        return "  -   "
    return f"{value:5.1f}" + (" " if complete else "*")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tags", nargs="*", help="result tags (default: every directory with runs/)")
    p.add_argument("--results_dir", type=Path, default=REPO_ROOT / "results" / "simuhome")
    p.add_argument("--benchmark_dir", type=Path, default=REPO_ROOT / "third_party" / "SimuHome" / "data" / "benchmark",
                   help="used only to count the expected episodes per cell (50 if missing)")
    p.add_argument("--output_json", type=Path, default=None, help="default: <results_dir>/summary.json")
    args = p.parse_args()

    tags = args.tags or sorted(d.name for d in args.results_dir.iterdir() if (d / "runs").is_dir())
    if not tags:
        sys.exit(f"no results under {args.results_dir}")
    expected = expected_counts(args.benchmark_dir)
    results = {}
    for t in tags:
        results[t], model_dirs = summarise(args.results_dir / t, expected)
        if len(model_dirs) > 1:
            print(f"WARNING: tag {t} mixes results of several models: {sorted(model_dirs)}")

    header = " | ".join(f"{qt} {'F' if c == 'feasible' else 'IF'}" for qt in QTS for c in CASES)
    for metric, desc in (("SR", "success rate over all episodes"),
                         ("acc", "official `simuhome aggregate` accuracy (infra-labelled episodes excluded)")):
        print(f"\n## {metric}: {desc}\n")
        print(f"| model | {header} | avg |")
        print("|" + "---|" * (len(QTS) * len(CASES) + 2))
        for t in tags:
            cells = [results[t][(qt, c)] for qt in QTS for c in CASES]
            vals = [cell[metric] for cell in cells]
            present = [v for v in vals if v is not None]
            avg = sum(present) / len(present) if present else None
            all_complete = all(cell["n"] >= cell["expected"] for cell in cells)
            print(f"| {t} | " + " | ".join(fmt(cell[metric], cell["n"] >= cell["expected"]) for cell in cells)
                  + f" | {fmt(avg, all_complete)} |")

    print("\n## episodes per cell and outcomes\n")
    for t in tags:
        n_total = sum(cell["n"] for cell in results[t].values())
        n_expected = sum(cell["expected"] for cell in results[t].values())
        print(f"### {t} ({n_total}/{n_expected} episodes)")
        for (qt, c), cell in results[t].items():
            mark = "" if cell["n"] >= cell["expected"] else f"  [INCOMPLETE {cell['n']}/{cell['expected']}]"
            print(f"- {qt} {c}: n={cell['n']} success={cell['success']} {cell['outcomes']}{mark}")
            for f in cell["infra_files"]:
                print(f"    infra failure, re-run: {f}")

    out = args.output_json or args.results_dir / "summary.json"
    out.write_text(json.dumps({t: {f"{qt}_{c}": v for (qt, c), v in r.items()} for t, r in results.items()},
                              indent=2, ensure_ascii=False))
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
