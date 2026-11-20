"""
Turn a v6 ablation report into a validated list of window-feature parts.

This module is the single source of truth for that decision.  The ablation
script (`code/v6_ablation.py`) prints the decision, and the Colab notebook
(`colab/make_notebook_r11.py`) asserts the same decision from the committed
report, so the two can never disagree.

Decision rule
-------------
1. Every comparison is made in the *final* feature context
   (v3 + interact + interact3), paired by seed and fold assignment.
2. A candidate part set is admitted only if its measured variant improves the
   comp proxy (0.6*LogLoss + 0.4*(1-AUC), lower is better) on EVERY seed.
3. The candidate sets are the union of all four parts and the union of the
   individually admitted parts.  A set is never admitted on the strength of
   its members' individual deltas alone: the union has to be measured.

So the possible outcomes are:

    all four parts, measured by `all+interact+interact3`;
    a subset, measured by `selected+interact+interact3`;
    no parts at all, when no measured set clears every seed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REFERENCE_VARIANT = "base+interact+interact3"
FULL_VARIANT = "all+interact+interact3"
SELECTED_VARIANT = "selected+interact+interact3"
PARTS = ["months", "splits", "mom", "vol"]


def load_report(path) -> list[dict]:
    """Load the ablation report written by `code/v6_ablation.py`."""
    path = Path(path)
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = data.get("results", [])
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of variant records")
    return data


def by_name(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for row in rows:
        name = row.get("name")
        if name:
            out[str(name)] = row
    return out


def runs_by_seed(row: dict) -> dict[int, dict]:
    return {int(r["seed"]): r for r in row.get("runs", []) if "seed" in r}


def _delta_map(reference: dict, candidate: dict) -> dict[int, float]:
    """comp(reference) - comp(candidate) per seed (positive is better)."""
    ref_runs = runs_by_seed(reference)
    cand_runs = runs_by_seed(candidate)
    seeds = sorted(set(ref_runs) & set(cand_runs))
    return {
        seed: float(ref_runs[seed]["comp"] - cand_runs[seed]["comp"])
        for seed in seeds
    }


def part_deltas(rows: list[dict]) -> dict[str, dict[int, float]]:
    """Per-part comp improvement over the final-context reference."""
    index = by_name(rows)
    reference = index.get(REFERENCE_VARIANT)
    if reference is None:
        return {}
    out: dict[str, dict[int, float]] = {}
    for part in PARTS:
        candidate = index.get(f"target+{part}")
        if candidate is None:
            continue
        out[part] = _delta_map(reference, candidate)
    return out


def admitted_parts(rows: list[dict]) -> list[str]:
    """Parts whose measured variant improves the reference on every seed."""
    deltas = part_deltas(rows)
    return [
        part for part in PARTS
        if deltas.get(part) and all(v > 0 for v in deltas[part].values())
    ]


def decide(rows: list[dict]) -> dict:
    """The validated part list plus the evidence behind it."""
    index = by_name(rows)
    reference = index.get(REFERENCE_VARIANT)
    if reference is None:
        raise ValueError(
            f"the ablation report has no {REFERENCE_VARIANT!r} reference"
        )

    deltas = part_deltas(rows)
    individually = admitted_parts(rows)
    report = {
        "reference_variant": REFERENCE_VARIANT,
        "part_deltas": {k: {str(s): v for s, v in d.items()}
                        for k, d in deltas.items()},
        "individually_admitted_parts": individually,
        "validated_parts": [],
        "source_variant": None,
        "passed": False,
        "reason": "",
    }

    full = index.get(FULL_VARIANT)
    if full is not None:
        full_delta = _delta_map(reference, full)
        report["full_set_delta"] = {str(s): v for s, v in full_delta.items()}
        if full_delta and all(v > 0 for v in full_delta.values()):
            report.update(
                validated_parts=list(PARTS),
                source_variant=FULL_VARIANT,
                passed=True,
                reason="the union of all four parts improves every seed",
            )
            return report

    selected = index.get(SELECTED_VARIANT)
    if selected is not None:
        selected_delta = _delta_map(reference, selected)
        report["selected_set_delta"] = {
            str(s): v for s, v in selected_delta.items()
        }
        if selected_delta and all(v > 0 for v in selected_delta.values()):
            parts = list(selected.get("parts") or individually)
            report.update(
                validated_parts=parts,
                source_variant=SELECTED_VARIANT,
                passed=True,
                reason=(f"the measured union {parts} improves every seed"),
            )
            return report

    report["reason"] = (
        "no measured part set improves the final-context reference on every "
        "seed; the final model keeps the v4 feature context"
    )
    return report


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="outputs/v6_ablation.json")
    args = ap.parse_args()
    report = decide(load_report(args.report))
    print(json.dumps(report, indent=2))
    print(f"\nvalidated parts: {report['validated_parts']}")
    print(f"reason: {report['reason']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
