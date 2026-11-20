"""Tests for the v6 part-admission decision (code/v6_decision.py)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v6_decision as VD

SEEDS = [42, 1337]


def _row(name, parts, families, comps, n_features=100):
    return {
        "name": name,
        "parts": list(parts),
        "families": list(families),
        "n_features": n_features,
        "metric": "comp",
        "folds": 3,
        "seeds": list(SEEDS),
        "runs": [{"seed": s, "comp": c, "logloss": 0.2, "auc": 0.9}
                 for s, c in zip(SEEDS, comps)],
        "mean_comp": sum(comps) / len(comps),
    }


def _rows():
    ref = _row("base+interact+interact3", [], VD.PARTS, [0.176, 0.175])
    rows = [
        _row("base", [], [], [0.177, 0.176]),
        ref,
        _row("target+months", ["months"], VD.PARTS, [0.175, 0.174]),
        _row("target+splits", ["splits"], VD.PARTS, [0.175, 0.174]),
        _row("target+mom", ["mom"], VD.PARTS, [0.177, 0.176]),
        _row("target+vol", ["vol"], VD.PARTS, [0.174, 0.174]),
        _row("all+interact+interact3", VD.PARTS, VD.PARTS, [0.174, 0.173]),
    ]
    return rows


def main() -> int:
    # 1. the full set clears every seed -> all four parts are validated
    rows = _rows()
    decision = VD.decide(rows)
    assert decision["passed"], decision
    assert decision["validated_parts"] == VD.PARTS, decision
    assert decision["source_variant"] == VD.FULL_VARIANT
    assert decision["individually_admitted_parts"] == [
        "months", "splits", "vol"], decision

    # 2. one seed of the full set regresses -> the full set is not admitted
    rows = _rows()
    for r in rows:
        if r["name"] == VD.FULL_VARIANT:
            r["runs"][1]["comp"] = 0.18  # worse than the reference on seed 1337
    decision = VD.decide(rows)
    assert not decision["passed"], decision
    assert decision["validated_parts"] == [], decision
    assert "no measured part set" in decision["reason"]

    # 3. a measured subset clears every seed -> that subset is validated
    rows = _rows()
    for r in rows:
        if r["name"] == VD.FULL_VARIANT:
            r["runs"][1]["comp"] = 0.18
    rows.append(_row(VD.SELECTED_VARIANT, ["months", "splits", "vol"],
                     VD.PARTS, [0.175, 0.174]))
    decision = VD.decide(rows)
    assert decision["passed"], decision
    assert decision["validated_parts"] == ["months", "splits", "vol"], decision
    assert decision["source_variant"] == VD.SELECTED_VARIANT

    # 4. a reference that is missing is an error, not a silent empty result
    try:
        VD.decide([_row("base", [], [], [0.177, 0.176])])
    except ValueError:
        pass
    else:
        raise AssertionError("a missing reference variant was accepted")

    # 5. a part that wins on one seed only is not admitted
    rows = _rows()
    for r in rows:
        if r["name"] == "target+months":
            r["runs"][1]["comp"] = 0.18
    decision = VD.decide(rows)
    assert "months" not in decision["individually_admitted_parts"], decision

    print("v6-decision tests: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
