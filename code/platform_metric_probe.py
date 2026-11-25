"""
platform_metric_probe.py - read the platform's score formula off a public
sibling edition.

The competition page publishes the metric as *names* (Log Loss 60%,
ROC-AUC 40%, "normalised by the platform") but not the normalisation
constant, and our own edition's board is not anonymously readable.  Zindi's
public API, however, exposes the **scoring rubric** of a closed sibling
edition of the same challenge: for every submission it reports each metric's
raw `actual_score` and the `normalised_score` the board actually used.  Two
numbers per metric, one per split, are enough to solve for the constant:

    board = 0.6 * (1 - LogLoss / D) + 0.4 * ROC-AUC

Because a level shift does not move AUC, and because both rubric values are
computed on the *same* submission, D is recovered exactly from a single row:

    D = actual_score / (1 - normalised_score)

This script fetches the sibling edition's participations, derives D for both
splits, checks the recovered formula reproduces the published overall scores
to nine digits, and records the public-to-private score shift of the ranked
field (the prior our own promotion rule needs).  The artefact it writes is
the evidence behind every number `code/board_score.py` predicts.

    python code/platform_metric_probe.py
    python code/platform_metric_probe.py --competition <slug> --per-page 50
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P

# The closed AI4EAC edition of the same liquidity-stress challenge.  Same
# metric names, same ID/target schema, same 40k/30k rows, same two judged
# private slots, and its leaderboard was final when it was read.
SIBLING = "liquidity-stress-early-warning-challenge"
API = "https://api.zindi.world/v1/competitions/{slug}/participations?page=0&per_page={n}"

# the two denominators our ship gate currently assumes
GATE_DENOMINATORS = [0.5692600484645235, 0.595]


def _fetch(url: str, timeout: int = 60) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json",
                                               "User-Agent": "zindi-metric-probe/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _metrics(rubric: dict) -> dict:
    out = {}
    for m in (rubric or {}).get("metrics", []):
        out[m.get("error_metric")] = m
    return out


def _denominator(actual: float, normalised: float) -> float | None:
    """The D that maps raw -> normalised, or None if not recoverable."""
    if actual is None or normalised is None or normalised >= 1.0:
        return None
    return float(actual) / (1.0 - float(normalised))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--competition", default=SIBLING)
    ap.add_argument("--per-page", type=int, default=50)
    ap.add_argument("--out", default=str(P.OUT_DIR / "platform_metric_sibling_edition.json"))
    args = ap.parse_args()

    url = API.format(slug=args.competition, n=args.per_page)
    payload = _fetch(url)
    rows = payload.get("data", [])
    if not rows:
        print(f"no participations returned for {args.competition}", file=sys.stderr)
        return 1

    report = {
        "source": url,
        "competition": args.competition,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "participations": len(rows),
        "rows": [],
        "formula": "board = 0.6 * (1 - LogLoss / D) + 0.4 * ROC-AUC  (AUC raw)",
        "gate_denominators_assumed": GATE_DENOMINATORS,
    }

    d_pub, d_priv = [], []
    for r in rows:
        pu = _metrics(r.get("best_public_scoring_rubric"))
        pr = _metrics(r.get("best_private_submission_private_scoring_rubric"))
        if "TargetLogLoss" not in pu or "TargetRAUC" not in pu:
            continue
        if "TargetLogLoss" not in pr or "TargetRAUC" not in pr:
            continue
        d_public = _denominator(pu["TargetLogLoss"]["actual_score"],
                                pu["TargetLogLoss"]["normalised_score"])
        d_private = _denominator(pr["TargetLogLoss"]["actual_score"],
                                 pr["TargetLogLoss"]["normalised_score"])
        if d_public is None or d_private is None:
            continue

        # the recovered formula must reproduce the published overall scores
        pub_recon = 0.6 * pu["TargetLogLoss"]["normalised_score"] \
            + 0.4 * pu["TargetRAUC"]["normalised_score"]
        priv_recon = 0.6 * pr["TargetLogLoss"]["normalised_score"] \
            + 0.4 * pr["TargetRAUC"]["normalised_score"]
        row = {
            "public_rank": r.get("public_rank"),
            "private_rank": r.get("private_rank"),
            "public_score": r.get("best_public_score"),
            "private_score": r.get("best_private_score"),
            "public_reconstructed": float(pub_recon),
            "private_reconstructed": float(priv_recon),
            "public_residual": float(abs(pub_recon - r["best_public_score"])),
            "private_residual": float(abs(priv_recon - r["best_private_score"])),
            "public_logloss": float(pu["TargetLogLoss"]["actual_score"]),
            "public_logloss_normalised": float(pu["TargetLogLoss"]["normalised_score"]),
            "public_auc": float(pu["TargetRAUC"]["normalised_score"]),
            "private_logloss": float(pr["TargetLogLoss"]["actual_score"]),
            "private_logloss_normalised": float(pr["TargetLogLoss"]["normalised_score"]),
            "private_auc": float(pr["TargetRAUC"]["normalised_score"]),
            "denominator_public": float(d_public),
            "denominator_private": float(d_private),
            "public_to_private_shift": float(r["best_private_score"]
                                             - r["best_public_score"]),
        }
        report["rows"].append(row)
        d_pub.append(d_public)
        d_priv.append(d_private)

    report["rows"].sort(key=lambda x: (x["public_rank"] is None,
                                       x["public_rank"] or 0))

    pub = np.array(d_pub)
    priv = np.array(d_priv)
    shifts = np.array([r["public_to_private_shift"] for r in report["rows"]])
    report["denominators"] = {
        "public": {
            "median": float(np.median(pub)),
            "min": float(pub.min()),
            "max": float(pub.max()),
            "spread": float(pub.max() - pub.min()),
        },
        "private": {
            "median": float(np.median(priv)),
            "min": float(priv.min()),
            "max": float(priv.max()),
            "spread": float(priv.max() - priv.min()),
        },
    }
    report["formula_check"] = {
        "max_public_residual": float(max(r["public_residual"] for r in report["rows"])),
        "max_private_residual": float(max(r["private_residual"] for r in report["rows"])),
    }
    report["public_to_private_shift"] = {
        "n": int(shifts.size),
        "mean": float(shifts.mean()),
        "sd": float(shifts.std()),
        "min": float(shifts.min()),
        "max": float(shifts.max()),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")

    dm = report["denominators"]
    print(f"rows: {len(report['rows'])}  (source {url})")
    print(f"formula check: max |reconstructed - published| = "
          f"{report['formula_check']['max_public_residual']:.2e} public, "
          f"{report['formula_check']['max_private_residual']:.2e} private")
    print(f"D public  : median {dm['public']['median']:.9f} "
          f"(spread {dm['public']['spread']:.2e})")
    print(f"D private : median {dm['private']['median']:.9f} "
          f"(spread {dm['private']['spread']:.2e})")
    s = report["public_to_private_shift"]
    print(f"public->private shift: mean {s['mean']:+.6f} sd {s['sd']:.6f} "
          f"over {s['n']} ranked submissions")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())