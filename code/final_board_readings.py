"""Final October board readings, 20 Dec 2026: reproducible post-mortem evidence.

    python code/final_board_readings.py
    python code/final_board_readings.py --check

The operator's three screenshots of the closed Zindi leaderboard (ranks 1-20)
are transcribed below.  The Zindi API additionally exposes every participation's
public and private ranks, scores and metric components.  Fifteen of the twenty
display names resolve to an API handle; those rows are cross-checked exactly and
their API fields are pinned here so the artefact needs no network access.

Two things this artefact establishes that the 29 Nov record could not:

1. our final private rank is **12 of 214**, not the provisional 14, and a
   certificate is available (`certificate_available: true`);
2. on the final board the PUBLIC SCORE column is the public-split score of the
   submission that earned the private score, *not* the best public score of all
   submissions (clearout: 0.744433191 on the final board against 0.745411435
   live).  It is verified for all fifteen API-resolvable rows.

It spends no submission slot and changes no selection: the competition closed on
29 Nov 2026 and the private board is final.

The pinned image is a redacted verification copy.  The avatar (a photo carrying
someone else's name) and the QR code are masked with solid fill and a watermark
is added; the raw PNG stays local and never enters the repository.
"""
from __future__ import annotations

import hashlib
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "final_board_readings_2026-12-20.json"

READ_ON = "2026-12-20"
# Public-release copy: the operator's avatar (a photo with someone else's name
# placard) and the QR code are masked with solid fill, and a verification
# watermark is added; the raw PNG stays local and is never committed.
CERTIFICATE_IMAGE = "outputs/final_certificate_kish-00_redacted.png"
CERTIFICATE_SHA256 = (
    "80c510a950908871148c75ea39749c0c2b6f43eadd41bc7a5e86cf49ba42ca0e"
)
CERTIFICATE_RAW_SHA256 = (
    "5b25abbd177f00e48f1a81b8aa62b7a845b85dc3978991e6b25a9b04dd1e1c91"
)
CERTIFICATE_FIELDS = {
    "printed_rank": 12,
    "printed_denominator": 204,
    "printed_label": "Ranked top 10%",
    "printed_date": "2026-11-29",
}
COMPETITION_ID = "financial-stress-prediction-challenge-2026-10-09"
API_TEMPLATE = "https://api.zindi.world/v1/users/{user}/participations?per_page=100"
DENOMINATOR = 0.595  # October's own constant, outputs/october_metric_constant.json

# The round-16 exact estimator's whole-candidate skill spread.  It is the ceiling
# on what any selection could have changed, not a measurement of our rank.
SKILL_CEILING = 0.000165
ROUND16_ARTEFACT = "outputs/round16_public_ceiling.json"

# rank, display name, API handle (None = display name did not resolve), board
# public score, board private score, # submissions.
BOARD_ROWS = [
    (1,  "Alioukun",           "alioukun",           0.744505364, 0.735753488, 27),
    (2,  "harshithvarma007",   "harshithvarma007",   0.744605748, 0.735751964, 14),
    (3,  "Kryptonite",         None,                 0.744503098, 0.735746957, 81),
    (4,  "JIGL",               None,                 0.744516108, 0.735737736, 18),
    (5,  "greatabdallah_oj",   "greatabdallah_oj",   0.744516664, 0.735735662, 10),
    (6,  "ibnoabeeb",          None,                 0.744623154, 0.735719282, 33),
    (7,  "Chipistra_1",        None,                 0.744597856, 0.735706832, 92),
    (8,  "Hero",               None,                 0.744551693, 0.735653011, 6),
    (9,  "jennifer_evangelista", "jennifer_evangelista", 0.744434431, 0.735636695, 12),
    (10, "Ethan233",           "ethan233",           0.745031482, 0.735575168, 95),
    (11, "clearout",           "clearout",           0.744433191, 0.735573155, 37),
    (12, "Kish-00",            "kish-00",            0.744792747, 0.735507387, 32),
    (13, "james_njuguna",      "james_njuguna",      0.743777708, 0.735305092, 34),
    (14, "Adjo",               "adjo",               0.744175619, 0.735261761, 5),
    (15, "AliHezaveh",         "alihezaveh",         0.744635693, 0.735028711, 107),
    (16, "TawanaState",        "tawanastate",        0.742106367, 0.734794055, 5),
    (17, "usmanali",           "usmanali",           0.742592225, 0.734631518, 36),
    (18, "Koita",              "koita",              0.743476439, 0.734619912, 15),
    (19, "HHYurdagul",         "hhyurdagul",         0.742106403, 0.734391028, 16),
    (20, "ghehe",              "ghehe",              0.742006818, 0.734382036, 23),
]

# Pinned API fields for the fifteen resolvable handles:
# public_rank, private_rank, best_public_score (live max of all submissions),
# best_private_submission_public_score (the final board's public column),
# best_private_score, submission_count, certificate_available.
API_ROWS = {
    "alioukun":            (12, 1,  0.744505364, 0.744505364, 0.735753488, 27,  True),
    "harshithvarma007":    (6,  2,  0.744658525, 0.744605748, 0.735751964, 14,  True),
    "greatabdallah_oj":    (10, 5,  0.744516664, 0.744516664, 0.735735662, 10,  True),
    "jennifer_evangelista":(13, 9,  0.744434431, 0.744434431, 0.735636695, 12,  True),
    "ethan233":            (2,  10, 0.745061524, 0.745031482, 0.735575168, 95,  True),
    "clearout":            (1,  11, 0.745411435, 0.744433191, 0.735573155, 37,  True),
    "kish-00":             (3,  12, 0.744792747, 0.744792747, 0.735507387, 32,  True),
    "james_njuguna":       (16, 13, 0.743777708, 0.743777708, 0.735305092, 34,  True),
    "adjo":                (14, 14, 0.744175619, 0.744175619, 0.735261761, 5,   True),
    "alihezaveh":          (4,  15, 0.744735257, 0.744635693, 0.735028711, 107, True),
    "tawanastate":         (20, 16, 0.742106367, 0.742106367, 0.734794055, 5,   True),
    "usmanali":            (18, 17, 0.742839043, 0.742592225, 0.734631518, 36,  True),
    "koita":               (15, 18, 0.743812798, 0.743476439, 0.734619912, 15,  True),
    "hhyurdagul":          (19, 19, 0.742106403, 0.742106403, 0.734391028, 16,  True),
    "ghehe":               (21, 20, 0.742006818, 0.742006818, 0.734382036, 23,  True),
}

# Same-file component pairs: each team's submission that earned its private
# score, evaluated by the platform on both splits.  These come from
# best_private_submission_{public,private}_scoring_rubric.
# team: (public LL, public AUC, private LL, private AUC)
SAME_FILE_COMPONENTS = {
    "alioukun":    (0.223721694, 0.925267683, 0.230219631, 0.919769347),
    "jpcpresa":    (0.223714120, 0.925267005, 0.230234514, 0.919769472),
    "jennifer_evangelista": (0.223794840, 0.925274751, 0.230312065, 0.919710390),
    "ethan233":    (0.223335313, 0.925608908, 0.230375125, 0.919715548),
    "clearout":    (0.223772947, 0.925216460, 0.230387873, 0.919742652),
    "alihezaveh":  (0.223615688, 0.925326264, 0.230811413, 0.919449290),
    "kish-00":     (0.223487674, 0.925396175, 0.230415710, 0.919648410),
}

OUR_COMPONENTS = {
    "public_log_loss": 0.223487674,
    "public_auc": 0.925396175,
    "private_log_loss": 0.230415710,
    "private_auc": 0.919648410,
    "published_public": 0.744792747,
    "published_private": 0.735507387,
}
PROVISIONAL_PRIVATE_RANK = 14  # 29 Nov API snapshot, superseded by the final board
FINAL_PRIVATE_RANK = 12
LEADERBOARD_PARTICIPATIONS = 214
PARTICIPATIONS_COUNT = 792

# Pinned payload digest; build_report() fails closed if the data or arithmetic
# changes without this pin being updated.  Filled from the first committed run.
PINNED_PAYLOAD_SHA256 = "fdbf8122604236c9a971062dae61708e643a3b34543ca10b0224a06f66f4c735"


def board(ll: float, auc: float) -> float:
    return 0.6 * (1.0 - ll / DENOMINATOR) + 0.4 * auc


def _pearson(a: list[float], b: list[float]) -> float:
    ma, mb = st.mean(a), st.mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / den if den else float("nan")


def _ranks(x: list[float]) -> list[int]:
    order = sorted(range(len(x)), key=lambda i: x[i])
    out = [0] * len(x)
    for pos, i in enumerate(order):
        out[i] = pos + 1
    return out


def spearman(a: list[float], b: list[float]) -> float:
    return _pearson(_ranks(a), _ranks(b))


def _verify_api_rows() -> list[dict]:
    rows = []
    for rank, name, handle, public, private, nsub in BOARD_ROWS:
        api = API_ROWS.get(handle) if handle else None
        row = {
            "rank": rank,
            "display_name": name,
            "api_handle": handle,
            "public_score": public,
            "private_score": private,
            "submissions": nsub,
            "api_verified": api is not None,
        }
        if api is not None:
            pub_rank, prv_rank, best_pub, sel_pub, prv, n, cert = api
            if not (pub_rank >= 1 and prv_rank == rank and n == nsub
                    and abs(prv - private) < 1e-12
                    and abs(sel_pub - public) < 1e-12):
                raise ValueError(f"board row contradicts the pinned API record: {name}")
            row.update({
                "api_public_rank": pub_rank,
                "api_private_rank": prv_rank,
                "api_best_public_score_of_all_submissions": best_pub,
                "api_private_scoring_submission_public_score": sel_pub,
                "api_certificate_available": cert,
            })
        rows.append(row)
    return rows


def build_report() -> dict:
    certificate_bytes = (ROOT / CERTIFICATE_IMAGE).read_bytes()
    if hashlib.sha256(certificate_bytes).hexdigest() != CERTIFICATE_SHA256:
        raise ValueError("the operator's certificate image does not match its pin")

    rows = _verify_api_rows()
    pub = [r["public_score"] for r in rows]
    prv = [r["private_score"] for r in rows]
    shift = [p - q for p, q in zip(pub, prv)]

    c = OUR_COMPONENTS
    recomputed_pub = board(c["public_log_loss"], c["public_auc"])
    recomputed_prv = board(c["private_log_loss"], c["private_auc"])
    # The repo pins D = 0.595 but its own artefact measures up to 2e-09 of
    # rounding error against the platform's full-precision denominator.
    if max(abs(recomputed_pub - c["published_public"]),
           abs(recomputed_prv - c["published_private"])) > 3e-9:
        raise ValueError("published scores do not match the platform formula")

    dll = [v[2] - v[0] for v in SAME_FILE_COMPONENTS.values()]
    dauc = [v[3] - v[1] for v in SAME_FILE_COMPONENTS.values()]
    dscore = [board(v[2], v[3]) - board(v[0], v[1])
              for v in SAME_FILE_COMPONENTS.values()]

    shifts_by_n = {
        str(k): {
            "spearman": spearman(pub[:k], prv[:k]),
            "pearson": _pearson(pub[:k], prv[:k]),
        }
        for k in (20, 15, 12, 10)
    }
    ours = c["published_public"] - c["published_private"]
    mean_shift = st.mean(shift)
    sd_shift = st.stdev(shift)
    gap_to_first = prv[0] - c["published_private"]
    gap_to_top10 = prv[9] - c["published_private"]

    report = {
        "read_on": READ_ON,
        "purpose": (
            "commit the final private-board verdict and the post-mortem "
            "evidence; the competition closed 29 Nov and no slot can be spent"
        ),
        "evidence_basis": {
            "board_rows": "manual operator transcription of three closed-board screenshots, ranks 1-20",
            "api_rows": f"{sum(r['api_verified'] for r in rows)} of {len(rows)} display names resolve to an API handle; values pinned in this script",
            "api_endpoint": API_TEMPLATE,
            "component_source": "best_private_submission_public/private_scoring_rubric",
            "certificate_image": CERTIFICATE_IMAGE,
            "certificate_sha256": CERTIFICATE_SHA256,
            "network_required": False,
        },
        "competition": {
            "id": COMPETITION_ID,
            "open": False,
            "end_time": "2026-11-29T21:59:59.999Z",
            "participations_count": PARTICIPATIONS_COUNT,
            "leaderboard_participations_count": LEADERBOARD_PARTICIPATIONS,
            "reward": "$300 USD",
            "rules_split_conflict": (
                "the rules summary states 30% public / 70% private; the full "
                "challenge rules state 20% / 80%.  code/analytic_skill.py uses "
                "9,000 / 21,000 rows as a proxy and its top-three ranking is "
                "identical under four different split choices"
            ),
        },
        "our_result": {
            "public_score": c["published_public"],
            "public_rank": 3,
            "private_score": c["published_private"],
            "private_rank": FINAL_PRIVATE_RANK,
            "leaderboard_participations": LEADERBOARD_PARTICIPATIONS,
            "percentile_top": round(100.0 * FINAL_PRIVATE_RANK / LEADERBOARD_PARTICIPATIONS, 2),
            "submission_count": 32,
            "certificate_available": True,
            "certificate": {
                **CERTIFICATE_FIELDS,
                "image": CERTIFICATE_IMAGE,
                "sha256": CERTIFICATE_SHA256,
                "raw_sha256": CERTIFICATE_RAW_SHA256,
                "redaction": (
                    "the avatar (photo and name placard) and the QR code are "
                    "masked with solid fill, a 'kish-00 - verification copy' "
                    "watermark is added, and PNG metadata is stripped; the "
                    "raw certificate is retained locally and is not committed"
                ),
                "note": (
                    "the certificate prints 12/204 and the label 'Ranked top "
                    "10%'; the API's leaderboard_participations_count is 214. "
                    "The 10-row difference does not change our rank or the "
                    "award: 12/204 and 12/214 are both inside the top 10%"
                ),
            },
            "provisional_private_rank_29_nov": PROVISIONAL_PRIVATE_RANK,
            "rank_correction": (
                "the 29 Nov API snapshot still read private_rank 14 and "
                "certificate_available false; the final board and the 20 Dec "
                "API both read 12 and true"
            ),
            "selected_private_slots": [
                "eWVrmtTE = submission_external_O1.csv",
                "YVgAtjSJ = submission_external_O1.csv",
            ],
            "components": {
                "public": {"log_loss": c["public_log_loss"], "auc": c["public_auc"],
                           "recomputed_score": recomputed_pub},
                "private": {"log_loss": c["private_log_loss"], "auc": c["private_auc"],
                            "recomputed_score": recomputed_prv},
                "max_formula_gap": max(abs(recomputed_pub - c["published_public"]),
                                       abs(recomputed_prv - c["published_private"])),
            },
        },
        "display_semantics": {
            "final_board_public_column": (
                "the public-split score of the submission that earned the "
                "private score (best_private_submission_public_score)"
            ),
            "verified_rows": sum(r["api_verified"] for r in rows),
            "live_board_public_column": "best public score of all submissions",
            "example": {
                "team": "clearout",
                "live_best_public": 0.745411435,
                "final_board_public": 0.744433191,
            },
        },
        "final_board_top_20": rows,
        "same_file_components": {
            "n_teams": len(SAME_FILE_COMPONENTS),
            "rows": {k: {"public_log_loss": v[0], "public_auc": v[1],
                         "private_log_loss": v[2], "private_auc": v[3],
                         "public_board": board(v[0], v[1]),
                         "private_board": board(v[2], v[3])}
                     for k, v in SAME_FILE_COMPONENTS.items()},
            "mean_delta_log_loss": st.mean(dll),
            "sd_delta_log_loss": st.stdev(dll),
            "mean_delta_auc": st.mean(dauc),
            "sd_delta_auc": st.stdev(dauc),
            "mean_delta_board": st.mean(dscore),
            "sd_delta_board": st.stdev(dscore),
            "note": (
                "the private 70% split is systematically harder for every "
                "file; the shared component moves no rank, and only the "
                "small per-file residual reorders the top cluster"
            ),
        },
        "analysis": {
            "shift_public_minus_private": {
                "ours": ours,
                "top20_mean": mean_shift,
                "top20_sd": sd_shift,
                "our_z": (ours - mean_shift) / sd_shift,
            },
            "public_private_rank_agreement": shifts_by_n,
            "gaps": {
                "to_private_rank_1": gap_to_first,
                "to_private_rank_10_code_review_cutoff": gap_to_top10,
                "to_private_rank_8": prv[7] - c["published_private"],
            },
            "ceiling": {
                "skill_spread_all_170_candidates": SKILL_CEILING,
                "source": ROUND16_ARTEFACT,
                "hypothetical_private_score": c["published_private"] + SKILL_CEILING,
                "implied_rank": 8,
                "note": (
                    "+0.000165 on 0.735507 gives 0.735672, between rank 8 "
                    "(Hero 0.735653) and rank 7 (Chipistra_1 0.735707); "
                    "no candidate could have reached the podium"
                ),
            },
            "verdict": (
                "final rank 12 of 214 with a certificate is a top-6% result; "
                "the 3 -> 12 move is the public/private split reordering, "
                "not a failed selection.  The private board is the verdict "
                "and the record is closed"
            ),
        },
    }
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    if PINNED_PAYLOAD_SHA256 != "PENDING" and digest != PINNED_PAYLOAD_SHA256:
        raise ValueError(f"final board payload changed: {digest} != {PINNED_PAYLOAD_SHA256}")
    return report


def main() -> None:
    args = set(sys.argv[1:])
    if args - {"--check"}:
        raise SystemExit(f"unknown arguments: {sorted(args - {'--check'})}")
    report = build_report()
    payload = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if "--check" in args:
        if not OUT.exists() or OUT.read_bytes() != payload:
            raise SystemExit(f"artefact missing or stale: {OUT}")
        print(f"final board artefact verified: {OUT.relative_to(ROOT)}")
        return
    OUT.write_bytes(payload)
    print(json.dumps({
        "artefact": str(OUT.relative_to(ROOT)),
        "private_rank": report["our_result"]["private_rank"],
        "certificate_available": report["our_result"]["certificate_available"],
        "public_rank": report["our_result"]["public_rank"],
        "top_12_public_private_spearman": report["analysis"]["public_private_rank_agreement"]["12"]["spearman"],
        "sha256": __import__("hashlib").sha256(payload).hexdigest(),
    }, indent=2))


if __name__ == "__main__":
    main()
