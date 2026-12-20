# Provenance note (no third-party files vendored)

This directory is intentionally almost empty. Before this repository was made
public it contained a verbatim cache of the public repository
[Izzytech254/Financial-Stress-Prediction](https://github.com/Izzytech254/Financial-Stress-Prediction)
at immutable commit `a8c5a355c947aab777a029be303b7192a44541f3` (21 Nov 2026):
four submission CSVs, a README and the evidence reports.

That upstream repository carries **no licence**, so its verbatim files are not
redistributed here. The files were removed from every reachable commit on
branch `v3` before the visibility change; only this provenance note remains.

What is retained here is our **own** work derived from those public vectors:

- `outputs/external_candidates_izzytech254_a8c5a35.json` — canonical manifest
  pinning the upstream commit, the source-vector SHA-256s and report digests;
- `outputs/transfer_table_external_a8c5a35.json` and
  `outputs/october_metric_constant.json` — our derived transfer/denominator
  measurements;
- `code/external_candidate_evidence.py` — the pinned constants that gate the
  reproduction checks;
- `docs/CLOSED_LEADS.md`, `RESEARCH.md`, `docs/OUTPUTS.md` — the write-up.

If you need the original vectors or reports, run
`python code/fetch_external_cache.py` (or `--check` to verify only). It
downloads exactly the pinned files from the upstream commit into this
directory, verifies every SHA-256, and is invoked automatically by
`code/conftest.py` when the test suite needs them. The cache is ignored by
git, so it is never redistributed. See `ATTRIBUTION.md` and `LICENSE` for the
terms that apply here.
