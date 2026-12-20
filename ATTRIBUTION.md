# Attribution and licensing

This repository contains three different kinds of material with different
terms. Please respect all of them.

## 1. Original code and documentation — MIT

The pipeline code under `code/`, the experiment notes in `docs/`, the
reproducibility scripts, the Colab/Kaggle notebooks and this repository's
README are original work by **kish-00** and are licensed under the **MIT
License** (`LICENSE`, Copyright © 2026 kish-00).

## 2. Competition data — CC BY-SA 4.0 (not MIT)

`Data/Train.csv`, `Data/Test.csv`, `Data/SampleSubmission.csv`,
`Data/data_dictionary.csv`, `Data/StarterNotebook.ipynb`, the duplicate copy
under `financial_stress_baseline/data/`, and any outputs derived from them
(features, OOF predictions, model artefacts and submissions) come from the
Zindi **Financial Stress Prediction Challenge (October Edition)**:

<https://zindi.africa/competitions/financial-stress-prediction-challenge-2026-10-09>

The competition data is made available under the Creative Commons
**Attribution-ShareAlike 4.0 International** licence:

<https://creativecommons.org/licenses/by-sa/4.0/>

Copyright in the data belongs to **Zindi and the competition organisers**. It
is attributed here as required by that licence. The data and its derivatives
are **not** relicensed under MIT by `LICENSE`; share-alike terms continue to
apply to them.

## 3. Third-party reference material — linked, not vendored

The public repository
[Izzytech254/Financial-Stress-Prediction](https://github.com/Izzytech254/Financial-Stress-Prediction)
(immutable commit `a8c5a355c947aab777a029be303b7192a44541f3`, dated 21 Nov
2026) was used as a published third-party reference during rounds 12–13. Its
submission vectors and reports supplied the hash-pinned external evidence
summarised in `outputs/transfer_table_external_a8c5a35.json`,
`outputs/round16_public_ceiling.json`, `RESEARCH.md` and `docs/CLOSED_LEADS.md`.

That upstream repository carries **no explicit licence**, so its verbatim
files are **not redistributed here**. Only our own derived measurements and
SHA-256 pins remain. For reproduction, `python code/fetch_external_cache.py`
fetches the pinned files into a git-ignored local cache and verifies every
digest; the test suite invokes it automatically. Consult the upstream
repository directly if you need the original vectors. Credit for that source
belongs to its author.

## 4. Names, badges and certificate

"Zindi", the Zindi logo, the certificate design and the challenge name remain
the property of Zindi. The file `outputs/final_certificate_kish-00_redacted.png`
is a verification copy of a certificate issued to this participant: the avatar
(an unrelated photograph with a name placard) and the QR code are masked with
solid fill, a "kish-00 - verification copy" watermark is added, and metadata
is stripped. The unredacted original is not published.
