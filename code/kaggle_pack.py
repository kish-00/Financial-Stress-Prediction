"""
kaggle_pack.py — build the Kaggle dataset zip that carries the repo snapshot.

Usage (from the repo root):
    python code/kaggle_pack.py --out kaggle/dataset

This produces:

  kaggle/dataset/
    zindi-repo.zip        code/, Data/, outputs/, outputs_gpu/, colab/
    dataset-metadata.json (edit the `id` username before creating the dataset)

The zip is built from `git ls-files` so it contains exactly what is committed
on the branch — no .git, no .venv, no untracked checkout dirs, no *.zip.

After the first run:

  kaggle datasets create -p kaggle/dataset            # one time
  kaggle datasets version -p kaggle/dataset -m round5  # every round
  python colab/make_notebook.py --platform kaggle --user <your-username>
  kaggle kernels push -p kaggle
  kaggle kernels output <your-username>/zindi-round5 -p outputs_gpu_r5
"""
from __future__ import annotations

import argparse
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "kaggle" / "dataset"


def tracked_files() -> list[Path]:
    """Files committed on the current branch (excludes .git, .venv, zips)."""
    out = subprocess.run(
        ["git", "ls-files", "--", "code", "Data", "outputs", "outputs_gpu",
         "colab", "docs", "README.md"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    files = [ROOT / line for line in out.stdout.splitlines() if line.strip()]
    # drop anything that isn't a regular file (defensive)
    return [f for f in files if f.is_file()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DIR),
                    help="output directory for the dataset zip + metadata")
    ap.add_argument("--user", default="kaggle-username",
                    help="Kaggle username used in dataset-metadata.json id")
    args = ap.parse_args()

    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)

    files = tracked_files()
    print(f"packaging {len(files)} committed files")

    zip_path = dest / "zindi-repo.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(files):
            arcname = f.relative_to(ROOT)
            zf.write(f, arcname)
    size_mb = zip_path.stat().st_size / 1e6
    print(f"wrote {zip_path} ({size_mb:.1f} MB)")

    meta = {
        "id": f"{args.user}/zindi-repo",
        "title": "Zindi Financial Stress Prediction — repo snapshot",
        "licenses": [{"name": "CC0-1.0"}],
        "description": "Code, data, and prior GPU artefacts for the Financial "
                       "Stress Prediction challenge round 5.",
    }
    (dest / "dataset-metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n")
    print(f"wrote {dest / 'dataset-metadata.json'} "
          f"(edit the `id` username to match yours)")
    print()
    print("Next:")
    print(f"  kaggle datasets create -p {dest}          # one time")
    print(f"  kaggle datasets version -p {dest} -m round5   # each round")
    print(f"  python colab/make_notebook.py --platform kaggle --user {args.user}")
    print(f"  kaggle kernels push -p kaggle")


if __name__ == "__main__":
    main()
