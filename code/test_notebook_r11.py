"""Contract tests for the round-11 Colab notebook.

The notebook is generated code that nobody executes before it reaches
Colab, so these checks catch the mistakes that are cheap here and expensive
there: a stale build stamp, a reference to a module that does not exist, a
board file name that the validator does not know, or a cell that does not
compile.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

NOTEBOOK = ROOT / "colab" / "run_colab_r11.ipynb"
BUILD_FILE = ROOT / "colab" / "notebook_build_r11.txt"

# scripts the notebook runs as subprocesses (matched on their path)
REQUIRED_SCRIPTS = [
    "code/tune.py",
    "code/structural_lgb.py",
    "code/seed_avg.py",
    "code/ship_gate.py",
    "code/blend_rmse.py",
    "code/check_submission.py",
]

# modules the notebook imports (matched on their import statement)
REQUIRED_IMPORTS = [
    "import v6_decision as VD",
    "import fev6",
    "import pipeline as P",
    "import models as M",
]

# files the notebook depends on but does not run itself
REQUIRED_FILES = REQUIRED_SCRIPTS + [
    "code/v6_decision.py",
    "code/v6_ablation.py",
    "code/fev6.py",
    "outputs/v6_ablation.json",
]

BOARD_FILES = [
    "submission_r11_format_control.csv",
    "submission_r11_structural_alone.csv",
    "submission_r11_structural_gated.csv",
    "submission_r11_structural_spare.csv",
]


def main() -> int:
    assert NOTEBOOK.exists(), f"missing {NOTEBOOK}"
    assert BUILD_FILE.exists(), f"missing {BUILD_FILE}"

    nb = json.loads(NOTEBOOK.read_text())
    cells = nb["cells"]
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert code_cells, "the notebook has no code cells"

    sources = ["".join(c["source"]) for c in cells]
    joined = "\n".join(sources)

    # every code cell must be valid Python
    for src in ["".join(c["source"]) for c in code_cells]:
        if not src.strip():
            continue
        # shell magics are stripped the same way make_notebook.py does
        lines = [ln for ln in src.splitlines()
                 if not ln.lstrip().startswith(("!", "%"))]
        ast.parse("\n".join(lines))

    # the build stamp in the notebook must match the committed stamp
    build = BUILD_FILE.read_text().strip()
    assert build, "the build stamp file is empty"
    assert f'BUILD = "{build}"' in joined, (
        f"the notebook does not carry the committed build stamp {build!r}")

    # the notebook may only depend on files that exist
    for path in REQUIRED_FILES:
        assert (ROOT / path).exists(), f"the notebook needs {path}"

    # and it must call the scripts it depends on
    for script in REQUIRED_SCRIPTS:
        assert script in joined, f"the notebook never calls {script}"
    for statement in REQUIRED_IMPORTS:
        assert statement in joined, f"the notebook never does `{statement}`"

    # the four board files
    for name in BOARD_FILES:
        assert name in joined, f"the notebook never writes {name}"

    # the submission contract: one target column, not the sibling edition's two.
    # (The markdown may name the sibling schema to say it is rejected, so the
    # negative check looks at the code cells - the only place a file is built.)
    assert "ID,Target" in joined, (
        "the notebook never states the October ID,Target contract")
    code_joined = "\n".join("".join(c["source"]) for c in cells
                            if c["cell_type"] == "code")
    assert "TargetLogLoss" not in code_joined and "Target RAUC" not in code_joined, (
        "the notebook's code still builds the sibling edition's three-column "
        "schema, which the October board rejects")
    assert "write_submission" in code_joined, (
        "the notebook does not write board files through P.write_submission")

    # the exact gate parameters
    for token in ["GATE_SEEDS", "FRESH_SEEDS", "NORMALIZATION_DENOMINATORS",
                  "MIN_GAIN", "--min-gain", "--calibrate", "poly3"]:
        assert token in joined, f"the notebook lost {token}"

    # the gate and the shipped blend must use the same pipeline
    assert '"--combiner", "prob"' in joined, "the final blend is not prob"
    assert joined.count('"--calibrate", "poly3"') >= 2, (
        "the gate and the final blend must both use the poly3 calibrator")

    print(f"notebook tests: OK ({len(cells)} cells, build {build})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
