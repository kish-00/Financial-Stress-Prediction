"""
Fast contract tests for `code/round8_interactions.py`.

The point of Round 8 is that interaction columns are chosen from an explicit
fold-local ranked list, never from the global `outputs/top_feats.json`.  These
tests cover that contract without loading the competition data.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from round8_interactions import (add_interactions, family_slug,
                                 parse_families, INTERACTION_PREFIXES)


def main() -> int:
    df = pd.DataFrame({
        "a": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        "b": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
        "unrelated": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        "cat": ["x", "y", "x", "y", "x", "y"],
    })
    df["cat"] = df["cat"].astype("category")
    levels = {"cat": ["x", "y"]}

    one = add_interactions(df, ["interact"], ["a", "cat"], levels)
    assert any(c.startswith(INTERACTION_PREFIXES) for c in one.columns), \
        "the interaction family produced no interaction columns"
    assert "cat_code" not in one.columns, \
        "private categorical code inputs leaked into the model frame"
    assert "b6_a_x_cat_code" in one.columns, \
        "a generated categorical interaction was dropped by the _code purge"

    # A column outside the explicit fold-local ranked list must never be used to
    # build an interaction.  It is still allowed to appear as a base feature.
    assert all("unrelated" not in c for c in one.columns
               if c.startswith(INTERACTION_PREFIXES)), \
        "an unranked column was used to build an interaction"

    # Explicit ranked lists must make the interaction families deterministic
    # across row subsets: the same columns are produced for any slice.
    ranked = ["a", "b", "cat"]
    train = add_interactions(df, ["interact", "interact2", "interact3"],
                             ranked, levels)
    other = add_interactions(df.iloc[:3], ["interact", "interact2", "interact3"],
                             ranked, levels)
    assert list(train.columns) == list(other.columns), \
        "fold-local interactions are not deterministic across row slices"

    assert parse_families("interact") == ["interact"]
    assert parse_families("interact,interact2,interact3") == [
        "interact", "interact2", "interact3"
    ]
    assert family_slug(["interact"]) == "i1"
    assert family_slug(["interact", "interact2"]) == "i12"
    assert family_slug(["interact", "interact2", "interact3"]) == "i123"

    try:
        parse_families("interact,nope")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown interaction family must be rejected")

    print("Round 8 interaction tests: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())