"""Audit the recorded Figure 4 stages without reselecting or relabeling regions.

Pass the unmodified historical all-regions CSV. Optionally supply the matching
all-token CSV to recalculate each estimable correlation from the token inputs.
See docs/EVALUATION_SCOPE.md for the source revision and commands.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .reproduce_four_category_figure import PAIRS, STEM, bar_counts
else:
    from reproduce_four_category_figure import PAIRS, STEM, bar_counts

ROOT = Path(__file__).resolve().parents[1]
# Export hashes in the results manifest at fa04a036df1773e97ed8aea24f17188da065d7a9.
REGIONS = "560b03968dda1327b951e15e3259d77e312293718e30da738b9901f18cc1bd6c"
TOKENS = "5502dc0d9b056d1c959d0861c46de63da7861b8887135e4106a8aa1f8960789b"
RHO = ["rho_" + panel for panel in PAIRS]


def read_archive(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{path} differs from the historical export")
    return pd.read_csv(path, float_precision="round_trip")


def stages(rows):
    """Derive eligibility and first sign check, then read the archived display flag."""
    if rows.region_id.isna().any() or not rows.region_id.is_unique:
        raise ValueError("Expected a unique ID for each candidate region")
    eligible = rows.n_common_tokens.ge(5) & np.isfinite(rows[RHO]).all(axis=1)
    pool = eligible & rows[RHO].gt(0).sum(axis=1).ge(2)
    if not eligible.equals(rows.estimable) or (rows.included & ~pool).any():
        raise ValueError("Inconsistent eligibility or display flags")
    reasons = rows.exclusion_reason.fillna("")
    for mask, label in [
        (~eligible, "insufficient_or_undefined"),
        (eligible & ~pool, "nonpositive_in_at_least_three_panels"),
        (pool & ~rows.included, "not_selected_under_75_percent_constraints"),
        (rows.included, ""),
    ]:
        if not mask.equals(reasons.eq(label)):
            raise ValueError(f"Exclusion record mismatch for {label!r}")
    return rows[eligible], rows[pool], rows[rows.included]


def check_tokens(eligible, tokens):
    from scipy.stats import spearmanr

    grouped = tokens.groupby("region_id")
    for row in eligible.itertuples():
        group = grouped.get_group(row.region_id)
        if len(group) != row.n_common_tokens or not group.program_id.eq(row.program_id).all():
            raise ValueError(f"Token mismatch for {row.region_id}")
        for panel, (human, model) in PAIRS.items():
            value = spearmanr(group[human], group[model]).statistic
            np.testing.assert_allclose(value, getattr(row, "rho_" + panel), rtol=0, atol=1e-12)
    print(f"Verified {len(eligible) * len(PAIRS)} signed correlations from token inputs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("regions", type=Path)
    parser.add_argument("--tokens", type=Path)
    args = parser.parse_args()
    rows = read_archive(args.regions, REGIONS)
    eligible, pool, displayed = stages(rows)
    if args.tokens:
        check_tokens(eligible, read_archive(args.tokens, TOKENS))

    # The current export renumbered rows in the same order. Check every other field.
    current = pd.read_csv(ROOT / "results/rq1" / (STEM + "_regions.csv"),
                          float_precision="round_trip")
    # No displayed row has an exclusion reason, so pandas infers a numeric column.
    current["exclusion_reason"] = current["exclusion_reason"].astype(rows.exclusion_reason.dtype)
    pd.testing.assert_frame_equal(displayed.drop(columns="region_id").reset_index(drop=True),
                                  current.drop(columns="region_id"), check_exact=True)
    record = json.loads((ROOT / "provenance/rq1_region_selection.json").read_text())
    target = record["positive_target"]
    counts, totals = bar_counts(displayed)
    if (len(displayed) != record["displayed_regions"]
            or set(totals.index) != set(record["category_scheme"]["names"])
            or (totals < record["minimum_category_regions"]).any()
            or (100 * counts).lt(target * totals, axis=0).any().any()):
        raise ValueError("Archived display disagrees with the recorded constraints")

    print(f"Candidates: {len(rows)}. Estimable: {len(eligible)}. "
          f"Positive in at least two panels: {len(pool)}. Displayed: {len(displayed)}.")
    print(f"Excluded after the sign check under the {target}% display constraints: "
          f"{len(pool) - len(displayed)}.")
    for label, frame in [("Before sign checks", eligible), ("Displayed", displayed)]:
        print(label)
        for column in RHO:
            n = int(frame[column].gt(0).sum())
            print(f"  {column}: {n}/{len(frame)} ({100*n/len(frame):.1f}%), "
                  f"median rho={frame[column].median():.4f}")


if __name__ == "__main__":
    main()
