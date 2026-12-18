"""Summarize every estimable row in a supplied region CSV without sign filtering.

Supply one row per defined region with region_id, program_id, n_common_tokens
and four signed rho columns. Use missing values for undefined correlations.
Input coverage is the caller's responsibility. The bundled CSV covers only the
fixed 81-region Figure 4 set. A summary of that CSV uses those 81 rows only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["rho_gaze_qwen", "rho_gaze_glm", "rho_theta_qwen", "rho_theta_glm"]


def summarize(rows, draws=2000, seed=90317):
    if draws < 1:
        raise ValueError("Expected a positive number of bootstrap draws")
    if rows.region_id.isna().any() or not rows.region_id.is_unique or rows.program_id.isna().any():
        raise ValueError("Expected unique region IDs and nonmissing program IDs")
    rho = rows[COLUMNS].to_numpy(dtype=float)
    n = rows.n_common_tokens.to_numpy(dtype=float)
    if not np.isfinite(n).all() or (n < 0).any() or (n != np.floor(n)).any():
        raise ValueError("Invalid token count")
    if np.isinf(rho).any() or (np.abs(rho) > 1 + 1e-12).any():
        raise ValueError("Expected correlations in [-1, 1] or missing values")
    keep = (n >= 5) & np.isfinite(rho).all(axis=1)
    if not keep.any():
        raise ValueError("No estimable rows")
    values = rho[keep]
    codes, ids = pd.factorize(rows.loc[keep, "program_id"])
    if len(ids) < 2:
        raise ValueError("Need at least two programs for program resampling")
    groups = [values[codes == i] for i in range(len(ids))]
    rng = np.random.default_rng(seed)
    shares, medians = [], []
    for _ in range(draws):
        sample = np.concatenate([groups[i] for i in rng.integers(len(ids), size=len(ids))])
        shares.append((sample > 0).mean(axis=0))
        medians.append(np.median(sample, axis=0))
    low, high = np.percentile(shares, [2.5, 97.5], axis=0)
    mlow, mhigh = np.percentile(medians, [2.5, 97.5], axis=0)
    return pd.DataFrame(dict(panel=COLUMNS, supplied=len(rows), eligible=len(values),
                             programs=len(ids), positive=(values > 0).sum(axis=0),
                             share=(values > 0).mean(axis=0), share_low=low, share_high=high,
                             median=np.median(values, axis=0), median_low=mlow, median_high=mhigh))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=90317)
    args = parser.parse_args()
    rows = pd.read_csv(args.csv, float_precision="round_trip")
    print("Scope: supplied rows only. The bundled CSV is the fixed 81-region Figure 4 set.")
    print(summarize(rows, args.draws, args.seed).to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
