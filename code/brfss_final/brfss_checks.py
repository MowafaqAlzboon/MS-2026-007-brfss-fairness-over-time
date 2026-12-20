"""Data checks before any analysis. A file that is not the published one stops the run.

python brfss_checks.py 2015 FILE.csv     reads the CDC copy on Kaggle and makes cache_2015.npz
python brfss_checks.py 2023              reads the 2023 transport file (needs LOCK.json) and makes cache_2023.npz
Every variable must have the category counts of the CDC codebook (codebook_counts.json). Only pass or fail is printed.
"""
import json, os, sys
import numpy as np
from brfss_data import NAMES, ONE_YEAR_ONLY, SAME, read_xpt

HERE = os.path.dirname(os.path.abspath(__file__))


def check(raw, year):
    want = json.load(open(os.path.join(HERE, "codebook_counts.json")))[str(year)]
    bad = []
    for v, c in want.items():
        x = raw[v]
        u, n = np.unique(x[~np.isnan(x)], return_counts=True)
        have = {str(int(a)) if a == int(a) else str(a): int(b) for a, b in zip(u, n)}
        if np.isnan(x).any():
            have["blank"] = int(np.isnan(x).sum())
        if have != {k: b for k, b in c.items() if b}:
            bad.append(v)
    w = raw["_LLCPWT"]
    if not (np.isfinite(w).all() and (w > 0).all()):
        bad.append("_LLCPWT")
    if np.isnan(raw["_STSTR"]).any() or np.isnan(raw["_STATE"]).any():
        bad.append("design")
    if year == 2015 and (abs(w.sum() - 251347138) > 5 or len(np.unique(raw["_STSTR"])) != 1306):
        bad.append("2015 weights or strata")
    if year == 2023 and np.isin(raw["_STATE"], ONE_YEAR_ONLY[:2]).any():
        bad.append("Kentucky or Pennsylvania present")
    if bad:
        raise SystemExit(f"{year}: STOP. These do not equal the codebook: {bad}")
    print(year, "file equals the codebook counts:", len(w), "records,", len(want), "variables")


if __name__ == "__main__":
    year = int(sys.argv[1])
    cols = sorted(set({**SAME, **NAMES[year]}.values()))
    cache = os.path.join(HERE, f"cache_{year}.npz")
    if os.path.exists(cache):
        raw = dict(np.load(cache))
    elif year == 2015:
        import pandas as pd
        t = pd.read_csv(sys.argv[2], usecols=cols, dtype=float)
        raw = {c: t[c].to_numpy() for c in cols}
    else:
        from brfss_run import P23, digest
        if json.load(open(os.path.join(HERE, "LOCK.json")))["code_sha256"] != digest():
            raise SystemExit("The code changed after the lock. 2023 stays closed.")
        raw = read_xpt(P23, cols)
    check(raw, year)
    if not os.path.exists(cache):
        np.savez_compressed(cache, **raw)
