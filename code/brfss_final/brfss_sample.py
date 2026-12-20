"""Who is in the study: exclusions, and the weighted make-up of both years by income group. Counts and shares only.

python brfss_sample.py test|final
"""
import os, sys
import numpy as np
from brfss_data import NAMES, ONE_YEAR_ONLY, PREDICTORS, SAME
from brfss_run import HERE, data, save


def flow(year):
    raw = dict(np.load(os.path.join(HERE, f"cache_{year}.npz")))
    x, st = raw[NAMES[year]["diab"]], raw[SAME["state"]]
    known = np.isin(x, (1, 3, 4))
    here = ~np.isin(st, ONE_YEAR_ONLY)
    return dict(records=len(x), outcome_not_usable=int((~known).sum()), other_jurisdictions=int((known & ~here).sum()), analysed=int((known & here).sum()))


def shares(d):
    rows = []
    for g in ("all", 0, 1, 2, 3):
        k = np.ones(len(d["y"]), bool) if g == "all" else d["income"] == g
        w = d["w"][k]
        rows.append([str(g), "n", "", int(k.sum())])
        rows.append([str(g), "share of sample", "", 100 * w.sum() / d["w"].sum()])
        rows.append([str(g), "diagnosed diabetes", "", 100 * np.average(d["y"][k], weights=w)])
        rows.append([str(g), "women", "", 100 * np.average(d["female"][k], weights=w)])
        for p in PREDICTORS:
            c = np.bincount(d[p][k], weights=w)
            rows += [[str(g), p, int(i), 100 * v / w.sum()] for i, v in enumerate(c)]        # category 0 = missing
    return rows


if __name__ == "__main__":
    mode = sys.argv[1]
    d = data(mode)
    o = dict(flow=[flow(y) for y in ((2015, 2023) if mode == "final" else (2015,))], shares=[shares(x) for x in d])
    save(os.path.join(HERE, "out_" + mode), "sample", o)
