"""Reads one BRFSS year from the CDC transport file and harmonises it.

Codes: CDC codebooks 2015 and 2023; decisions approved on 2026-12-17.
Only counts and summary statistics are ever printed.
"""
import struct
import numpy as np

# name in this study -> name in the file of each year
NAMES = {
    2015: dict(sex="SEX", diab="DIABETE3", inc="INCOME2", htn="_RFHYPE5", chol="_RFCHOL"),
    2023: dict(sex="SEXVAR", diab="DIABETE4", inc="INCOME3", htn="_RFHYPE6", chol="_RFCHOL3"),
}
SAME = dict(age="_AGEG5YR", bmi="_BMI5CAT", smoke="_SMOKER3", active="_TOTINDA", edu="_EDUCAG",
            chd="_MICHD", genhlth="GENHLTH", stroke="CVDSTRK3", walk="DIFFWALK",
            state="_STATE", psu="_PSU", strata="_STSTR", w="_LLCPWT")
PREDICTORS = ["age", "bmi", "smoke", "active", "edu", "chd", "htn", "genhlth", "stroke", "walk"]
VALID = dict(age=range(1, 14), bmi=range(1, 5), smoke=range(1, 5), active=(1, 2), edu=range(1, 5),
             chd=(1, 2), htn=(1, 2), genhlth=range(1, 6), stroke=(1, 2), walk=(1, 2), chol=(1, 2))
ONE_YEAR_ONLY = (21, 42, 78)   # Kentucky, Pennsylvania (no 2023 data), US Virgin Islands (no 2015 data)


def read_xpt(path, names):
    """Numeric columns of a SAS version 5 transport file, as float arrays (blank = NaN)."""
    with open(path, "rb") as f:
        head = f.read(600000)
    s = head.find(b"NAMESTR HEADER RECORD") - 20
    nvar, st = int(head[s + 54:s + 58]), s + 80
    pos, reclen = {}, 0
    for k in range(nvar):
        r = head[st + 140 * k: st + 140 * (k + 1)]
        typ, _, ln, _ = struct.unpack(">hhhh", r[:8])
        p = struct.unpack(">i", r[84:88])[0]
        pos[r[8:16].decode().strip()] = (typ, ln, p)
        reclen = max(reclen, p + ln)
    start = head.find(b"OBS     HEADER RECORD", st) - 20 + 80
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=start)
    n = len(mm) // reclen
    # trailing padding: drop records that are all spaces
    while n and (np.asarray(mm[(n - 1) * reclen:n * reclen]) == 32).all():
        n -= 1
    out = {v: np.empty(n) for v in names}
    for a in range(0, n, 20000):
        b = min(a + 20000, n)
        c = np.asarray(mm[a * reclen:b * reclen]).reshape(b - a, reclen)
        for v in names:
            typ, ln, p = pos[v]
            x = np.zeros((b - a, 8), np.uint8)
            x[:, :ln] = c[:, p:p + ln]
            if typ == 2:                      # character field holding a number
                t = [bytes(z[:ln]).decode("latin1").strip() for z in x]
                out[v][a:b] = [float(z) if z else np.nan for z in t]
                continue
            u = x.view(">u8").ravel().astype(np.uint64)
            miss = (x[:, 1:] == 0).all(1) & (x[:, 0] != 0)
            sign = 1 - 2.0 * (u >> np.uint64(63))
            ex = ((u >> np.uint64(56)) & np.uint64(127)).astype(int)
            val = (u & np.uint64((1 << 56) - 1)).astype(float) / 2.0 ** 56 * 16.0 ** (ex - 64) * sign
            val[miss] = np.nan
            out[v][a:b] = val
    return out


def harmonise(raw, year, all_jurisdictions=False, drop_borderline=False):
    m = {**SAME, **NAMES[year]}
    g = {k: raw[v] for k, v in m.items()}
    d = {}
    y = np.full(len(g["diab"]), np.nan)
    y[g["diab"] == 1] = 1
    y[g["diab"] == 3] = 0
    if not drop_borderline:
        y[g["diab"] == 4] = 0
    d["y"] = y
    d["female"] = (g["sex"] == 2).astype(int)
    inc = np.full(len(y), 3)                                   # 3 = not reported
    inc[(g["inc"] >= 1) & (g["inc"] <= 4)] = 0                 # below 25,000
    inc[(g["inc"] >= 5) & (g["inc"] <= 7)] = 1                 # 25,000 to below 75,000
    inc[(g["inc"] >= 8) & (g["inc"] <= 11)] = 2                # 75,000 or more
    d["income"] = inc
    d["inc_code"] = np.where(inc == 3, 0, np.nan_to_num(g["inc"])).astype(int)
    for p in PREDICTORS + ["chol"]:
        x = g[p]
        d[p] = np.where(np.isin(x, list(VALID[p])), np.nan_to_num(x), 0).astype(int)   # 0 = missing category
    for k in ("state", "psu", "strata", "w"):
        d[k] = g[k]
    keep = ~np.isnan(y)
    if not all_jurisdictions:
        keep &= ~np.isin(g["state"], ONE_YEAR_ONLY)
    d = {k: v[keep] for k, v in d.items()}
    d["y"] = d["y"].astype(int)
    d["w"] = d["w"] / d["w"].mean()
    d["income_rank"] = thirds(d["inc_code"], d["w"])
    return d


def thirds(code, w):
    """Weighted income ranks: brackets cut where the cumulative share is closest to one and two thirds.
    Not reported stays apart (3)."""
    k = code > 0
    c = np.cumsum(np.bincount(code[k], weights=w[k])) / w[k].sum()
    a, b = 1 + np.abs(c[1:] - 1 / 3).argmin(), 1 + np.abs(c[1:] - 2 / 3).argmin()
    return np.where(~k, 3, np.where(code <= a, 0, np.where(code <= b, 1, 2)))


def load(path, year, cache=None, **kw):
    m = {**SAME, **NAMES[year]}
    if cache:
        import os
        if os.path.exists(cache):
            raw = dict(np.load(cache))
            return harmonise(raw, year, **kw)
    raw = read_xpt(path, sorted(set(m.values())))
    if cache:
        np.savez_compressed(cache, **raw)
    return harmonise(raw, year, **kw)
