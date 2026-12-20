"""Result tables as CSV, from the saved parts. Estimates are survey weighted, in percent or percentage points.

python brfss_tables.py test|final
"""
import csv, glob, json, os, sys
import numpy as np
from math import erfc, sqrt
from brfss_report import HERE, ci, read, summary

GROUP = {"income": ["Below $25,000", "$25,000 to $74,999", "$75,000 or more", "Not reported"], "female": ["Men", "Women"]}
ATT = {"income": "Income", "female": "Sex"}
MOD = {"none": "No mitigation", "eg": "Exponentiated gradient", "rw": "Reweighing"}
Q = ("TPR", "FPR")
UPD = {"U0": "No update", "U1": "Group thresholds", "U2": "Reweighting without 2023 outcomes", "U3": "Full refit", "T1": "One overall threshold set again (descriptive)"}
SENS = {"borderline_excluded": "Borderline diabetes excluded", "all_jurisdictions": "All jurisdictions", "income_ranks": "Weighted income thirds",
        "group_as_predictor": "Income and sex as predictors", "with_cholesterol": "With high cholesterol",
        "without_consequences": "Without general health, walking difficulty, heart disease and stroke", "unweighted": "Without survey weights",
        "logistic_regression": "Logistic regression"}


SPLIT = {"covariate": "Change due to the population", "relation": "Change due to the outcome relation"}
PERF = {"auroc": ("AUROC", 3), "brier": ("Brier score", 4), "cal_intercept": ("Calibration intercept", 2), "cal_slope": ("Calibration slope", 2), "ppv": ("PPV (%)", 1)}


def holm(p):
    """Holm-adjusted p values, in the order given."""
    o, out, top = np.argsort(p), np.empty(len(p)), 0
    for i, k in enumerate(o):
        top = max(top, min(1, (len(p) - i) * p[k]))
        out[k] = top
    return out


def two(z):
    return erfc(abs(z) / sqrt(2))


def pf(p):
    return "<0.0001" if p < .0001 else f"{p:.4f}"


def r2(x):
    return f"{x:.2f}"


def write(out, name, head, rows):
    with open(os.path.join(out, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([head] + rows)


def main(mode):
    src = os.path.join(HERE, "out_" + mode)
    out = os.path.join(HERE, "tables_" + mode)
    os.makedirs(out, exist_ok=True)
    years = ("2015", "2023") if mode == "final" else ("first half", "second half")
    P = {a: read(src, f"point_{a}.json")[0] for a in GROUP if glob.glob(os.path.join(src, f"point_{a}.json"))}
    full = {a: read(src, f"boot_{a}_*.json") for a in P}
    main_rows, dec, lev, upd, und, plc, h2, perf, restore = [], [], [], [], [], [], [], [], []
    for a, o in P.items():
        n = o["n"][0] + o["n"][1]
        R = full[a]
        if len(R) < 2:
            raise SystemExit(f"{a}: {len(R)} refits are not enough for an interval")
        for m in ("eg", "rw"):
            for j, q in enumerate(Q):
                s = summary(o["persistence"], [r["persistence"] for r in R], m, j)
                name = {"M15": f"Gap removed, {years[0]}", "M23": f"Gap removed, {years[1]}", "D": "Change", "keep": "Margin over 75% of the first effect"}
                for k, v in name.items():
                    main_rows.append([ATT[a], MOD[m], q, v, n, r2(s["est"][k]), r2(s["ci"][k][0]), r2(s["ci"][k][1])])
                for k, v in (("covariate", "Change due to the population"), ("relation", "Change due to the outcome relation")):
                    main_rows.append([ATT[a], MOD[m], q, v, n, r2(s["est"][k]), r2(s["ci"][k][0]), r2(s["ci"][k][1])])
                dec.append([ATT[a], MOD[m], q, s["verdict"], s["verdict_basic"], s["v1"], s["v3"], s["p_keep"], two(s["est"]["D"] / s["se"]["D"]), len(R)])
                f = lambda x: abs(x["relation"][j]) - abs(x["covariate"][j])      # H2: the larger part
                b = np.array([f(r["persistence"][m]) for r in R])
                h2.append([ATT[a], MOD[m], q, r2(f(o["persistence"][m])), *[r2(x) for x in ci(b)]])
        for m in ("none", "eg", "rw"):
            for y in (0, 1):
                g, rate, tot = (np.array([r["levels"][m][3 * y + i] for r in R]) for i in range(3))
                e = o["levels"][m][3 * y:3 * y + 3]
                for j, q in enumerate(Q):
                    for label, x, b in [("All", e[2][j], tot[:, j])] + \
                            [(nm, e[1][2 * i + 1 - j], rate[:, 2 * i + 1 - j]) for i, nm in enumerate(GROUP[a])] + [("Gap", e[0][j], g[:, j])]:
                        c = ci(b)
                        lev.append([ATT[a], MOD[m], years[y], q, label, o["n"][y], r2(x), r2(c[0]), r2(c[1])])
        for u, v in o["updates"].items():
            for j, q in enumerate(Q):
                G, S, D = (np.array(x) for x in ([r["updates"][u]["level"][0][j] for r in R], [r["updates"][u]["level"][2][j] for r in R], [r["updates"][u]["R"][j] for r in R]))
                E = np.array([r["updates"][u]["M"][j] for r in R])
                for label, x, b in (("Gap", v["level"][0][j], G), ("Overall rate", v["level"][2][j], S), ("Gap reduction against no update", v["R"][j], D),
                                    ("Gap removed against no mitigation", v["M"][j], E)):
                    c = ci(b)
                    upd.append([ATT[a], UPD[u], q, label, r2(x), r2(c[0]), r2(c[1])])
                for i, nm in enumerate(GROUP[a]):
                    c = 2 * i + 1 - j
                    b = np.array([r["updates"][u]["level"][1][c] for r in R])
                    upd.append([ATT[a], UPD[u], q, nm, r2(v["level"][1][c]), *[r2(x) for x in ci(b)]])
                if u in ("U1", "U2", "U3"):                       # H4: 3 updates x 4 gaps
                    first = o["persistence"]["eg"]["M15"][j]
                    k = np.array([r["updates"][u]["M"][j] - .75 * r["persistence"]["eg"]["M15"][j] for r in R])
                    restore.append([ATT[a], UPD[u], q, r2(v["R"][j]), *[r2(x) for x in ci(D)], two(v["R"][j] / D.std(ddof=1)),
                                    r2(v["M"][j] - .75 * first), *[r2(x) for x in ci(k)]])
            if v["brier"] is not None:
                b = ci(np.array([r["updates"][u]["brier"] for r in R]))
                upd.append([ATT[a], UPD[u], "", "Brier score", f"{v['brier']:.4f}", f"{b[0]:.4f}", f"{b[1]:.4f}"])
        for y, pr in zip(years, o["performance"]):
            for m, byg in pr.items():
                for g, v in byg.items():
                    for k, (nm, d) in PERF.items():
                        perf.append([ATT[a], MOD[m], y, "All" if g == "all" else GROUP[a][int(g)], nm, *[f"{x:.{d}f}" for x in v[k]]])
        for r in o["undiagnosed"]:
            und.append([ATT[a], r[0], *[round(100 * x) for x in r[1:4]], *[r2(x) for x in r[4:]], *[r2(r[6 + j] - .75 * r[4 + j]) for j in (0, 1)]])
        z = np.array(o["placebo"])
        for i, m in enumerate(("rw", "eg")):
            for j, q in enumerate(Q):
                plc.append([ATT[a], MOD[m], q, r2(z[:, i, j].mean()), r2(z[:, i, j].std()), *[r2(x) for x in ci(z[:, i, j])]])
    L = ["95% CI low", "95% CI high"]
    # Holm: the primary family is income x (TPR, FPR) with the primary mitigator; every other pair is its own secondary family
    for a in P:
        for m in ("eg", "rw"):
            k = [r for r in dec if r[0] == ATT[a] and r[1] == MOD[m]]
            for c in (7, 8):
                for r, h in zip(k, holm([r[c] for r in k])):
                    r.append(h)
    dec = [[*r[:7], pf(r[7]), pf(r[10]), pf(r[8]), pf(r[11]), r[9]] for r in dec]
    for r, h in zip(restore, holm([r[6] for r in restore])):
        r[6:7] = [pf(r[6]), pf(h)]
    write(out, "T1_persistence", ["attribute", "method", "metric", "measure", "n", "estimate (points)"] + L, main_rows)
    write(out, "T2_verdicts", ["attribute", "method", "metric", "verdict (primary)", "verdict (basic interval)", "margin 1 point", "margin 3 points",
                                  "p for at least 75% kept (one-sided)", "Holm", "p for any change (two-sided)", "Holm", "refits"], dec)
    write(out, "T3_rates_and_gaps", ["attribute", "method", "sample", "metric", "group", "n", "estimate (%)"] + L, lev)
    write(out, "T4_updates", ["attribute", "update", "metric", "measure", "estimate"] + L, upd)
    write(out, "T6_undiagnosed_grid", ["attribute", "assumption", "undiagnosed share (%)", "difference between groups (points)", "change between years (points)",
                                      "TPR effect first", "FPR effect first", "TPR effect second", "FPR effect second", "TPR change", "FPR change", "TPR margin over 75%", "FPR margin over 75%"], und)
    write(out, "T9_attribution_contrast", ["attribute", "method", "metric", "size of the relation part minus the population part (points)"] + L, h2)
    write(out, "T10_performance", ["attribute", "method", "sample", "group", "measure", "estimate"] + L, perf)
    write(out, "T11_update_tests", ["attribute", "update", "metric", "gap reduction against no update (points)"] + L + ["p (two-sided)", "Holm, 12 tests", "margin over 75% of the first effect"] + L, restore)
    write(out, "T7_placebo", ["attribute", "method", "metric", "mean change", "SD", "2.5%", "97.5%"], plc)
    rows, spread = [], {}
    for g, k, nm in [(g, k, nm) for g in GROUP for k, nm in SENS.items()]:
        for o in read(src, f"sens_{g}_{k}.json"):
            if g in P:
                for j in (0, 1):
                    spread.setdefault((g, j), []).append(o["persistence"]["eg"]["D"][j] - P[g]["persistence"]["eg"]["D"][j])
            for m in ("eg", "rw"):
                for j, q in enumerate(Q):
                    s = summary(o["persistence"], o["sampling"], m, j)
                    rows.append([ATT[g], nm, MOD[m], q, *[r2(x) for k2 in ("M15", "M23", "D") for x in (s["est"][k2], *s["ci"][k2])], s["verdict"]])
    if rows:
        write(out, "T5_sensitivity", ["attribute", "analysis", "method", "metric", "first effect", "low", "high", "second effect", "low", "high", "change", "low", "high",
                                      "verdict (sampling interval only)"], rows)
    write(out, "T12_sensitivity_spread", ["attribute", "metric", "analyses", "largest shift of the change (points)", "SD of the shifts (points)", "SD of the change over refits (points)"],
          [[ATT[g], Q[j], len(v), r2(np.abs(v).max()), r2(np.std(v)), r2(np.std([r["persistence"]["eg"]["D"][j] for r in full[g]], ddof=1))] for (g, j), v in spread.items()])
    for o in read(src, "sample.json"):
        write(out, "T0_flow", ["sample", "records", "outcome not usable", "other jurisdictions", "analysed"],
              [[y, *[f[k] for k in ("records", "outcome_not_usable", "other_jurisdictions", "analysed")]] for y, f in zip(years, o["flow"])])
        lab = lambda g: "All" if g == "all" else GROUP["income"][int(g)]
        write(out, "T0_sample", ["income group", "item", "code (0 = missing)", years[0], years[1]],
              [[lab(x[0]), x[1], x[2], *[v[3] if x[1] == "n" else r2(v[3]) for v in (x, z)]] for x, z in zip(*o["shares"])])
    for o in read(src, "income_not_reported.json"):
        rows = []
        for k, e in o["point"].items():
            for j, q in enumerate(Q):
                b = {x: np.array([r[k][x][j] for r in o["boot"]]) for x in ("M15", "M23", "D")}
                keep = ci(b["M23"] - .75 * b["M15"])
                rows.append([k, q, *[r2(v) for x in ("M15", "M23", "D") for v in (e[x][j], *ci(b[x]))], r2(keep[0])])
        write(out, "T8_income_not_reported", ["scenario", "metric", "first effect", "low", "high", "second effect", "low", "high", "change", "low", "high",
                                              "lower limit of the margin over 75%"], rows)
    print(sorted(os.listdir(out)))


if __name__ == "__main__":
    main(sys.argv[1])
