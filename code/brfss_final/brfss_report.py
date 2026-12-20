"""Intervals, verdicts and the checks, from the saved parts.

The two parts of the change get an interval from the full refits only: with a fixed density ratio it is too narrow.
"""
import glob, json, os, sys
import numpy as np
from math import erfc, sqrt
from brfss_analysis import verdict, verdict_fixed

HERE = os.path.dirname(os.path.abspath(__file__))


def read(out, pat):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(out, pat)))]


def ci(x):
    return np.percentile(x, [2.5, 97.5], axis=0)


def summary(point, reps, m, j):
    """point and reps are persistence dictionaries; m = mitigator, j = 0 for TPR and 1 for FPR."""
    e = {k: v[j] for k, v in point[m].items() if k in reps[0][m]}
    b = {k: np.array([r[m][k][j] for r in reps]) for k in e}
    e["keep"], b["keep"] = e["M23"] - .75 * e["M15"], b["M23"] - .75 * b["M15"]
    c = {k: ci(v) for k, v in b.items()}
    z = e["keep"] / b["keep"].std(ddof=1)
    basic = {k: (2 * e[k] - c[k][1], 2 * e[k] - c[k][0]) for k in c}
    return dict(est=e, ci=c, se={k: v.std(ddof=1) for k, v in b.items()}, p_keep=0.5 * erfc(z / sqrt(2)),
                verdict=verdict(c["keep"], c["D"], c["M23"]),
                verdict_basic=verdict(basic["keep"], basic["D"], basic["M23"]),
                v1=verdict_fixed(c["D"], 1), v3=verdict_fixed(c["D"], 3))


def show(s, name):
    f = lambda k: f"{s['est'][k]:6.2f} [{s['ci'][k][0]:6.2f},{s['ci'][k][1]:6.2f}]"
    print(f"{name:34s} M15 {f('M15')} M23 {f('M23')} D {f('D')}" +
          (f" cov {f('covariate')} rel {f('relation')}" if "covariate" in s["est"] else "") +
          f" | {s['verdict']} (basic: {s['verdict_basic']}; 1: {s['v1']}; 3: {s['v3']}) p {s['p_keep']:.3f}")


if __name__ == "__main__":
    out = os.path.join(HERE, "out_" + sys.argv[1])
    for attr in ("income", "female"):
        for o in read(out, f"point_{attr}.json"):
            print("==", attr, "n", o["n"], "support", {k: {a: round(b, 2) for a, b in v.items()} for k, v in o["support"].items()})
            for n, v in o["levels"].items():
                print("  ", n, "gap 2015", np.round(v[0], 2), "gap 2023", np.round(v[3], 2), "overall", np.round(v[2], 1), np.round(v[5], 1))
            full = read(out, f"boot_{attr}_*.json")
            for src, reps in (("sampling only", [{m: {k: v for k, v in q.items() if k not in ("covariate", "relation")}
                                                    for m, q in s.items()} for s in o["sampling"]]), (f"sampling+training {len(full)}", [r["persistence"] for r in full])):
                if len(reps) > 5:
                    print(" ", src)
                    for m in ("eg", "rw"):
                        for j, q in enumerate(("TPR", "FPR")):
                            show(summary(o["persistence"], reps, m, j), f"   {m} {q}")
            print("   placebo SD rw/eg", np.array(o["placebo"]).std(0).round(2).tolist(), "mean", np.array(o["placebo"]).mean(0).round(2).tolist())
            for u, v in o["updates"].items():
                line = f"   {u} gap {np.round(v['level'][0], 2)} overall {np.round(v['level'][2], 1)} R {np.round(v['R'], 2)}"
                if len(full) > 5:
                    c = ci(np.array([r["updates"][u]["R"] for r in full]))
                    line += f" CI TPR {c[:, 0].round(2)} FPR {c[:, 1].round(2)}"
                print(line)
            D = np.array([r[8:] for r in o["undiagnosed"]]); print("   undiagnosed: D range TPR", D[:, 0].min().round(2), D[:, 0].max().round(2), "FPR", D[:, 1].min().round(2), D[:, 1].max().round(2))
    for f in sorted(glob.glob(os.path.join(out, "sens_*.json"))):
        o = json.load(open(f)); print("==", os.path.basename(f))
        for j, q in enumerate(("TPR", "FPR")):
            show(summary(o["persistence"], o["sampling"], "eg", j), f"   eg {q}")
