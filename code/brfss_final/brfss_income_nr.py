"""Sensitivity analysis: people without reported income are counted (added 2026-12-17, before any 2023 result).

Their income group is unknown, so each gets a probability for every group from a model of the people
who reported it (predictors, sex and reported diabetes, fitted in the same year). The odds of the highest or
the lowest group are then multiplied by 2 and 4, to see how wrong that model would have to be to matter.
Models, thresholds and decisions stay as they are.

python brfss_income_nr.py test|final
"""
import os, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from brfss_analysis import Set
from brfss_run import HERE, SEED, Study, data, save

SCENARIOS = {"from profile": (1, 1, 1), "high x2": (1, 1, 2), "high x4": (1, 1, 4), "low x2": (2, 1, 1), "low x4": (4, 1, 1)}


def probabilities(s, female, w, seed=0):
    """P(income group) for everyone: certain when reported, modelled when not."""
    known = (s.a < 3) & (w > 0)
    Z = np.column_stack([s.X, female, s.y]).astype(float)
    m = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=50, early_stopping=False, random_state=seed)
    m.fit(Z[known], s.a[known], sample_weight=w[known])
    P = np.eye(4)[s.a][:, :3]
    P[s.a == 3] = m.predict_proba(Z[s.a == 3])
    return P


def tilt(P, unknown, k):
    Q = P.copy()
    z = P[unknown] * np.array(k, float)
    Q[unknown] = z / z.sum(1, keepdims=True)
    return Q


def gaps_p(pos, y, w, P):
    out = []
    for v in (1, 0):
        q = y == v
        r = [100 * (w[q] * P[q, g] * pos[q]).sum() / (w[q] * P[q, g]).sum() for g in (0, 2)]
        out.append(r[0] - r[1])
    return np.array(out)


def effects(st, w15, w23, P15, P23):
    o = {}
    for name, k in {"reported only": None, **SCENARIOS}.items():
        M = []
        for s, pos, w, P in ((st.A, st.P15, w15, P15), (st.B, st.P23, w23, P23)):
            u = s.a == 3
            Q = np.eye(4)[s.a][:, :3] if k is None else tilt(P, u, k)
            M.append(np.abs(gaps_p(pos["none"], s.y, w, Q)) - np.abs(gaps_p(pos["eg"], s.y, w, Q)))
        o[name] = dict(M15=M[0], M23=M[1], D=M[1] - M[0])
    return o


if __name__ == "__main__":
    mode = sys.argv[1]
    d15, d23 = data(mode)
    st = Study(d15, d23, "income")
    st.run(upd=False, attribution=False, which=("eg",))
    P = [probabilities(s, d["female"], s.w) for s, d in ((st.A, d15), (st.B, d23))]
    o = dict(point=effects(st, st.A.w, st.B.w, *P), boot=[],
             mix=[(100 * np.average(p[s.a == 3], axis=0, weights=s.w[s.a == 3])).tolist() for s, p in zip((st.A, st.B), P)])
    rng = np.random.default_rng(SEED + 6)
    for _ in range(500 if mode == "final" else 100):             # sampling only: models and probabilities stay fixed
        o["boot"].append(effects(st, st.A.w * st.A.boot(rng), st.B.w * st.B.boot(rng), *P))
    save(os.path.join(HERE, "out_" + mode), "income_not_reported", o)
    print("income mix of people who did not report it (low, middle, high):", np.round(o["mix"], 0).tolist())
    for n, e in o["point"].items():
        c = np.percentile([np.r_[b[n]["D"], b[n]["M23"] - .75 * b[n]["M15"]] for b in o["boot"]], [2.5, 97.5], axis=0)
        print(f"{n:14s} TPR M15 {e['M15'][0]:6.2f} M23 {e['M23'][0]:6.2f} D {e['D'][0]:6.2f} [{c[0,0]:6.2f},{c[1,0]:6.2f}] keep>0 {c[0,2] > 0}"
              f" | FPR M15 {e['M15'][1]:6.2f} M23 {e['M23'][1]:6.2f} D {e['D'][1]:6.2f} [{c[0,1]:6.2f},{c[1,1]:6.2f}] keep>0 {c[0,3] > 0}")
