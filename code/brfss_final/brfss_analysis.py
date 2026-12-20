"""Persistence of mitigation, its attribution, the three updates and the undiagnosed-case bound.

Every number is a survey-weighted estimate in percentage points unless stated.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from brfss_data import PREDICTORS, VALID
from brfss_models import Base, ExpGrad, cells, reweighing, threshold_at

METRICS = ("tpr", "fpr")
ATTR = {"income": dict(groups=[0, 1, 2], lo=0, hi=2), "income_rank": dict(groups=[0, 1, 2], lo=0, hi=2), "female": dict(groups=[0, 1], lo=1, hi=0)}


def take(d, s):
    return {k: v[s] for k, v in d.items()}


def uniq(X):
    """Distinct predictor rows and the row number of each person."""
    key = np.ravel_multi_index(X.astype(int).T, X.max(0).astype(int) + 1)
    _, i, inv = np.unique(key, return_index=True, return_inverse=True)
    return X[i], inv.ravel()


class Set:
    """One evaluation sample: predictors, group, outcome, weights, design."""
    def __init__(self, d, attr, predictors=PREDICTORS):
        self.X = np.stack([d[p] for p in predictors], 1)
        self.a, self.y, self.w = d[attr], d["y"], d["w"]
        self.st = np.unique(d["strata"], return_inverse=True)[1]
        self.u, self.inv = uniq(self.X)
        self.code = self.a * 2 + self.y
        self.nc = int(self.a.max() + 1) * 2
        self.nh = np.bincount(self.st)
        self.order = np.argsort(self.st, kind="stable")
        self.beg = np.r_[0, np.cumsum(self.nh)[:-1]]

    def score(self, model):
        return model.prob(self.u)[self.inv]

    def boot(self, rng):
        """Rao-Wu rescaled bootstrap multipliers: n_h - 1 draws in each stratum.
        _PSU is the respondent number, so units are respondents. A single-unit stratum keeps weight 1."""
        nd = np.maximum(self.nh - 1, 1)
        h = np.repeat(np.arange(len(self.nh)), nd)
        idx = self.order[self.beg[h] + (rng.random(len(h)) * self.nh[h]).astype(int)]
        c = np.bincount(idx, minlength=len(self.st)) * (self.nh / nd)[self.st]
        return np.where(self.nh[self.st] > 1, c, 1.0)


def fit_all(tr, va, attr, kind, levels, wtr=None, wva=None, T=20, seed=0, which=("rw", "eg")):
    """Fits the unmitigated model and the mitigators on the training part and sets each threshold
    at 80% overall sensitivity on the validation part."""
    g = ATTR[attr]["groups"]
    wtr = tr.w if wtr is None else wtr
    wva = va.w if wva is None else wva
    k = wtr > 0
    C = cells(tr.X[k], tr.a[k], tr.y[k], wtr[k])
    out = {}

    def add(name, m):
        out[name] = (m, threshold_at(va.score(m), va.y, wva))
    add("none", Base(kind, levels, seed).fit(C[0], C[2], C[3]))
    if "rw" in which:
        add("rw", Base(kind, levels, seed).fit(C[0], C[2], reweighing(C[1], C[2], C[3], g)))
    if "eg" in which:
        t = out["none"][1]
        add("eg", ExpGrad(lambda: Base(kind, levels, seed), g, T=T, cost_pos=(1 - t) / t, soft=True).fit(*C))
    return out


def risk(m, p):
    """Score as a probability: the extra cost of a missed case is taken out of the odds again."""
    c = getattr(m, "cost_pos", 1.0)
    return p / (p + (1 - p) * c)


def decide(models, s):
    return {n: (s.score(m) >= t).astype(float) for n, (m, t) in models.items()}


def gaps(pos, s, w, attr):
    """Signed TPR and FPR gaps (low minus high group), and the rates of every group."""
    n = np.bincount(s.code, weights=w, minlength=s.nc)
    p = np.bincount(s.code, weights=w * pos, minlength=s.nc)
    r = 100 * p / np.maximum(n, 1e-300)
    lo, hi = ATTR[attr]["lo"], ATTR[attr]["hi"]
    return np.array([r[2 * lo + 1] - r[2 * hi + 1], r[2 * lo] - r[2 * hi]]), r


def ratio(s15, s23, w15, w23, seed=0, trim=99.5):
    """Density ratio p2023(x | group) / p2015(x | group) from a weighted year classifier in each group."""
    r15, r23, info = np.ones(len(s15.y)), np.ones(len(s23.y)), {}
    for g in np.unique(s15.a):
        i, j = (s15.a == g) & (w15 > 0), (s23.a == g) & (w23 > 0)
        X = np.vstack([s15.X[i], s23.X[j]]).astype(float)
        t = np.r_[np.zeros(i.sum()), np.ones(j.sum())].astype(int)
        w = np.r_[w15[i] / w15[i].sum(), w23[j] / w23[j].sum()] * len(t) / 2
        c = cells(X.astype(int), np.zeros(len(t), int), t, w)
        m = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=50,
                                           l2_regularization=1.0, early_stopping=False, random_state=seed)
        m.fit(c[0].astype(float), c[2], sample_weight=c[3])
        u, inv = uniq(X)
        p = np.clip(m.predict_proba(u)[:, 1], 1e-4, 1 - 1e-4)[inv]
        o = p / (1 - p)
        a, b = o[:i.sum()], 1 / o[i.sum():]
        r15[i], r23[j] = np.minimum(a, np.percentile(a, trim)), np.minimum(b, np.percentile(b, trim))
        z = w15[i] * r15[i]
        info[int(g)] = dict(ess_share=z.sum() ** 2 / (z ** 2).sum() / ((w15[i].sum() ** 2) / (w15[i] ** 2).sum()),
                            outside=float((w23[j] * (b < 0.1)).sum() / w23[j].sum()))
    return r15, r23, info


def persistence(pos15, pos23, s15, s23, w15, w23, attr, r=None):
    """For each mitigator and metric: effect in each year, its change and the two Shapley parts.

    Group composition is the third player of the plan. With frozen models and thresholds the rates are
    conditional on the group, so its part is exactly zero and is not computed.
    """
    out = {}

    def M(pos, s, w, m):
        return np.abs(gaps(pos["none"], s, w, attr)[0]) - np.abs(gaps(pos[m], s, w, attr)[0])
    for m in [k for k in pos15 if k != "none"]:
        a, b = M(pos15, s15, w15, m), M(pos23, s23, w23, m)
        row = dict(M15=a, M23=b, D=b - a)
        if r is not None:
            x23y15, x15y23 = M(pos15, s15, w15 * r[0], m), M(pos23, s23, w23 * r[1], m)
            row["covariate"] = 0.5 * ((x23y15 - a) + (b - x15y23))
            row["relation"] = 0.5 * ((x15y23 - a) + (b - x23y15))
        out[m] = row
    return out


def updates(models, tr15, va15, up23, te23, attr, kind, levels, w_up=None, w_te=None, w15=(None, None),
            T=20, seed=0, rng_split=7, name="eg"):
    """U0 frozen, U1 group thresholds, U2 reweighting without 2023 outcomes, U3 full refit; all on te23."""
    w_up = up23.w if w_up is None else w_up
    w_te = te23.w if w_te is None else w_te
    wtr, wva = (tr15.w if w15[0] is None else w15[0]), (va15.w if w15[1] is None else w15[1])
    g = ATTR[attr]["groups"]
    m0, t0 = models[name]
    s_up, s_te = up23.score(m0), te23.score(m0)
    pos = {"U0": (s_te >= t0).astype(float)}
    p1 = pos["U0"].copy()
    for k in g:
        q = (up23.a == k) & (w_up > 0)
        p1[te23.a == k] = s_te[te23.a == k] >= threshold_at(s_up[q], up23.y[q], w_up[q])
    pos["U1"] = p1
    # descriptive: one overall threshold set again on 2023, model unchanged (shows threshold drift, not a tested update)
    pos["T1"] = (s_te >= threshold_at(s_up[w_up > 0], up23.y[w_up > 0], w_up[w_up > 0])).astype(float)
    m, t = models["none"]
    pos["none"] = (te23.score(m) >= t).astype(float)
    prob = {"U0": risk(m0, s_te)}
    # U2: 2015 data moved to the 2023 distribution of group and predictors; no 2023 outcome is used
    f = []
    for s, w in ((tr15, wtr), (va15, wva)):
        r = ratio(s, up23, w, w_up, seed)[0]
        share15 = np.bincount(s.a, weights=w, minlength=4) / w.sum()
        share23 = np.bincount(up23.a, weights=w_up, minlength=4) / w_up.sum()
        f.append(w * r * (share23 / np.maximum(share15, 1e-12))[s.a])
    U2 = fit_all(tr15, va15, attr, kind, levels, f[0], f[1], T, seed, which=(name,))
    s2 = te23.score(U2[name][0])
    pos["U2"], prob["U2"] = (s2 >= U2[name][1]).astype(float), risk(U2[name][0], s2)
    z = np.random.default_rng(rng_split).random(len(up23.y)) < 0.75
    U3 = fit_all(up23, up23, attr, kind, levels, np.where(z, w_up, 0), np.where(z, 0, w_up), T, seed, which=(name,))
    s3 = te23.score(U3[name][0])
    pos["U3"], prob["U3"] = (s3 >= U3[name][1]).astype(float), risk(U3[name][0], s3)
    G = {k: gaps(v, te23, w_te, attr) for k, v in pos.items()}
    out = {}
    for k in pos:
        n = np.bincount(te23.y, weights=w_te)
        q = 100 * np.bincount(te23.y, weights=w_te * pos[k]) / n
        out[k] = dict(gap=G[k][0], rates=G[k][1], sens=q[1], fpr=q[0], R=np.abs(G["U0"][0]) - np.abs(G[k][0]))
    return out, pos, prob


def undiagnosed(pos15, pos23, s15, s23, attr, name="eg"):
    """Change in the mitigation effect under an assumed share of undiagnosed cases (sections 7 and 12)."""
    lo, hi = ATTR[attr]["lo"], ATTR[attr]["hi"]

    def corrected(pos, s, share, how):
        n = np.bincount(s.code, weights=s.w, minlength=s.nc)
        p = np.bincount(s.code, weights=s.w * pos, minlength=s.nc)
        r = {}
        for g in (lo, hi):
            N1, N0, T, F = n[2 * g + 1], n[2 * g], p[2 * g + 1], p[2 * g]
            U = min(N1 * share[g] / (1 - share[g]), 0.999 * N0)
            hit = U * (F / N0 if how == "random" else T / N1)
            hit = min(hit, F)
            r[g] = (100 * (T + hit) / (N1 + U), 100 * (F - hit) / (N0 - U))
        return np.array([r[lo][0] - r[hi][0], r[lo][1] - r[hi][1]])
    rows = []
    for how in ("random", "like diagnosed"):
        for level in (.10, .20, .30):
            for diff in (-.10, -.05, 0, .05, .10):
                for change in (-.05, 0, .05):
                    sh = [{lo: max(level + c + diff / 2, 0), hi: max(level + c - diff / 2, 0)} for c in (0, change)]
                    M = [np.abs(corrected(p["none"], s, x, how)) - np.abs(corrected(p[name], s, x, how))
                         for p, s, x in ((pos15, s15, sh[0]), (pos23, s23, sh[1]))]
                    rows.append((how, level, diff, change, *M[0], *M[1], *(M[1] - M[0])))
    return rows


def verdict(ci_keep, ci_D, ci_M23):
    """Decision rule of section 15. Each argument is a 95% interval (low, high).
    ci_keep is the interval of M2023 - 0.75 * M2015."""
    if ci_M23[1] < 0:
        return "reversed"
    if ci_keep[0] > 0:
        return "persisted with a measurable loss" if ci_D[1] < 0 else "persisted"
    if ci_D[1] < 0:
        return "attenuated"
    return "inconclusive"


def verdict_fixed(ci_D, eps):
    """Sensitivity margins: the loss is at most eps points."""
    return "persisted" if ci_D[0] > -eps else ("attenuated" if ci_D[1] < 0 else "inconclusive")
