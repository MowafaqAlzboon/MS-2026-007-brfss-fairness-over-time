"""Overall performance of each model: AUROC, Brier score, calibration and positive predictive value, for everyone and by group.

Scores are cross-fitted in 2015 and averaged over the five frozen models in 2023. Intervals cover sampling only.
"""
import numpy as np

NAMES = ("auroc", "brier", "cal_intercept", "cal_slope", "ppv")


def auroc(i, y, w, n):
    """Weighted AUROC from score ranks i (0..n-1), ties counted as one half."""
    p, q = np.bincount(i, weights=w * y, minlength=n), np.bincount(i, weights=w * (1 - y), minlength=n)
    return float((p * (np.cumsum(q) - q / 2)).sum() / (p.sum() * q.sum()))


def calibration(z, p, n):
    """Intercept and slope of the logit of the outcome on the logit of the score. z: logits, p: cases, n: totals."""
    b = np.array([0.0, 1.0])
    X = np.column_stack([np.ones(len(z)), z])
    for _ in range(30):
        m = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        H = (X * (n * m * (1 - m))[:, None]).T @ X
        d = np.linalg.solve(H, X.T @ (p - n * m))
        b = b + d
        if np.abs(d).max() < 1e-8:
            break
    return b


def measures(i, u, z, y, w, pos):
    k = len(u)
    n, p = np.bincount(i, weights=w, minlength=k), np.bincount(i, weights=w * y, minlength=k)
    a, b = calibration(z, p, n)
    brier = (n * u ** 2 - 2 * u * p + p).sum() / n.sum()
    return [auroc(i, y, w, k), float(brier), float(a), float(b), float(100 * (w * pos * y).sum() / (w * pos).sum())]


def performance(s, pos, risk, rng, reps):
    out = {}
    W = [s.w] + [s.w * s.boot(rng) for _ in range(reps)]
    for name, r in risk.items():
        u, i = np.unique(np.round(r, 6), return_inverse=True)
        i, z = i.ravel(), np.log(np.clip(u, 1e-6, 1 - 1e-6) / (1 - np.clip(u, 1e-6, 1 - 1e-6)))
        out[name] = {}
        for g in ["all", *np.unique(s.a).tolist()]:
            k = np.ones(len(s.y), bool) if g == "all" else s.a == g
            B = np.array([measures(i[k], u, z, s.y[k], w[k], pos[name][k]) for w in W])
            c = np.percentile(B[1:], [2.5, 97.5], axis=0)
            out[name][str(g)] = {m: [B[0, j], c[0, j], c[1, j]] for j, m in enumerate(NAMES)}
    return out
