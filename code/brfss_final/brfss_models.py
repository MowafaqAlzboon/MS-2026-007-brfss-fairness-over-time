"""Models and mitigation. All fits use survey weights.

People with the same predictors, group and outcome are added up into one cell
with the sum of their weights. The fitted models are the same, only faster.
"""
import numpy as np
from scipy.optimize import linprog
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OneHotEncoder


class Base:
    """Penalised logistic regression ('lr') or histogram gradient boosting ('gb')."""
    def __init__(self, kind, levels, seed=0):
        self.kind, self.levels, self.seed = kind, levels, seed

    def _x(self, X):
        if self.kind == "lr":
            return self.enc.transform(X)
        Z = X.astype(float)
        Z[Z == 0] = np.nan                       # boosting handles the missing category itself
        return Z

    def fit(self, X, y, w):
        k = w > 0
        X, y, w = X[k], y[k], w[k] / w[k].mean()
        self.const = float(y[0]) if len(np.unique(y)) == 1 else None
        if self.const is not None:
            return self
        if self.kind == "lr":
            self.enc = OneHotEncoder(categories=[np.arange(l + 1) for l in self.levels],
                                     handle_unknown="ignore", drop=None).fit(X[:1])
            self.m = LogisticRegression(C=1.0, max_iter=400, tol=1e-4)
        else:
            self.m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_leaf_nodes=15,
                                                    min_samples_leaf=50, l2_regularization=1.0,
                                                    early_stopping=False, random_state=self.seed)
        self.m.fit(self._x(X), y, sample_weight=w)
        return self

    def prob(self, X):
        if self.const is not None:
            return np.full(len(X), self.const)
        return self.m.predict_proba(self._x(X))[:, 1]


def cells(X, a, y, w):
    """Adds up the weights of identical (x, group, outcome) rows."""
    M = np.column_stack([X, a, y])
    key = np.ravel_multi_index(M.T, M.max(0) + 1)
    u, i, inv = np.unique(key, return_index=True, return_inverse=True)
    return X[i], a[i], y[i], np.bincount(inv, weights=w)


def reweighing(a, y, w, groups):
    """Kamiran-Calders weights, multiplied into the survey weights. Groups outside `groups` keep theirs."""
    f = np.ones(len(y))
    inn = np.isin(a, groups)
    W = w[inn].sum()
    for g in groups:
        for c in (0, 1):
            s = (a == g) & (y == c)
            if s.any():
                f[s] = (w[a == g].sum() / W) * (w[inn & (y == c)].sum() / W) / (w[s].sum() / W)
    return w * f


class ExpGrad:
    """Exponentiated gradient for equalised odds (Agarwal et al. 2018) with survey weights.

    cost_pos: cost of a missed case relative to a false alarm. 1 = plain error rate.
    """
    def __init__(self, base, groups, eps=0.005, T=40, B=20.0, eta=2.0, cost_pos=1.0, soft=False):
        self.base, self.groups, self.eps, self.T = base, groups, eps, T
        self.B, self.eta, self.cost_pos, self.soft = B, eta, cost_pos, soft

    def fit(self, X, a, y, w):
        K = [(c, g) for c in (0, 1) for g in self.groups]
        inn = np.isin(a, self.groups)
        cw = np.where(y == 1, self.cost_pos, 1.0)
        W = (w * cw).sum()
        S = {k: (a == k[1]) & (y == k[0]) for k in K}
        Wk = {k: w[S[k]].sum() for k in K}
        Wc = {c: w[inn & (y == c)].sum() for c in (0, 1)}
        th = np.zeros(2 * len(K))
        H, err, gam = [], [], []
        for t in range(self.T):
            e = np.exp(th - th.max())
            lam = self.B * e / (np.exp(-th.max()) + e.sum())
            net = lam[:len(K)] - lam[len(K):]
            c = w * cw * np.where(y == 1, -1.0, 1.0) / W              # cost of predicting 1
            for j, k in enumerate(K):
                c[S[k]] += net[j] * w[S[k]] / Wk[k]
                s = inn & (y == k[0])
                c[s] -= net[j] * w[s] / Wc[k[0]]
            h = self.base().fit(X, (c < 0).astype(int), np.abs(c))
            p = h.prob(X)
            q = p if self.soft else (p >= 0.5).astype(float)
            H.append(h)
            err.append((w * cw * np.abs(y - q)).sum() / W)
            g = np.array([(w[S[k]] * q[S[k]]).sum() / Wk[k]
                          - (w[inn & (y == k[0])] * q[inn & (y == k[0])]).sum() / Wc[k[0]] for k in K])
            gam.append(g)
            th = th + self.eta / np.sqrt(t + 1) * np.concatenate([g - self.eps, -g - self.eps])
        E, G = np.array(err), np.array(gam)
        n = len(E)                                                  # best mixture, with a slack variable
        A = np.vstack([np.column_stack([G.T, -np.ones(len(K))]), np.column_stack([-G.T, -np.ones(len(K))])])
        r = linprog(np.append(E, self.B), A_ub=A, b_ub=np.full(2 * len(K), self.eps),
                    A_eq=[np.append(np.ones(n), 0)], b_eq=[1], bounds=[(0, None)] * (n + 1), method="highs")
        self.q = np.clip(r.x[:n], 0, None)
        self.mix = [(H[i], self.q[i]) for i in range(n) if self.q[i] > 1e-6]
        self.train_gap = np.abs(self.q @ G).max()
        return self

    def prob(self, X):
        out = 0
        for h, q in self.mix:
            p = h.prob(X)
            out = out + q * (p if self.soft else (p >= 0.5).astype(float))
        return out


def threshold_at(score, y, w, sens=0.80):
    """Largest threshold whose weighted sensitivity is at least `sens`. Positive = score >= threshold."""
    s, v = score[y == 1], w[y == 1]
    o = np.argsort(-s, kind="stable")
    c = np.cumsum(v[o]) / v.sum()
    return s[o][np.searchsorted(c, sens - 1e-12)]


def rates(pos, a, y, w, groups):
    """Weighted TPR and FPR of each group."""
    out = {}
    for g in groups:
        for c, n in ((1, "tpr"), (0, "fpr")):
            s = (a == g) & (y == c)
            out[(n, g)] = (w[s] * pos[s]).sum() / w[s].sum()
    return out
