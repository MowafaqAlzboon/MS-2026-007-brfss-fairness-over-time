"""Runs the plan. Every step saves its part, so a stopped run goes on where it was.

python brfss_run.py test  STEP ...   two halves of 2015, the second one with known shifts
python brfss_run.py final STEP ...   2015 against 2023; needs the lock file written by `lock`
Steps: point, boot, sensitivity
"""
import hashlib, json, os, sys, time
import numpy as np
from brfss_data import PREDICTORS, VALID, load
from brfss_models import Base
from brfss_analysis import Set, fit_all, gaps, persistence, ratio, risk, take, undiagnosed, updates
from brfss_performance import performance

HERE = os.path.dirname(os.path.abspath(__file__))
P15 = os.path.join(HERE, "..", "LLCP2015XPT", "LLCP2015.XPT")
P23 = os.environ.get("BRFSS_2023", os.path.join(HERE, "..", "LLCP2023XPT", "LLCP2023.XPT_"))
CODE = ["brfss_data.py", "brfss_models.py", "brfss_analysis.py", "brfss_performance.py", "brfss_run.py", "brfss_income_nr.py", "brfss_report.py",
        "brfss_checks.py", "brfss_sample.py", "brfss_tables.py", "codebook_counts.json"]
SEED, K = 20261217, 5


def digest():
    h = hashlib.sha256()
    for f in CODE:
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()


def data(mode, **kw):
    d15 = load(P15, 2015, cache=os.path.join(HERE, "cache_2015.npz"), **kw)
    if mode == "final":
        lock = json.load(open(os.path.join(HERE, "LOCK.json")))
        if lock["code_sha256"] != digest():
            raise SystemExit("The code changed after the lock. 2023 stays closed.")
        return d15, load(P23, 2023, cache=os.path.join(HERE, "cache_2023.npz"), **kw)
    r = np.random.default_rng(SEED).random(len(d15["y"]))       # the first 80% only, as in the earlier tests
    d = take(d15, r < .8)
    h = np.random.default_rng(1).random(len(d["y"])) < .5
    a, b = take(d, h), take(d, ~h)
    rng = np.random.default_rng(2)                              # known shifts: more obesity, fewer diagnoses at low income
    b["w"] = b["w"] * np.where(b["bmi"] == 4, 1.3, 1.0)
    drop = (b["y"] == 1) & (b["income"] == 0) & (rng.random(len(b["y"])) < .15)
    b["y"] = np.where(drop, 0, b["y"])
    return a, b


class Study:
    def __init__(self, d15, d23, attr, kind="gb", predictors=PREDICTORS, weighted=True):
        self.attr, self.kind = attr, kind
        self.levels = [max(VALID[p]) if p in VALID else 3 for p in predictors]
        if not weighted:
            d15, d23 = dict(d15, w=np.ones(len(d15["y"]))), dict(d23, w=np.ones(len(d23["y"])))
        self.d15, self.d23, self.pred = d15, d23, predictors
        self.A, self.B = Set(d15, attr, predictors), Set(d23, attr, predictors)
        g = np.random.default_rng(SEED)
        self.fold, self.val = g.integers(0, K, len(self.A.y)), g.random(len(self.A.y)) < .25
        self.up = np.random.default_rng(SEED + 1).random(len(self.B.y)) < .5
        self.parts = [((self.fold != k) & ~self.val, (self.fold != k) & self.val, self.fold == k) for k in range(K)]
        self.S = [tuple(Set(take(d15, s), attr, predictors) for s in p) for p in self.parts]
        self.U, self.V = Set(take(d23, self.up), attr, predictors), Set(take(d23, ~self.up), attr, predictors)

    def run(self, b15=None, b23=None, upd=True, T=20, seed=0, which=("rw", "eg"), attribution=True):
        """One full pass. b15 and b23 are bootstrap multipliers; the pipeline is refitted with them."""
        w15 = self.A.w if b15 is None else self.A.w * b15
        w23 = self.B.w if b23 is None else self.B.w * b23
        P15, P23, pos, prob, self.R15, self.R23 = {}, {}, {}, {}, {}, {}
        for k in range(K):
            (i, j, t), (tr, va, te) = self.parts[k], self.S[k]
            M = fit_all(tr, va, self.attr, self.kind, self.levels, w15[i], w15[j], T, seed + k, which)
            for n, (m, cut) in M.items():
                a, b = te.score(m), self.B.score(m)
                P15.setdefault(n, np.zeros(len(self.A.y)))[t] = a >= cut
                P23[n] = P23.get(n, 0) + (b >= cut).astype(float) / K
                self.R15.setdefault(n, np.zeros(len(self.A.y)))[t] = risk(m, a)
                self.R23[n] = self.R23.get(n, 0) + risk(m, b) / K
            if upd:
                _, p, q = updates(M, tr, va, self.U, self.V, self.attr, self.kind, self.levels, w23[self.up],
                               w23[~self.up], (w15[i], w15[j]), T, seed + k, rng_split=100 + k)
                for n, v in p.items():
                    pos[n] = pos.get(n, 0) + v / K
                for n, v in q.items():
                    prob[n] = prob.get(n, 0) + v / K
        self.P15, self.P23 = P15, P23
        r = ratio(self.A, self.B, w15, w23, seed) if attribution else None
        out = {"persistence": persistence(P15, P23, self.A, self.B, w15, w23, self.attr, r)}
        out["levels"] = {n: self.level(P15[n], self.A, w15) + self.level(P23[n], self.B, w23) for n in P15}
        out["support"] = r[2] if r else None
        if upd:
            wv = w23[~self.up]
            G = {n: np.abs(gaps(p, self.V, wv, self.attr)[0]) for n, p in pos.items()}
            out["updates"] = {n: dict(level=self.level(p, self.V, wv), R=G["U0"] - G[n], M=G["none"] - G[n],
                                      brier=float(np.average((prob[n] - self.V.y) ** 2, weights=wv)) if n in prob else None)
                              for n, p in pos.items() if n != "none"}
        return out

    def level(self, pos, s, w):
        g, r = gaps(pos, s, w, self.attr)
        n, p = np.bincount(s.y, weights=w), np.bincount(s.y, weights=w * pos)
        return [g.tolist(), r.tolist(), (100 * p / n)[::-1].tolist()]           # gaps, group rates, (TPR, FPR)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [clean(v) for v in o]
    return float(o) if isinstance(o, (np.floating, np.integer)) else o


def save(out, name, o):
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, name + ".json")
    with open(f"{p}.{os.getpid()}.tmp", "w") as f:
        json.dump(clean(o), f)
    os.replace(f"{p}.{os.getpid()}.tmp", p)


def has(out, name):
    return os.path.exists(os.path.join(out, name + ".json"))


def step_point(mode, out, attr):
    s = Study(*data(mode), attr)
    o = s.run()
    o["undiagnosed"] = undiagnosed(s.P15, s.P23, s.A, s.B, attr)
    rng, B = np.random.default_rng(SEED + 2), []
    r = ratio(s.A, s.B, s.A.w, s.B.w)
    for _ in range(1000 if mode == "final" else 200):                             # sampling only, frozen models
        p = persistence(s.P15, s.P23, s.A, s.B, s.A.w * s.A.boot(rng), s.B.w * s.B.boot(rng), attr, r)
        B.append({m: {k: v.tolist() for k, v in q.items()} for m, q in p.items()})
    o["sampling"] = B
    # placebo: the same statistic between random halves of 2015, where nothing changed
    pl = []
    for _ in range(1000):
        h = rng.random(len(s.A.y)) < .5
        p = persistence(s.P15, s.P15, s.A, s.A, s.A.w * h, s.A.w * ~h, attr)
        pl.append([p[m]["D"].tolist() for m in ("rw", "eg")])
    o["placebo"] = pl
    o["n"] = [len(s.A.y), len(s.B.y)]
    o["performance"] = [performance(S, P, R, np.random.default_rng([SEED, 7, i]), 300 if mode == "final" else 50)
                        for i, (S, P, R) in enumerate(((s.A, s.P15, s.R15), (s.B, s.P23, s.R23)))]
    save(out, f"point_{attr}", o)


def step_boot(mode, out, attr, first, last, limit=1e9):
    s, t0 = None, time.time()
    for b in range(first, last):
        if has(out, f"boot_{attr}_{b:03d}"):
            continue
        if time.time() - t0 > limit:
            return
        s = s or Study(*data(mode), attr)
        rng = np.random.default_rng([SEED, 3, b])
        save(out, f"boot_{attr}_{b:03d}", s.run(s.A.boot(rng), s.B.boot(rng), seed=1000 * (b + 1)))


SENS = {"borderline_excluded": dict(load=dict(drop_borderline=True)),
        "all_jurisdictions": dict(load=dict(all_jurisdictions=True)),
        "income_ranks": dict(attr="income_rank"),
        "group_as_predictor": dict(pred=PREDICTORS + ["income", "female"]),
        "with_cholesterol": dict(pred=PREDICTORS + ["chol"]),
        "without_consequences": dict(pred=[p for p in PREDICTORS if p not in ("genhlth", "walk", "chd", "stroke")]),
        "unweighted": dict(weighted=False),
        "logistic_regression": dict(kind="lr")}


def step_sensitivity(mode, out, name, group="income"):
    c = SENS[name]
    attr = c.get("attr", "income") if group == "income" else group
    s = Study(*data(mode, **c.get("load", {})), attr, c.get("kind", "gb"), c.get("pred", PREDICTORS), c.get("weighted", True))
    o = s.run(upd=False)
    rng, r = np.random.default_rng(SEED + 4), None
    o["sampling"] = [{m: {k: v.tolist() for k, v in q.items()} for m, q in
                      persistence(s.P15, s.P23, s.A, s.B, s.A.w * s.A.boot(rng), s.B.w * s.B.boot(rng), attr).items()}
                     for _ in range(500 if mode == "final" else 100)]
    save(out, f"sens_{group}_{name}", o)


if __name__ == "__main__":
    mode, step, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    out = os.path.join(HERE, "out_" + mode)
    t = time.time()
    if step == "point":
        step_point(mode, out, rest[0])
    elif step == "boot":
        step_boot(mode, out, rest[0], int(rest[1]), int(rest[2]), float(rest[3]) if len(rest) > 3 else 1e9)
    elif step == "sensitivity":
        step_sensitivity(mode, out, *rest)
    print(mode, step, rest, round(time.time() - t), "s")
