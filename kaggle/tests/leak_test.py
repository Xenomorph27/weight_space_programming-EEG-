"""Synthetic check of v4's evaluation: ts-lr / ts-lr-rc, blocked + shuffled, imagined vs rest null."""
import os, sys, numpy as np
os.environ["EEG_SMOKE"] = "1"
src = open(sys.argv[1], encoding="utf-8").read()
head = src.split("T_START = time.time()", 1)[0]
g = {}
exec(compile(head, "v4", "exec"), g)
g["CFG"].update(folds=5)
FS, TRIAL, REST, N = g["FS"], g["TRIAL"], g["REST"], g["N_CLS"]
from sklearn.model_selection import StratifiedKFold


NC = int(sys.argv[3]) if len(sys.argv) > 3 else 12


def person(rng, signal, drift, clustered, n=132, C=NC):
    y = np.repeat(np.arange(N), n // N)
    if clustered:   # each word mostly in its own part of the session, with some mixing
        y = y[np.argsort(y + rng.normal(0, 2.0, len(y)))]
    else:
        rng.shuffle(y)
    tpos = np.arange(n) / n
    # slow drift: channel gains and a channel-pair coupling change smoothly over the session
    gains = 1 + drift * np.stack([np.sin(2 * np.pi * (k + 1) * 0.3 * tpos + k) for k in range(C)], 1)   # (n, C)
    def seg(L, lab=None):
        x = rng.standard_normal((C, L))
        if lab is not None and signal:
            t = np.arange(L) / FS
            k = lab % C
            x[k] += signal * np.sin(2 * np.pi * (6 + lab) * t + rng.uniform(0, 6.3))
        return x
    X, R = [], []
    for i in range(n):
        for L, lab, out in ((REST, None, R), (TRIAL, y[i], X)):
            x = seg(L, lab) * gains[i][:, None]
            x[1] += drift * tpos[i] * x[2]           # coupling drifts too
            out.append(x)
    return dict(subj="S", ch=[f"E{k}" for k in range(C)], X=np.array(X, np.float32), y=y,
                rest=np.array(R, np.float32), rest_ok=np.ones(n, bool), think=np.arange(n) * 1800)


def score(d):
    refs = g["local_refs"](d)
    out = {}
    for fname, folds in (("blocked", g["blocked_folds"](len(d["y"]))),):
        for w in ("imagined", "rest"):
            W = d["X"][:, :, FS:FS + g["WIN"]] if w == "imagined" else d["rest"][:, :, g["REF_LEN"]:]
            for kind in ("ts-lr", "ts-lr-rc"):
                _, accs = g["run_model"](kind, W, d["y"], folds, None, NC, None, None, refs)
                out[(fname, w, kind)] = np.mean(accs)
    return out


ALL = {"A no signal, drift, clustered order": dict(signal=0, drift=0.6, clustered=True),
         "B signal, no drift, random order": dict(signal=0.6, drift=0, clustered=False),
         "C signal, drift, random order": dict(signal=0.6, drift=0.6, clustered=False),
         "D signal, drift, clustered order": dict(signal=0.6, drift=0.6, clustered=True)}
cases = {k: v for k, v in ALL.items() if k[0] in (sys.argv[4] if len(sys.argv) > 4 else "ABCD")}
g["CFG"]["rc_own"] = True
k, w = sys.argv[2].split(","); g["CFG"].update(rc_prev=int(k), rc_blend=float(w))
print("rc_prev, rc_blend", k, w)
for name, kw in cases.items():
    rs = [score(person(np.random.default_rng(s), **kw)) for s in range(int(sys.argv[5]) if len(sys.argv) > 5 else 4)]
    print(f"\n{name}   (chance 9.1)")
    for f in ("blocked",):
        for kind in ("ts-lr", "ts-lr-rc"):
            im = 100 * np.mean([r[(f, "imagined", kind)] for r in rs]); re = 100 * np.mean([r[(f, "rest", kind)] for r in rs])
            print(f"  {f:8s} {kind:8s} imagined {im:5.1f}  rest {re:5.1f}  diff {im - re:+5.1f}", flush=True)
