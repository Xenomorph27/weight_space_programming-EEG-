"""Synthetic check of v5's within-block evaluation at real size (62 channels, 12 trials per class).

Usage: python tests/leak_test5.py eeg_jepa_5.py [people_per_case] [cases, e.g. AD]

Cases (all with slow drift over the session and the two-block order):
  A  no signal, random order inside each block   -> imagined and rest equal (both at or below chance)
  B  no signal, clustered order inside each block -> both may rise, but imagined - rest stays near 0
  C  weak signal, random order inside each block  -> imagined at or above rest (0.25 is near the detection limit)
  D  clear signal, random order inside each block -> imagined clearly above rest

With no signal, shuffled-fold scores sit below chance for both windows (a known small-sample effect of
cross-validation), so compare imagined with rest, not with chance.
"""
import os, sys, time, numpy as np, pandas as pd
os.environ["EEG_SMOKE"] = "1"
src = open(sys.argv[1], encoding="utf-8").read()
g = {}
exec(compile(src.split("T_START = time.time()", 1)[0], "v5", "exec"), g)
g["CFG"].update(folds=5, repeats=3, inner=4)
FS, TRIAL, REST = g["FS"], g["TRIAL"], g["REST"]
N_PEOPLE = int(sys.argv[2]) if len(sys.argv) > 2 else 3


def person(rng, name, signal, clustered, drift=0.6, C=62, per=12):
    blocks = []
    for lo, hi in ((0, 7), (7, 11)):
        z = np.repeat(np.arange(lo, hi), per)
        z = z[np.argsort(z + rng.normal(0, 1.5, len(z)))] if clustered else rng.permutation(z)
        blocks.append(z)
    y = np.concatenate(blocks)
    n, tpos = len(y), np.arange(len(y)) / len(y)
    gains = 1 + drift * np.stack([np.sin(2 * np.pi * (k % 5 + 1) * 0.3 * tpos + k) for k in range(C)], 1)
    X, R = [], []
    for i in range(n):
        for L, lab, out in ((REST, None, R), (TRIAL, y[i], X)):
            x = rng.standard_normal((C, L))
            if lab is not None and signal:
                t = np.arange(L) / FS
                x[lab % C] += signal * np.sin(2 * np.pi * (6 + 2 * (lab % 7)) * t + rng.uniform(0, 6.3))
            x = x * gains[i][:, None]
            x[1] += drift * tpos[i] * x[2]
            out.append(x)
    return dict(subj=name, ch=[f"E{k}" for k in range(C)], X=np.array(X, np.float16), y=y,
                rest=np.array(R, np.float16), rest_ok=np.ones(n, bool), think=np.arange(n) * 1800)


cases = {"A no signal, random order": dict(signal=0, clustered=False),
         "B no signal, clustered order": dict(signal=0, clustered=True),
         "C weak signal, random order": dict(signal=0.25, clustered=False),
         "D clear signal, random order": dict(signal=0.6, clustered=False)}
ONLY = sys.argv[3] if len(sys.argv) > 3 else "ABCD"   # e.g. "AD" runs cases A and D only
W = {"phoneme": 7 / 11, "word": 4 / 11}
for name, kw in cases.items():
    if name[0] not in ONLY:
        continue
    g["RESULTS"].clear()
    t0 = time.time()
    for s in range(N_PEOPLE):
        g["run_person"](person(np.random.default_rng(s), f"{name[0]}{s}", **kw))
    r = pd.DataFrame(g["RESULTS"])
    r = r[(r.protocol == "shuffled") & r.model.isin(["ts-lr", "ts-sel", "ens"])]
    r["bacc"] = r.bacc * r.task.map(W)
    t = 100 * r.groupby(["model", "window"]).bacc.sum().unstack() / N_PEOPLE
    t["diff"] = t.imagined - t.rest
    print(f"\n=== {name}: pooled % (chance 18.2), {N_PEOPLE} people, {(time.time() - t0) / N_PEOPLE:.0f}s per person")
    print(t.round(1).to_string(), flush=True)
