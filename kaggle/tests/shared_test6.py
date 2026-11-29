"""Synthetic check of v6 (shared + personal weights across people) at real size: 62 channels, 12 trials per class.

Usage: python tests/shared_test6.py eeg_jepa_6.py [people_per_case] [cases, e.g. AOSP]

Cases (all with slow drift over the session and the two-block order):
  A  no signal, each person has their own random order and drift  -> mtl imagined - rest near 0
  O  no signal, SAME label order and SAME drift for every person  -> the new leak path of pooling people:
     a shared model could read the label from position-in-block through the shared drift. The rest windows
     carry the same drift, so imagined - rest must still be near 0.
  S  weak signal shared by everyone (same channel and rhythm per class) -> mtl clearly above own and ts-lr
  P  person-specific signal (each person uses different channels)     -> mtl about as good as own (no big loss)

With no signal, shuffled-fold scores sit below chance for both windows (a known small-sample effect),
so compare imagined with rest, not with chance.
"""
import os, sys, time, numpy as np, pandas as pd
os.environ["EEG_SMOKE"] = "1"
src = open(sys.argv[1], encoding="utf-8").read()
g = {}
exec(compile(src.split("T_START = time.time()", 1)[0], "v6", "exec"), g)
g["CFG"].update(folds=5, repeats=3)
FS, TRIAL, REST = g["FS"], g["TRIAL"], g["REST"]
N_PEOPLE = int(sys.argv[2]) if len(sys.argv) > 2 else 6
ONLY = sys.argv[3] if len(sys.argv) > 3 else "AOSP"


def person(rng, name, signal=0.0, shared=True, order_rng=None, drift_rng=None, drift=0.6, C=62, per=12):
    orng = order_rng if order_rng is not None else rng
    blocks = [orng.permutation(np.repeat(np.arange(lo, hi), per)) for lo, hi in ((0, 7), (7, 11))]
    y = np.concatenate(blocks)
    n, tpos = len(y), np.arange(len(y)) / len(y)
    drng = drift_rng if drift_rng is not None else rng
    phase = drng.uniform(0, 6.3, C)
    gains = 1 + drift * np.stack([np.sin(2 * np.pi * (k % 5 + 1) * 0.3 * tpos + phase[k]) for k in range(C)], 1)
    chan = np.arange(C) if shared else rng.permutation(C)      # which channel carries each class
    amp = signal * rng.uniform(0.7, 1.3)                         # people differ in signal strength
    X, R = [], []
    for i in range(n):
        for L, lab, out in ((REST, None, R), (TRIAL, y[i], X)):
            x = rng.standard_normal((C, L))
            if lab is not None and signal:
                t = np.arange(L) / FS
                x[chan[lab % C]] += amp * np.sin(2 * np.pi * (6 + 2 * (lab % 7)) * t + rng.uniform(0, 6.3))
            x = x * gains[i][:, None]
            x[1] += drift * tpos[i] * x[2]
            out.append(x)
    return dict(subj=name, ch=[f"E{k}" for k in range(C)], X=np.array(X, np.float16), y=y,
                rest=np.array(R, np.float16), rest_ok=np.ones(n, bool), think=np.arange(n) * 1800)


def make(case, s):
    rng = np.random.default_rng(1000 * ord(case) + s)
    if case == "A":
        return person(rng, f"A{s}")
    if case == "O":
        return person(rng, f"O{s}", order_rng=np.random.default_rng(7), drift_rng=np.random.default_rng(8))
    if case == "S":
        return person(rng, f"S{s}", signal=0.25, shared=True)
    return person(rng, f"P{s}", signal=0.6, shared=False)


NAMES = {"A": "no signal, own order and drift", "O": "no signal, same order and drift for everyone",
         "S": "weak shared signal (0.25)", "P": "person-specific signal (0.6)"}
W = {"phoneme": 7 / 11, "word": 4 / 11}
for case in ONLY:
    g["RESULTS"].clear(); g["MTLP"].clear()
    t0 = time.time()
    people = [make(case, s) for s in range(N_PEOPLE)]
    g["run_all"](people, stages=("main",))
    r = pd.DataFrame(g["RESULTS"])
    r = r[r.protocol == "shuffled"]
    r["bacc"] = r.bacc * r.task.map(W)
    t = 100 * r.groupby(["model", "window"]).bacc.sum().unstack() / N_PEOPLE
    t["diff"] = t.imagined - t.rest
    per = r[r.window == "imagined"].groupby(["subject", "model"]).bacc.sum().unstack()
    gain = 100 * (per["mtl"] - per["own"])
    print(f"\n=== {case} {NAMES[case]}: pooled % (chance 18.2), {N_PEOPLE} people, {time.time() - t0:.0f}s")
    print(t.round(1).to_string())
    print(f"mtl - own on imagined: {gain.mean():+.1f} points, better for {(gain > 0).sum()}/{len(gain)} people", flush=True)
