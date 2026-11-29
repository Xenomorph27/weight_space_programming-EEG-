"""Checks of v6's solver against sklearn and of the kernel's limits.

Usage: python tests/solver_check6.py eeg_jepa_6.py
1. lr_torch gives the same probabilities as sklearn's LogisticRegression (same objective).
2. klr on a linear kernel equals logistic regression on the features (v5's lr, span trick).
3. The shared + personal model with a² = 0 equals the own-trials-only model.
"""
import os, sys, numpy as np, torch
os.environ["EEG_SMOKE"] = "1"
src = open(sys.argv[1], encoding="utf-8").read()
g = {}
exec(compile(src.split("T_START = time.time()", 1)[0], "v6", "exec"), g)
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(0)
dev = g["K_DEV"]

# 1. same objective as sklearn
n, d, K = 120, 40, 5
X = rng.standard_normal((n, d)); y = rng.integers(0, K, n); y[:K] = np.arange(K)
X[np.arange(n), y] += 1.0
Xt = rng.standard_normal((30, d))
for C in (0.01, 0.1, 1.0):
    W, B = g["lr_torch"](torch.tensor(X, device=dev), y, K, C)
    p_t = torch.softmax(torch.tensor(Xt, device=dev) @ W + B[0], 1).cpu().numpy()
    p_s = LogisticRegression(C=C, max_iter=20000, tol=1e-12).fit(X, y).predict_proba(Xt)
    print(f"1. C={C}: max |p_torch - p_sklearn| = {np.abs(p_t - p_s).max():.2e}")
    assert np.abs(p_t - p_s).max() < 1e-4
print(f"   largest gradient at exit {g['SOLVER']['worst_grad']:.1e}")

# 2. kernel LR on many features equals v5's lr on the same (centred) features
n, d = 60, 3000
F = rng.standard_normal((n + 20, d)); y = np.repeat(np.arange(4), 15)
F[:n][np.arange(n), y] += 0.5
tr, te = np.arange(n), np.arange(n, n + 20)
Fc = F - F[tr].mean(0)
T = torch.tensor(Fc, device=dev)
f = g["klr"](T[tr] @ T[tr].T, y, 4, 0.1)
p_k = f(T[te] @ T[tr].T)
Ztr, Zte = g["span"](F[tr], F[te])
p_tight = LogisticRegression(C=0.1, max_iter=20000, tol=1e-12).fit(Ztr, y).predict_proba(Zte)
p_v5 = g["lr"](F[tr], y, F[te], 0.1, 4)   # v5's lr stops at sklearn's default tolerance (1e-4)
print(f"2. max |p_kernel - p_sklearn_converged| = {np.abs(p_k - p_tight).max():.2e}"
      f"  (v5's lr, default tolerance: {np.abs(p_k - p_v5).max():.2e})")
assert np.abs(p_k - p_tight).max() < 1e-4

# 3. a² = 0 limit: the shared + personal model equals the own-only model
data = [g["fake_subject"](f"Q{i}", 12, 8, rng) for i in range(3)]
P = g["prep"](data, "phoneme", "imagined")
S = g["Sources"](P, 0, "v4")
y0 = P[0]["y"]; tr = np.arange(0, len(y0), 2); te = np.arange(1, len(y0), 2)
Gtt, Gts = S.target(P[0]["Cv"], tr)
p_mtl0 = S.fit(1e-12, 1.0, Gtt, Gts, tr, te, y0[tr], 7)
p_own = g["own"](Gtt, S.S2, tr, te, y0[tr], 7)
print(f"3. max |p_mtl(a2=0) - p_own| = {np.abs(p_mtl0 - p_own).max():.2e}")
assert np.abs(p_mtl0 - p_own).max() < 1e-4
print("ALL SOLVER CHECKS PASSED")
