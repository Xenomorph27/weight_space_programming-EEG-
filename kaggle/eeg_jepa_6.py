# %% [markdown]
# # EEG v6: Kara One, shared weights across people
#
# **Why v6.** v5 showed a small, real signal inside each block: the v5 ensemble reached 22.5% on the pooled task (chance 18.2%), 5.8 points above the rest null (p = 0.005). But every v5 model learns from one person's trials only, about 12 per class. v6 lets each person's classifier borrow from the other 13 people.
#
# **The model (`mtl`)**
# - Every person's covariances are mapped to tangent space at **their own** mean covariance, centred, and scaled to a common size. This lines people up (Riemannian re-centring and stretching), and it uses no labels.
# - The weights for person *s* are `w_s = w_shared + v_s`. Both parts are L2-penalised, so the shared part is learned from everyone and each person keeps a small personal offset. This is fitted exactly as one logistic regression with a multi-person kernel: `K(i, j) = a²·xᵢ·xⱼ + b²·[same person]·xᵢ·xⱼ`.
# - `a² = b² = 1` is the pre-declared setting. With `a = 0` it is exactly a per-person model (`own`), and with `b = 0` it is one model for everyone (`pool`).
#
# **Protocol** (same as v5, so the numbers are comparable)
# - The same tasks: phoneme 7-way, word 4-way, pooled 11-way with the block known (chance 18.2%).
# - The same folds as v5: 3 × 5 stratified shuffled folds inside each block of the **test person**. The other 13 people are always fully in training; the test person's test fold never is.
# - The test person's tangent reference, centring and scale come from their training-fold trials only. The common scale comes from the other people only.
# - **Matched null:** the identical pipeline on the rest windows, with the other people's rest windows as the training people.
# - **Regression check:** `ts-lr` is computed exactly as in v5 and compared with v5's printed numbers.
#
# **Pre-declared**
# 1. Primary: pooled task, **net gain** of `mtl` over `ts-lr` = (gain on the imagined window) − (gain on the rest window), Wilcoxon over people. Subtracting the rest gain matters: in the synthetic test, people with the same label order and the same drift let a shared model gain on *both* windows with no signal at all (+2.5 points on imagined alone).
# 2. `mtl` imagined − rest (pooled), Wilcoxon over people.
# 3. Best-effort comparison: `mtl` against v5's `ens` (22.5%), per person.
#
# **Models**
#
# | Model | What it is | Stage |
# |---|---|---|
# | `ts-lr` | v5 baseline, unchanged (own trials only) | main |
# | `own` | the v6 features, own trials only (`a = 0`) | main |
# | `mtl` | shared + personal weights, `a² = b² = 1` | main |
# | `zero` | `mtl` trained on the other 13 people only: no labels from the test person (zero-shot) | main |
# | `mtl-low` | `mtl` with bands below 30 Hz only (muscle check) | extra |
# | `mtl-hi` | stronger sharing, `a² = 4` | extra |
# | `pool` | one model for everyone, `b = 0` | extra |
# | `ts-lda` | v5's best single model (picked after seeing v5, so secondary) | extra |
# | `ens6` | mean of `mtl` and `ts-lda` (secondary, same caveat) | extra |
#
# Extras also include a **few-shot curve** (the test person gives only 1, 2, 4 or 6 labelled trials per class) and **blocked folds** (contiguous, 2-trial gap). Extras run only while the time budget allows; the main stage always runs first.
#
# Outputs:
# - `results.csv`: every score
# - `order_within_block.csv`, `order_across_people.csv`: trial-order checks
# - `table_<task>_<window>.csv`: people × models
# - `headline.csv`, `paired.csv`, `curve.csv`, `regression_v5.csv`

# %%
import contextlib, glob, math, os, subprocess, time, traceback, warnings
from collections import Counter
import numpy as np, pandas as pd, scipy.io as sio
from scipy.signal import butter, sosfiltfilt, resample_poly
from scipy.stats import wilcoxon, chi2_contingency
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold
import torch
import torch.nn.functional as Fnn

warnings.filterwarnings("ignore")
SMOKE = os.environ.get("EEG_SMOKE") == "1"   # tiny synthetic run to test the code paths on CPU
FS = 128                 # common sample rate
BAND = (0.5, 45.0)
TRIAL = 5 * FS           # imagined-speech window, as cached
REST = int(4.5 * FS)     # rest ("clearing") window before each trial, as cached
EVAL = 4 * FS            # evaluated length for both windows
IMAG = (FS, FS + EVAL)   # imagined seconds 1-5
RESTW = (REST - EVAL, REST)   # last 4 s of rest
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "./work"
CACHE = f"{OUT}/cache"
os.makedirs(CACHE, exist_ok=True)

CFG = dict(folds=2 if SMOKE else 5, repeats=1 if SMOKE else 3, gap=2, C=0.1,
           shots=[1, 2] if SMOKE else [1, 2, 4, 6], budget_h=float(os.environ.get("EEG_BUDGET_H", 10.5)))
FINE = [(1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]
V4B = [(4, 8), (8, 13), (13, 30), (30, 45)]
LOWB = V4B[:3]
FEATSETS = {"v4": V4B, "low": LOWB}
ALL_BANDS = sorted(set(FINE + V4B))
BI = {b: i for i, b in enumerate(ALL_BANDS)}
SHARE = {"mtl": (1.0, 1.0), "mtl-hi": (4.0, 1.0), "pool": (1.0, 0.0)}   # (a² shared, b² personal)


def _bench(dev, n, size):
    if dev == "cuda" and not torch.cuda.is_available():
        return float("inf")
    a = torch.randn(n, size, size, dtype=torch.float64, device=dev)
    a = a @ a.transpose(-1, -2) + torch.eye(size, dtype=torch.float64, device=dev)
    best = float("inf")
    for _ in range(2):
        if dev == "cuda": torch.cuda.synchronize()
        t = time.time(); torch.linalg.eigh(a)
        if dev == "cuda": torch.cuda.synchronize()
        best = min(best, time.time() - t)
    return best


# Pick the faster device for each kind of work instead of assuming the GPU wins (float64 eigh).
TS_DEV = min(["cpu", "cuda"], key=lambda d: _bench(d, 256, 62))
K_DEV = min(["cpu", "cuda"], key=lambda d: _bench(d, 1, 400 if SMOKE else 1200))
DEV = TS_DEV             # used by the v5 feature code below
np.random.seed(0); torch.manual_seed(0)
print("tangent on", TS_DEV, "| kernel fits on", K_DEV, "|", torch.__version__, "SMOKE" if SMOKE else "", CFG)

# %% [markdown]
# ## 1. Load Kara One
# Same loader and cache as v3-v5 (`cache/karaone3_<id>.npz`). Attach the **eeg-jepa-5** output (or v3/v4) as an input so the cache is reused; otherwise Internet must be on (about 50 min).

# %%
def bandpass_resample(x, fs_in):
    sos = butter(4, BAND, btype="band", fs=fs_in, output="sos")
    g = math.gcd(int(fs_in), FS)
    out = []
    for i in range(0, x.shape[0], 8):
        xi = sosfiltfilt(sos, np.asarray(x[i:i + 8], np.float64), axis=-1)
        out.append(resample_poly(xi, FS // g, int(fs_in) // g, axis=-1).astype(np.float32))
    return np.concatenate(out)


def robust_stats(x):
    flat = x.reshape(x.shape[0], -1)
    med = np.median(flat, axis=1)
    q75, q25 = np.percentile(flat, [75, 25], axis=1)
    return med, np.maximum((q75 - q25) / 1.349, 1e-6)


def normalize(x, med, scale):
    shape = (-1, 1) if x.ndim == 2 else (1, -1, 1)
    return np.clip((x - med.reshape(shape)) / scale.reshape(shape), -20, 20).astype(np.float16)


def fetch(url, dest, attempts=20):
    for i in range(attempts):
        r = subprocess.run(["curl", "-L", "--fail", "-sS", "--retry", "5", "--retry-all-errors",
                            "-C", "-", "-o", dest, url])
        if r.returncode == 0:
            return
        time.sleep(10)
    raise RuntimeError(f"download failed: {url}")


KO_URL = "https://www.cs.toronto.edu/~complingweb/data/karaOne"
KO_SUBJ = ["MM05", "MM08", "MM09", "MM10", "MM11", "MM12", "MM14", "MM15",
           "MM16", "MM18", "MM19", "MM20", "MM21", "P02"]
KO_CLASSES = ["/diy/", "/iy/", "/m/", "/n/", "/piy/", "/tiy/", "/uw/", "gnaw", "knew", "pat", "pot"]
N_CLS = len(KO_CLASSES)
TASKS = {"phoneme": (0, 7), "word": (7, 11)}   # label ranges [lo, hi)


def load_karaone_subject(s):
    name = f"karaone3_{s}.npz"
    attached = glob.glob(f"/kaggle/input/**/cache/{name}", recursive=True)
    cache = attached[0] if attached else f"{CACHE}/{name}"
    if not os.path.exists(cache):
        tmp, arc = f"/tmp/ko/{s}", f"/tmp/ko/{s}.tar.bz2"
        os.makedirs(tmp, exist_ok=True)
        fetch(f"{KO_URL}/{s}.tar.bz2", arc)
        subprocess.run(["tar", "-xjf", arc, "-C", tmp, "--wildcards",
                        "*.set", "*.fdt", "*epoch_inds.mat", "*labels.txt"], check=True)
        os.remove(arc)
        setf = glob.glob(f"{tmp}/**/*.set", recursive=True)[0]
        d = os.path.dirname(setf)
        E = sio.loadmat(setf, squeeze_me=True, struct_as_record=False)["EEG"]
        ch = [c.labels.upper() for c in np.atleast_1d(E.chanlocs)]
        if isinstance(E.data, str):
            raw = np.fromfile(os.path.join(d, E.data), dtype="<f4").reshape(int(E.pnts), int(E.nbchan)).T
        else:
            raw = np.asarray(E.data, np.float32)
        x = bandpass_resample(raw, float(E.srate))
        del raw
        med, sc = robust_stats(x)
        ep = sio.loadmat(os.path.join(d, "epoch_inds.mat"))
        starts = lambda key: [int(np.asarray(v).ravel().astype(np.int64)[0]) for v in ep[key].ravel()]
        think, clear = starts("thinking_inds"), starts("clearing_inds")
        labels = [l.strip() for l in open(glob.glob(f"{tmp}/**/labels.txt", recursive=True)[0]) if l.strip()]
        assert len(think) == len(labels), (s, len(think), len(labels))
        to128 = lambda a: int(round((a - 1) * FS / float(E.srate)))
        X, y, R, ok, T = [], [], [], [], []
        for i, (a, lab) in enumerate(zip(think, labels)):
            i0 = to128(a)
            seg = x[:, i0:i0 + TRIAL]
            if seg.shape[1] != TRIAL:
                continue
            r0 = to128(clear[i]) if len(clear) == len(think) else -1
            rest = x[:, r0:r0 + REST] if r0 >= 0 else np.zeros((0, 0))
            good = rest.shape == (x.shape[0], REST)
            X.append(seg); y.append(KO_CLASSES.index(lab)); T.append(i0)
            R.append(rest if good else np.zeros((x.shape[0], REST), np.float32)); ok.append(good)
        np.savez(cache, ch=np.array(ch), cont=normalize(x, med, sc), X=normalize(np.stack(X), med, sc),
                 y=np.array(y), rest=normalize(np.stack(R), med, sc), rest_ok=np.array(ok), think=np.array(T))
        subprocess.run(["rm", "-rf", tmp])
    z = np.load(cache)
    return dict(subj=s, ch=list(z["ch"]), X=z["X"], y=z["y"], rest=z["rest"], rest_ok=z["rest_ok"], think=z["think"])


def fake_subject(s, C, per_class, rng, signal=1.0):
    """Synthetic stand-in for SMOKE runs: two blocks (phonemes, then words), a class rhythm on one channel."""
    ph = np.repeat(np.arange(7), per_class); wd = np.repeat(np.arange(7, 11), per_class)
    rng.shuffle(ph); rng.shuffle(wd)
    y = np.r_[ph, wd]
    t = np.arange(TRIAL) / FS
    X = rng.standard_normal((len(y), C, TRIAL)).astype(np.float32)
    X[np.arange(len(y)), y % C] += signal * np.sin(2 * np.pi * (5 + 2 * (y[:, None] % 7)) * t + rng.uniform(0, 6.3, (len(y), 1)))
    return dict(subj=s, ch=[f"E{k}" for k in range(C)], X=X.astype(np.float16), y=y,
                rest=rng.standard_normal((len(y), C, REST)).astype(np.float16),
                rest_ok=np.ones(len(y), bool), think=np.arange(len(y)) * 1800 + 100)


def lag1(z, K):
    T = np.zeros((K, K)); np.add.at(T, (z[:-1], z[1:]), 1)
    return T.max(1).sum() / (len(z) - 1)


def order_within(d):
    """Trial-order checks inside each block (labels and timing only)."""
    rows, rng = [], np.random.default_rng(0)
    y = d["y"]
    for task, (lo, hi) in TASKS.items():
        z, K = y[(y >= lo) & (y < hi)] - lo, hi - lo
        perms = [rng.permutation(z) for _ in range(1000)]
        null = np.array([lag1(p, K) for p in perms])
        tab = np.array([np.bincount(z[b], minlength=K) for b in np.array_split(np.arange(len(z)), 3)])
        rows.append(dict(subject=d["subj"], task=task, trials=len(z),
                         repeat_next=round(float((z[1:] == z[:-1]).mean()), 3),
                         repeat_if_random=round(float(np.mean([(p[1:] == p[:-1]).mean() for p in perms])), 3),
                         lag1_guess=round(float(lag1(z, K)), 3), lag1_if_random=round(float(null.mean()), 3),
                         lag1_p=round(float((np.sum(null >= lag1(z, K)) + 1) / 1001), 3),
                         class_x_third_chi2_p=round(float(chi2_contingency(tab)[1]), 3)))
    return rows


def check_blocks(d):
    y = d["y"]
    ph, wd = np.flatnonzero(y < 7), np.flatnonzero(y >= 7)
    assert len(ph) and len(wd) and ph.max() < wd.min(), f"{d['subj']}: phoneme and word trials are not two blocks"



def align_channels(data):
    """Pooling people needs the same channels in the same order for everyone."""
    common = [c for c in data[0]["ch"] if all(c in d["ch"] for d in data)]
    for d in data:
        dropped = [c for c in d["ch"] if c not in common]
        if dropped:
            print(f"{d['subj']}: dropping channels not shared by everyone: {dropped}")
        if d["ch"] != common:
            pos = [d["ch"].index(c) for c in common]
            d["X"], d["rest"], d["ch"] = d["X"][:, pos], d["rest"][:, pos], list(common)
    assert all(d["ch"] == common for d in data)
    print(f"{len(common)} channels shared by all {len(data)} people")


def order_across(data, n_perm=200):
    """Do different people get the same label order inside a block? A model trained across people
    could then read the label from the position in the block (for example through shared drift)."""
    rows, rng = [], np.random.default_rng(0)
    for task, (lo, hi) in TASKS.items():
        seqs = [d["y"][(d["y"] >= lo) & (d["y"] < hi)] - lo for d in data]

        def agree(ss):
            v = [(ss[i][:m] == ss[j][:m]).mean() for i in range(len(ss)) for j in range(i + 1, len(ss))
                 for m in [min(len(ss[i]), len(ss[j]))]]
            return float(np.mean(v)), int(np.sum(np.array(v) > 0.5))

        obs, same = agree(seqs)
        null = np.array([agree([rng.permutation(s) for s in seqs])[0] for _ in range(n_perm)])
        rows.append(dict(task=task, people=len(seqs), same_label_same_position=round(obs, 3),
                         if_random=round(float(null.mean()), 3), p=round(float((np.sum(null >= obs) + 1) / (n_perm + 1)), 3),
                         pairs_over_half_identical=same))
    return pd.DataFrame(rows)


T_LOAD = time.time()
if SMOKE:
    rng = np.random.default_rng(0)
    DATA = [fake_subject(f"K{i}", 12, 6, rng) for i in range(3)]
else:
    DATA = []
    for s in KO_SUBJ:
        try:
            DATA.append(load_karaone_subject(s))
            print(f"Kara One {s}: {DATA[-1]['X'].shape}, rest windows ok {DATA[-1]['rest_ok'].sum()}  "
                  f"[{time.time() - T_LOAD:.0f}s]", flush=True)
        except Exception as e:
            print(f"Kara One {s} skipped: {e!r}", flush=True)
for d in DATA:
    o = np.argsort(d["think"], kind="stable")
    for k in ("X", "y", "rest", "rest_ok", "think"):
        d[k] = d[k][o]
    check_blocks(d)
assert len(DATA) >= 2, "too few people loaded"
align_channels(DATA)

ORDER = pd.DataFrame([r for d in DATA for r in order_within(d)])
ORDER.to_csv(f"{OUT}/order_within_block.csv", index=False)
print("\nOrder inside each block. Random order means: repeat_next close to repeat_if_random, lag1_p > 0.05, chi2 p > 0.05.")
print(ORDER.to_string(index=False))
flag = ORDER[(ORDER.lag1_p < 0.01) | (ORDER.class_x_third_chi2_p < 0.01)]
if len(flag):
    print("NOTE: order structure inside a block for:", flag[["subject", "task"]].values.tolist(),
          "- compare shuffled and blocked folds for these people.")
ACROSS = order_across(DATA)
ACROSS.to_csv(f"{OUT}/order_across_people.csv", index=False)
print("\nSame label at the same position in the block, across pairs of people (random: if_random, p > 0.05):")
print(ACROSS.to_string(index=False))
if (ACROSS.p < 0.05).any():
    print("NOTE: people share part of their label order. A shared model could use position in the block; "
          "the rest null and blocked folds are the checks for this.")

# %% [markdown]
# ## 2. Features and models
# - **Band covariances** and the **v5 baseline** (`ts-lr`, `ts-lda`) are copied from v5 unchanged.
# - **v6 features:** each person's tangent space at their own mean covariance, centred, and divided by their own RMS size; then everyone is multiplied by the median size of the training people. The test person uses only training-fold trials for all of this.
# - **Shared + personal logistic regression** is fitted exactly through its kernel: eigendecompose the training kernel, fit an L2 logistic regression on those coordinates (L-BFGS in float64), and project test trials the same way. This equals fitting `w_shared + v_person` on the full 7,812 features.

# %%
def band_masks(L):
    f = torch.fft.rfftfreq(L, 1 / FS).to(DEV)
    return torch.stack([((f >= lo) & (f < hi)).float() for lo, hi in ALL_BANDS])


@torch.no_grad()
def band_covs(X, bs=64):
    """X (n, C, L) numpy -> shrunk band covariances (n, B, C, C), float64 on DEV."""
    out, L = [], X.shape[-1]
    m = band_masks(L)
    for i in range(0, len(X), bs):
        x = torch.tensor(np.asarray(X[i:i + bs], np.float32), device=DEV)
        xb = torch.fft.irfft(torch.fft.rfft(x, dim=-1)[:, None] * m[None, :, None], n=L, dim=-1)
        c = (xb @ xb.transpose(-1, -2) / L).double()
        tr = c.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None]
        out.append(0.9 * c + 0.1 * tr * torch.eye(c.shape[-1], device=DEV, dtype=c.dtype))
    return torch.cat(out)


def isqrtm(c):
    e, V = torch.linalg.eigh(c)
    return V @ torch.diag_embed(e.clamp_min(1e-12) ** -0.5) @ V.transpose(-1, -2)


@torch.no_grad()
def ts_feats(Cv, tr, bands):
    """Tangent-space features of all trials for a band set, reference = mean of training trials."""
    c = Cv[:, [BI[b] for b in bands]]
    ref = isqrtm(c[tr].mean(0))
    e, V = torch.linalg.eigh(ref @ c @ ref)
    Lg = V @ torch.diag_embed(torch.log(e.clamp_min(1e-12))) @ V.transpose(-1, -2)
    C = c.shape[-1]
    iu = torch.triu_indices(C, C, device=DEV)
    w = torch.where(iu[0] == iu[1], 1.0, math.sqrt(2.0)).to(DEV, Lg.dtype)
    return (Lg[..., iu[0], iu[1]] * w).reshape(len(c), -1).cpu().numpy()


def bp_feats(Cv):
    """Log band power per channel in the fine bands (diagonal of the band covariances)."""
    c = Cv[:, [BI[b] for b in FINE]]
    return torch.log(c.diagonal(dim1=-2, dim2=-1)).reshape(len(c), -1).cpu().numpy()


def span(Ftr, Fte):
    mu = Ftr.mean(0)
    A = Ftr - mu
    _, S, Vt = np.linalg.svd(A, full_matrices=False)
    V = Vt[: int((S > S[0] * 1e-9).sum())].T
    return A @ V, (Fte - mu) @ V


def probs(clf, Z, K):
    P = np.zeros((len(Z), K))
    P[:, clf.classes_] = clf.predict_proba(Z)
    return P


def lr(Ftr, ytr, Fte, C, K):
    Ztr, Zte = span(Ftr, Fte)
    return probs(LogisticRegression(C=C, max_iter=5000).fit(Ztr, ytr), Zte, K)


def lda(Ftr, ytr, Fte, K):
    Ztr, Zte = span(Ftr, Fte)
    return probs(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Ztr, ytr), Zte, K)


def bp_lr(Ftr, ytr, Fte, K):
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    return probs(LogisticRegression(C=0.1, max_iter=5000).fit((Ftr - mu) / sd, ytr), (Fte - mu) / sd, K)



def ts_lda(Cv, tr, te, y, K):
    F = ts_feats(Cv, tr, FINE)
    return lda(F[tr], y[tr], F[te], K)


@torch.no_grad()
def unit_ts(c, ref):
    """Tangent space at the mean of the `ref` trials, centred on them and divided by their RMS norm.
    c: (n, B, C, C) float64 on TS_DEV. Returns features on K_DEV and the RMS norm before scaling."""
    r = isqrtm(c[ref].mean(0))
    e, V = torch.linalg.eigh(r @ c @ r)
    Lg = V @ torch.diag_embed(torch.log(e.clamp_min(1e-12))) @ V.transpose(-1, -2)
    C = c.shape[-1]
    iu = torch.triu_indices(C, C, device=c.device)
    w = torch.where(iu[0] == iu[1], 1.0, math.sqrt(2.0)).to(c.device, Lg.dtype)
    F = (Lg[..., iu[0], iu[1]] * w).reshape(len(c), -1)
    F = F - F[ref].mean(0)
    s = F[ref].pow(2).sum(1).mean().sqrt()
    return (F / s).to(K_DEV), float(s)


SOLVER = dict(worst_grad=0.0)


def lr_torch(Z, y, K, C, groups=None):
    """Multinomial L2 logistic regression, same objective as sklearn: C * sum(log loss) + 0.5 * ||W||².
    Intercepts are unpenalised: one per class, or one per class and person when `groups` is given."""
    n, d = Z.shape
    g = np.zeros(n, int) if groups is None else np.asarray(groups)
    X = torch.cat([Z, Fnn.one_hot(torch.as_tensor(g, device=Z.device), int(g.max()) + 1).to(Z.dtype)], 1)
    yt = torch.as_tensor(np.asarray(y), device=Z.device)
    W = torch.zeros(X.shape[1], K, dtype=Z.dtype, device=Z.device, requires_grad=True)
    lam = 1.0 / (C * n)
    opt = torch.optim.LBFGS([W], lr=1, max_iter=3000, max_eval=4000, tolerance_grad=1e-6,
                            tolerance_change=1e-10, history_size=30, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = Fnn.cross_entropy(X @ W, yt) + 0.5 * lam * (W[:d] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    closure()
    SOLVER["worst_grad"] = max(SOLVER["worst_grad"], float(W.grad.abs().max()))
    return W.detach()[:d], W.detach()[d:]


def klr(Ktr, ytr, K, C, groups=None, test_group=0):
    """Kernel logistic regression, exact for a linear kernel: fit on the eigen-coordinates of the training kernel.
    Returns a function mapping a test-by-train kernel block to class probabilities. With `groups`, every person
    has their own intercepts and test trials use those of `test_group` (the average for a new person)."""
    e, U = torch.linalg.eigh(Ktr)
    keep = e > e.max() * 1e-10
    P = U[:, keep] / e[keep].sqrt()
    W, B = lr_torch(Ktr @ P, ytr, K, C, groups)
    b = B.mean(0) if test_group is None else B[test_group]

    def predict(Kte):
        return torch.softmax((Kte @ P) @ W + b, 1).cpu().numpy()
    return predict


def prep(data, task, window):
    """Per person: labels and band covariances for one task and window, plus all-trial v6 features
    (used when that person is a training person)."""
    lo, hi = TASKS[task]
    P = []
    for d in data:
        idx = np.flatnonzero(d["rest_ok"].astype(bool) & (d["y"] >= lo) & (d["y"] < hi))
        arr, (a, b) = (d["X"], IMAG) if window == "imagined" else (d["rest"], RESTW)
        p = dict(subj=d["subj"], y=d["y"][idx] - lo, Cv=band_covs(arr[idx][:, :, a:b]))
        allr = np.arange(len(idx))
        for fs, bands in FEATSETS.items():
            p["U", fs], p["s", fs] = unit_ts(p["Cv"][:, [BI[x] for x in bands]], allr)
        P.append(p)
    return P


class Sources:
    """The other people for one test person and one feature set: features, labels, person ids, Gram matrix."""
    def __init__(self, P, t, fs):
        src = [p for i, p in enumerate(P) if i != t]
        self.U = torch.cat([p["U", fs] for p in src])
        self.y = np.concatenate([p["y"] for p in src])
        self.pid = np.concatenate([np.full(len(p["y"]), i) for i, p in enumerate(src)])
        pid = torch.as_tensor(self.pid, device=K_DEV)
        self.G = self.U @ self.U.T
        self.Gm = self.G * (pid[:, None] == pid[None, :])
        self.S2 = float(np.median([p["s", fs] for p in src])) ** 2
        self.bands = [BI[x] for x in FEATSETS[fs]]
        self.zero = None

    def target(self, Cv, ref):
        T, _ = unit_ts(Cv[:, self.bands], ref)
        return T @ T.T, T @ self.U.T

    def fit(self, a2, b2, Gtt, Gts, lab, te, ylab, K):
        """Shared (a²) + personal (b²) model on all training people plus the test person's labelled trials."""
        Ktr = torch.cat([torch.cat([a2 * self.G + b2 * self.Gm, a2 * Gts[lab].T], 1),
                         torch.cat([a2 * Gts[lab], (a2 + b2) * Gtt[lab][:, lab]], 1)])
        Kte = torch.cat([a2 * Gts[te], (a2 + b2) * Gtt[te][:, lab]], 1)
        if b2 > 0:   # personal weights come with personal intercepts; the test person is the last group
            tg = int(self.pid.max()) + 1
            f = klr(self.S2 * Ktr, np.r_[self.y, ylab], K, CFG["C"], np.r_[self.pid, np.full(len(lab), tg)], tg)
        else:        # pool: one model, one set of intercepts, for everyone
            f = klr(self.S2 * Ktr, np.r_[self.y, ylab], K, CFG["C"])
        return f(self.S2 * Kte)

    def fit_zero(self, Gts, te, K):
        """mtl trained on the training people only; for a new person only the shared part applies,
        with the average of the training people's intercepts."""
        if self.zero is None:
            a2, b2 = SHARE["mtl"]
            self.zero = (a2, klr(self.S2 * (a2 * self.G + b2 * self.Gm), self.y, K, CFG["C"], self.pid, None))
        a2, f = self.zero
        return f(self.S2 * a2 * Gts[te])


def own(Gtt, S2, lab, te, ylab, K):
    f = klr(S2 * Gtt[lab][:, lab], ylab, K, CFG["C"])
    return f(S2 * Gtt[te][:, lab])


def shuffled_splits(y):
    return [(r, f, tr, te) for r in range(CFG["repeats"])
            for f, (tr, te) in enumerate(StratifiedKFold(CFG["folds"], shuffle=True, random_state=r).split(y, y))]


def blocked_splits(n):
    out = []
    for f, (a, b) in enumerate(KFold(CFG["folds"], shuffle=False).split(np.arange(n))):
        out.append((0, f, a[(a < b.min() - CFG["gap"]) | (a > b.max() + CFG["gap"])], b))
    return out


def few_shot(y, tr, k, seed):
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.permutation(tr[y[tr] == c])[:k] for c in np.unique(y[tr])]))


RESULTS, MTLP = [], {}


def record(**r):
    RESULTS.append(r)
    pd.DataFrame(RESULTS).to_csv(f"{OUT}/results.csv", index=False)


@contextlib.contextmanager
def guard(name):
    try:
        yield
    except Exception:
        print(f"FAILED: {name}\n{traceback.format_exc()}", flush=True)


def run_target(P, t, task, window, stage):
    p, K = P[t], TASKS[task][1] - TASKS[task][0]
    y, Cv = p["y"], p["Cv"]
    S = {fs: Sources(P, t, fs) for fs in (["v4", "low"] if stage == "check" else ["v4"])}
    keyp = (p["subj"], task, window)

    def score(proto, models, splits, shots=-1):
        reps = sorted({r for r, *_ in splits})
        pred = {m: {r: np.zeros((len(y), K)) for r in reps} for m in models}
        for r, f, tr, te in splits:
            lab = tr if shots < 0 else few_shot(y, tr, shots, 100 * r + f)
            G = {fs: S[fs].target(Cv, tr) for fs in S}
            out = {}
            for m in models:
                if m == "ts-lr":
                    F = ts_feats(Cv, lab, V4B)
                    out[m] = lr(F[lab], y[lab], F[te], 0.1, K)
                elif m == "ts-lda":
                    out[m] = ts_lda(Cv, lab, te, y, K)
                elif m == "own":
                    out[m] = own(G["v4"][0], S["v4"].S2, lab, te, y[lab], K)
                elif m == "zero":
                    out[m] = S["v4"].fit_zero(G["v4"][1], te, K)
                elif m == "mtl-low":
                    out[m] = S["low"].fit(*SHARE["mtl"], *G["low"], lab, te, y[lab], K)
                elif m == "ens6":
                    out[m] = (MTLP[keyp][r][te] + out["ts-lda"]) / 2
                else:
                    out[m] = S["v4"].fit(*SHARE[m], *G["v4"], lab, te, y[lab], K)
            for m in models:
                pred[m][r][te] = out[m]
        if proto == "shuffled" and "mtl" in models and shots < 0:
            MTLP[keyp] = pred["mtl"]
        for m in models:
            s = [balanced_accuracy_score(y, pred[m][r].argmax(1)) for r in reps]
            record(subject=p["subj"], task=task, window=window, protocol=proto, model=m, shots=shots,
                   bacc=float(np.mean(s)), bacc_sd=float(np.std(s)), chance=1 / K)

    if stage == "main":
        score("shuffled", ["ts-lr", "own", "mtl", "zero"], shuffled_splits(y))
    elif stage == "check":
        score("shuffled", ["mtl-low"], shuffled_splits(y))
        score("blocked", ["ts-lr", "mtl"], blocked_splits(len(y)))
    elif stage == "curve":
        first = [s for s in shuffled_splits(y) if s[0] == 0]
        for k in CFG["shots"]:
            score("curve", ["own", "mtl"], first, shots=k)
    elif stage == "more":
        models = ["mtl-hi", "pool", "ts-lda"] + (["ens6"] if keyp in MTLP else [])
        score("shuffled", models, shuffled_splits(y))


def show(task, window, protocol="shuffled", shots=-1):
    r = pd.DataFrame(RESULTS)
    r = r[(r.task == task) & (r.window == window) & (r.protocol == protocol) & (r.shots == shots)]
    if len(r):
        t = r.pivot_table(index="subject", columns="model", values="bacc", sort=False)
        t.loc["MEAN"] = t.mean()
        print(f"\n{task}, {window}, {protocol}{'' if shots < 0 else f', {shots} per class'} (%):")
        print((100 * t).round(1).to_string(), flush=True)


STAGES = {"main": "shuffled folds: ts-lr, own, mtl, zero",
          "check": "muscle check (mtl-low) and blocked folds",
          "curve": "few-shot curve (own vs mtl)",
          "more": "secondary models: mtl-hi, pool, ts-lda, ens6"}


def run_all(data, stages=tuple(STAGES), t0=None):
    t0 = time.time() if t0 is None else t0
    for stage in stages:
        for task in TASKS:
            for window in ("imagined", "rest"):
                used = (time.time() - t0) / 3600
                if stage != "main" and used > CFG["budget_h"]:
                    print(f"SKIPPED (time budget, {used:.1f} h used): {stage} {task} {window}", flush=True)
                    continue
                t1 = time.time()
                with guard(f"{stage} {task} {window}"):
                    P = prep(data, task, window)
                    for t in range(len(P)):
                        with guard(f"{stage} {task} {window} {P[t]['subj']}"):
                            run_target(P, t, task, window, stage)
                    del P
                print(f"[{stage}] {task} {window} done in {(time.time() - t1) / 60:.1f} min "
                      f"(total {(time.time() - t0) / 3600:.2f} h)", flush=True)
                if stage == "main":
                    show(task, window)
        print(f"Stage '{stage}' ({STAGES[stage]}) finished, total {(time.time() - t0) / 3600:.2f} h", flush=True)


# %% [markdown]
# ## 3. Run
# Stages run in order: `main` (the pre-declared models), then `check`, `curve` and `more` while the time budget (10.5 h by default) lasts.

# %%
T_START = time.time()
run_all(DATA, t0=T_LOAD)
print(f"\nAll stages done in {(time.time() - T_START) / 60:.1f} min. Largest gradient left by the solver: {SOLVER['worst_grad']:.1e}")

# %% [markdown]
# ## 4. Results
# - **Regression check:** v6's `ts-lr` against v5's printed numbers. They should agree to rounding.
# - **Tables, headline** (imagined − rest), **pre-declared rows**, **null check**, **paired gains**, **few-shot curve**, **blocked folds**.

# %%
# v5 printed values (shuffled folds, %), in KO_SUBJ order, for the regression check and the comparison with v5's ens.
V5 = {("ts-lr", "phoneme", "imagined"): [20.6, 6.7, 18.7, 33.3, 12.3, 9.9, 12.7, 16.3, 18.3, 18.3, 13.9, 11.9, 15.5, 19.4],
      ("ts-lr", "phoneme", "rest"): [12.7, 10.8, 11.9, 17.1, 14.7, 11.9, 8.3, 14.3, 17.1, 13.9, 13.1, 11.9, 7.9, 16.2],
      ("ts-lr", "word", "imagined"): [15.0, 22.2, 31.2, 34.7, 27.1, 16.7, 30.6, 28.5, 22.9, 36.8, 30.6, 34.7, 30.6, 28.9],
      ("ts-lr", "word", "rest"): [20.6, 29.9, 27.8, 31.9, 23.6, 33.3, 14.6, 32.6, 25.7, 28.5, 22.2, 29.9, 10.4, 27.2],
      ("v5-ens", "pooled", "imagined"): [17.6, 16.7, 28.5, 33.8, 17.9, 17.9, 27.5, 25.3, 18.9, 26.0, 19.7, 18.7, 21.0, 26.1],
      ("v5-ens", "pooled", "rest"): [15.4, 17.0, 17.4, 18.4, 19.7, 17.7, 11.6, 15.7, 17.4, 17.7, 17.4, 19.9, 11.4, 18.4]}

res = pd.DataFrame(RESULTS)
W = {"phoneme": 7 / 11, "word": 4 / 11}
CH = {"phoneme": 1 / 7, "word": 1 / 4, "pooled": 2 / 11}
both = res[res.task.isin(W)].groupby(["subject", "window", "protocol", "model", "shots"]).task.transform("nunique") == 2
pool_ = (res[res.task.isin(W) & both].assign(bacc=lambda t: t.bacc * t.task.map(W))
         .groupby(["subject", "window", "protocol", "model", "shots"], as_index=False).bacc.sum()
         .assign(task="pooled", chance=2 / 11))
res = pd.concat([res, pool_], ignore_index=True)
res.to_csv(f"{OUT}/results.csv", index=False)
if not SMOKE:
    v5 = pd.DataFrame([dict(subject=s, model=m, task=t, window=w, bacc=v / 100)
                       for (m, t, w), vals in V5.items() for s, v in zip(KO_SUBJ, vals)])
    res = pd.concat([res, v5.assign(protocol="shuffled", shots=-1, chance=lambda d: d.task.map(CH))], ignore_index=True)
MAIN = ["ts-lr", "own", "mtl", "zero", "mtl-low", "mtl-hi", "pool", "ts-lda", "ens6", "v5-ens"]


def table(task, window, proto="shuffled", shots=-1):
    t = res[(res.task == task) & (res.window == window) & (res.protocol == proto) & (res.shots == shots)]
    t = t.pivot_table(index="subject", columns="model", values="bacc")
    t = t[[m for m in MAIN if m in t]]
    t.loc["MEAN"] = t.mean()
    return t


def wil(diff):
    diff = diff.dropna()
    try:
        return float(wilcoxon(diff).pvalue) if (diff != 0).sum() >= 5 else float("nan")
    except ValueError:
        return float("nan")


if not SMOKE:
    rows = []
    for (m, task, window), vals in V5.items():
        if m != "ts-lr":
            continue
        new = res[(res.model == "ts-lr") & (res.task == task) & (res.window == window) & (res.protocol == "shuffled")
                  & (res.shots == -1) & (res.subject.isin(KO_SUBJ))].set_index("subject").bacc.reindex(KO_SUBJ) * 100
        for s, v_old in zip(KO_SUBJ, vals):
            rows.append(dict(subject=s, task=task, window=window, v5=v_old, v6=round(float(new[s]), 2),
                             diff=round(float(new[s]) - v_old, 2)))
    REG = pd.DataFrame(rows)
    REG.to_csv(f"{OUT}/regression_v5.csv", index=False)
    worst = REG["diff"].abs().max()
    print(f"\nRegression check, ts-lr v6 against v5 (largest difference {worst:.2f} points):",
          "PASSED" if worst <= 0.15 else "FAILED - v6 and v5 are not on the same folds or features; do not compare them")

TAB = {}
for task in CH:
    for window in ("imagined", "rest"):
        TAB[task, window] = t = table(task, window)
        t.to_csv(f"{OUT}/table_{task}_{window}.csv")
        print(f"\n{task}, {window} window, shuffled folds, balanced accuracy % (chance {100 * CH[task]:.1f}):")
        print((100 * t).round(1).to_string())

rows = []
for task in CH:
    im, re_ = TAB[task, "imagined"].drop("MEAN"), TAB[task, "rest"].drop("MEAN")
    for m in MAIN:
        if m in im and m in re_:
            diff = im[m] - re_[m]
            rows.append(dict(task=task, model=m, chance=round(100 * CH[task], 1),
                             imagined=round(100 * im[m].mean(), 1), rest=round(100 * re_[m].mean(), 1),
                             imagined_minus_rest=round(100 * diff.mean(), 1), people_above=int((diff > 0).sum()),
                             people=int(diff.notna().sum()), p_vs_rest=round(wil(diff), 4),
                             imagined_minus_chance=round(100 * (im[m].mean() - CH[task]), 1),
                             p_vs_chance=round(wil(im[m] - CH[task]), 4),
                             rest_p_vs_chance=round(wil(re_[m] - CH[task]), 4)))
HEAD = pd.DataFrame(rows)
HEAD.to_csv(f"{OUT}/headline.csv", index=False)
print("\nHEADLINE (shuffled folds inside each block; percentage points, Wilcoxon over people):")
print(HEAD.to_string(index=False))

rows = []
for task in CH:
    im, re_ = TAB[task, "imagined"].drop("MEAN"), TAB[task, "rest"].drop("MEAN")
    pairs = [("ts-lr", "mtl"), ("own", "mtl"), ("ts-lr", "own"), ("v5-ens", "mtl"), ("zero", "mtl"),
             ("mtl-low", "mtl"), ("mtl", "mtl-hi"), ("mtl", "pool"), ("v5-ens", "ens6"), ("ts-lda", "ens6")]
    for a, b in pairs:
        if a in im and b in im:
            diff = (im[b] - im[a]).dropna()
            row = dict(task=task, base=a, new=b, gain_points=round(100 * diff.mean(), 2), wins=int((diff > 0).sum()),
                       losses=int((diff < 0).sum()), wilcoxon_p=round(wil(diff), 4))
            if a in re_ and b in re_:   # the same gain on the rest window, and the net gain (imagined gain - rest gain)
                net = (diff - (re_[b] - re_[a])).dropna()
                row.update(rest_gain=round(100 * (re_[b] - re_[a]).mean(), 2), net_gain=round(100 * net.mean(), 2),
                           net_wins=int((net > 0).sum()), net_p=round(wil(net), 4))
            rows.append(row)
PAIR = pd.DataFrame(rows)
PAIR.to_csv(f"{OUT}/paired.csv", index=False)

print("\nPRE-DECLARED (pooled task):")
pr = PAIR[(PAIR.task == "pooled") & (PAIR.base == "ts-lr") & (PAIR.new == "mtl")]
print("1. net gain of mtl over ts-lr (imagined gain - rest gain):")
print((pr[["gain_points", "rest_gain", "net_gain", "net_wins", "net_p"]].to_string(index=False) if len(pr) else "missing"))
hr = HEAD[(HEAD.task == "pooled") & (HEAD.model == "mtl")]
print("2. mtl imagined - rest:", hr[["imagined", "rest", "imagined_minus_rest", "people_above", "p_vs_rest"]].to_string(index=False) if len(hr) else "missing")
pe = PAIR[(PAIR.task == "pooled") & (PAIR.base == "v5-ens") & (PAIR.new == "mtl")]
print("3. mtl against v5's ens:", pe.to_string(index=False) if len(pe) else "missing")

bad = HEAD[(HEAD.rest_p_vs_chance < 0.05) & (HEAD.rest > HEAD.chance)]
if len(bad):
    print("\nWARNING: the rest null is above chance for:", bad[["task", "model"]].values.tolist(),
          "- something other than the imagined word predicts the label. Do not trust those rows.")
else:
    print("\nNull check passed: no model's rest-window score is significantly above chance.")

print("\nGains on the imagined window (shuffled folds); rest_gain = the same comparison on the null, net_gain = imagined gain - rest gain. mtl-low -> mtl adds only 30-45 Hz: a large gain there may be muscle:")
print(PAIR.to_string(index=False))

cv = res[res.protocol == "curve"]
if len(cv):
    rows = []
    for task in CH:
        for window in ("imagined", "rest"):
            for k in sorted(cv.shots.unique()):
                t = table(task, window, "curve", k).drop("MEAN")
                if {"own", "mtl"} <= set(t):
                    d = t.mtl - t.own
                    rows.append(dict(task=task, window=window, shots_per_class=k, own=round(100 * t.own.mean(), 1),
                                     mtl=round(100 * t.mtl.mean(), 1), gain=round(100 * d.mean(), 1),
                                     wins=int((d > 0).sum()), p=round(wil(d), 4)))
            z = TAB[task, window]
            if "zero" in z:
                rows.append(dict(task=task, window=window, shots_per_class=0, own=float("nan"),
                                 mtl=round(100 * z.zero.drop("MEAN").mean(), 1), gain=float("nan"), wins=0, p=float("nan")))
    CURVE = pd.DataFrame(rows).sort_values(["task", "window", "shots_per_class"])
    CURVE.to_csv(f"{OUT}/curve.csv", index=False)
    print("\nFew-shot curve (1 repeat; shots_per_class 0 = zero-shot model; % balanced accuracy):")
    print(CURVE.to_string(index=False))

bl = res[res.protocol == "blocked"]
if len(bl):
    print("\nSensitivity: blocked folds inside each block, mean % over people:")
    t = bl.pivot_table(index=["task", "model"], columns="window", values="bacc")
    t["imagined_minus_rest"] = t.imagined - t.rest
    print((100 * t).round(1).to_string())
print(f"\nTotal time {(time.time() - T_LOAD) / 60:.0f} min")
