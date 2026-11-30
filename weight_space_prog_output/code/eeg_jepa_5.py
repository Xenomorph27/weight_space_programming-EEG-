# %% [markdown]
# # EEG v5: Kara One, within-block decoding
#
# **Why v5.** v4 showed that every Kara One session has two blocks: all phoneme trials first (`/diy/ /iy/ /m/ /n/ /piy/ /tiy/ /uw/`), then all word trials (`gnaw knew pat pot`). A model that only tells the two halves of the session apart scores (1 + 1) / 11 = 18.2% on the 11-way task. That is close to the 16.8% the rest window reached in v3, so the 11-way task mostly measures the block split. v5 removes the shortcut: each block is decoded on its own.
#
# **Tasks**
# - `phoneme`: 7-way, phoneme block only (chance 14.3%)
# - `word`: 4-way, word block only (chance 25%)
# - `pooled`: both together, (7 × phoneme + 4 × word) / 11. This is 11-way balanced accuracy when the block is known (chance 18.2%).
#
# **Protocol**
# - Repeated stratified 5-fold cross-validation inside each block (3 repeats). The order inside each block was checked in v4's labels: no repeats, lag-1 or drift-by-thirds structure for any person, so shuffled folds are fair here. Section 1 prints this check again.
# - **Matched null:** every model also runs on the rest window before each trial, with the same folds. Inside a block the null should not be above chance; section 4 warns if it is. With little signal, shuffled-fold scores can sit a few points *below* chance for both windows (a known small-sample effect of cross-validation, seen in the synthetic test), which is why the headline compares imagined with rest, not with chance.
# - **Windows:** imagined seconds 1-5 (4 s; second 0 is skipped because it still holds the response to the heard prompt) and the last 4 s of the 4.5 s rest window.
# - **Sensitivity check:** contiguous (blocked) folds inside each block, with a 2-trial purge gap.
# - **Pre-declared headline:** `ts-lr`, pooled task, imagined minus rest, Wilcoxon over people. `ens` is the pre-declared best-effort model. Other rows are secondary.
#
# **Models** (all chosen without looking at the test folds; anything tuned is tuned by inner cross-validation on the training folds only, and the rest null goes through the same tuning)
#
# | Model | What it is |
# |---|---|
# | `ts-lr` | v4 baseline: tangent space, 4 bands (4-8, 8-13, 13-30, 30-45 Hz), logistic regression C = 0.1 |
# | `ts-fine` | same, 6 finer bands (1-4, 4-8, 8-13, 13-20, 20-30, 30-45 Hz) |
# | `ts-low` | same, bands below 30 Hz only. Muscle check: if accuracy depends on 30-45 Hz, it may be muscle, not brain |
# | `ts-sel` | band set (v4 / fine / low) and C (0.01 / 0.1 / 1) picked by inner 4-fold CV |
# | `ts-lda` | fine bands, tangent space, shrinkage LDA |
# | `bp-lr` | log band power per channel (fine bands), standardized, logistic regression |
# | `ens` | mean probability of ts-lr, ts-fine, ts-sel, ts-lda, bp-lr |
#
# The deep models (EEGNet, JEPA, multi-subject) are dropped: under fair evaluation in v4 they added nothing over `ts-lr`. v5 needs no GPU and runs in under an hour.
#
# Outputs:
# - `results.csv`: every score
# - `order_within_block.csv`: trial-order checks inside each block
# - `table_<task>_<window>.csv`: people × models
# - `headline.csv`: imagined − rest per task and model
# - `paired.csv`: gains over `ts-lr` on the imagined window
# - `selection.csv`: what `ts-sel` picked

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
DEV = "cuda" if torch.cuda.is_available() else "cpu"

CFG = dict(folds=2 if SMOKE else 5, repeats=1 if SMOKE else 3, inner=2 if SMOKE else 4, gap=2,
           Cs=[0.01, 0.1, 1.0])
FINE = [(1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]
V4B = [(4, 8), (8, 13), (13, 30), (30, 45)]
BANDSETS = {"v4": V4B, "fine": FINE, "low": FINE[:5]}
ALL_BANDS = sorted(set(FINE + V4B))
BI = {b: i for i, b in enumerate(ALL_BANDS)}
np.random.seed(0); torch.manual_seed(0)
print(DEV, torch.__version__, "SMOKE" if SMOKE else "", CFG)

# %% [markdown]
# ## 1. Load Kara One
# Same loader and cache as v3/v4 (`cache/karaone3_<id>.npz`). If a v3 or v4 output is attached as an input, its cache is reused and the download is skipped; otherwise Internet must be on (about 45 min).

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

ORDER = pd.DataFrame([r for d in DATA for r in order_within(d)])
ORDER.to_csv(f"{OUT}/order_within_block.csv", index=False)
print("\nOrder inside each block. Random order means: repeat_next close to repeat_if_random, lag1_p > 0.05, chi2 p > 0.05.")
print(ORDER.to_string(index=False))
flag = ORDER[(ORDER.lag1_p < 0.01) | (ORDER.class_x_third_chi2_p < 0.01)]
if len(flag):
    print("NOTE: order structure inside a block for:", flag[["subject", "task"]].values.tolist(),
          "- compare shuffled and blocked folds for these people.")

# %% [markdown]
# ## 2. Features and models
# - **Band covariances** are computed once per trial and window for every band used (FFT band masks, 10% trace shrinkage, as in v4).
# - **Tangent space:** the reference is the mean covariance of the *training* trials of each fold (no labels used).
# - **Fast exact logistic regression:** with far more features than trials, an L2-penalized linear model's weights lie in the span of the training trials, so it is fit on that span (at most n dimensions). Same answer, much faster.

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


def ts_sel(F, y, tr, te, K, seed):
    """Pick band set and C by inner stratified CV on the training trials only."""
    inner = list(StratifiedKFold(CFG["inner"], shuffle=True, random_state=seed).split(tr, y[tr]))
    ytr, best, best_s = y[tr], None, -1.0
    for name in BANDSETS:
        Ftr = F[name][tr]
        for C in CFG["Cs"]:
            pred = np.zeros(len(tr), int)
            for a, b in inner:
                pred[b] = lr(Ftr[a], ytr[a], Ftr[b], C, K).argmax(1)
            s = balanced_accuracy_score(ytr, pred)
            if s > best_s + 1e-9:
                best, best_s = (name, C), s
    return lr(F[best[0]][tr], ytr, F[best[0]][te], best[1], K), best


MODELS = ["ts-lr", "ts-fine", "ts-low", "ts-sel", "ts-lda", "bp-lr", "ens"]
ENS = ["ts-lr", "ts-fine", "ts-sel", "ts-lda", "bp-lr"]


def evaluate(Cv, y, K, splits):
    """splits: list of (repeat, fold, tr, te); every trial is tested once per repeat.
    Returns {model: [bacc per repeat]} and the ts-sel choices."""
    reps = sorted({r for r, *_ in splits})
    P = {m: {r: np.zeros((len(y), K)) for r in reps} for m in MODELS}
    picks = []
    BP = bp_feats(Cv)
    for r, f, tr, te in splits:
        F = {name: ts_feats(Cv, tr, bands) for name, bands in BANDSETS.items()}
        out = {"ts-lr": lr(F["v4"][tr], y[tr], F["v4"][te], 0.1, K),
               "ts-fine": lr(F["fine"][tr], y[tr], F["fine"][te], 0.1, K),
               "ts-low": lr(F["low"][tr], y[tr], F["low"][te], 0.1, K),
               "ts-lda": lda(F["fine"][tr], y[tr], F["fine"][te], K),
               "bp-lr": bp_lr(BP[tr], y[tr], BP[te], K)}
        out["ts-sel"], pick = ts_sel(F, y, tr, te, K, seed=1000 * r + f)
        out["ens"] = np.mean([out[m] for m in ENS], 0)
        picks.append(pick)
        for m in MODELS:
            P[m][r][te] = out[m]
    return {m: [balanced_accuracy_score(y, P[m][r].argmax(1)) for r in reps] for m in MODELS}, picks


def shuffled_splits(y):
    return [(r, f, tr, te) for r in range(CFG["repeats"])
            for f, (tr, te) in enumerate(StratifiedKFold(CFG["folds"], shuffle=True, random_state=r).split(y, y))]


def blocked_splits(n):
    out = []
    for f, (a, b) in enumerate(KFold(CFG["folds"], shuffle=False).split(np.arange(n))):
        out.append((0, f, a[(a < b.min() - CFG["gap"]) | (a > b.max() + CFG["gap"])], b))
    return out


RESULTS, SELECT = [], []


def record(**r):
    RESULTS.append(r)
    pd.DataFrame(RESULTS).to_csv(f"{OUT}/results.csv", index=False)


@contextlib.contextmanager
def guard(name):
    try:
        yield
    except Exception:
        print(f"FAILED: {name}\n{traceback.format_exc()}", flush=True)


def run_person(d):
    t0 = time.time()
    keep = d["rest_ok"].astype(bool)
    for task, (lo, hi) in TASKS.items():
        idx = np.flatnonzero(keep & (d["y"] >= lo) & (d["y"] < hi))
        y, K = d["y"][idx] - lo, hi - lo
        for window, arr, (a, b) in (("imagined", d["X"], IMAG), ("rest", d["rest"], RESTW)):
            Cv = band_covs(arr[idx][:, :, a:b])
            for proto, splits in (("shuffled", shuffled_splits(y)), ("blocked", blocked_splits(len(y)))):
                with guard(f"{d['subj']} {task} {window} {proto}"):
                    scores, picks = evaluate(Cv, y, K, splits)
                    for m, s in scores.items():
                        record(subject=d["subj"], task=task, window=window, protocol=proto, model=m,
                               bacc=float(np.mean(s)), bacc_sd=float(np.std(s)), chance=1 / K)
                    if proto == "shuffled":
                        SELECT.extend(dict(subject=d["subj"], task=task, window=window, bands=p[0], C=p[1]) for p in picks)
            del Cv
    r = pd.DataFrame([x for x in RESULTS if x["subject"] == d["subj"] and x["protocol"] == "shuffled"])
    if len(r):
        t = r.pivot_table(index=["task", "window"], columns="model", values="bacc")
        print(f"\n{d['subj']} (shuffled, %, {time.time() - t0:.0f}s):")
        print((100 * t[MODELS]).round(1).to_string(), flush=True)


# %% [markdown]
# ## 3. Run every person

# %%
T_START = time.time()
for d in DATA:
    with guard(d["subj"]):
        run_person(d)
print(f"\nAll people done in {(time.time() - T_START) / 60:.1f} min")

# %% [markdown]
# ## 4. Results
# - **Tables:** people × models for each task and window (shuffled folds).
# - **Headline:** imagined minus rest per task and model, Wilcoxon over people. The pre-declared headline is `ts-lr`, pooled; `ens` is the pre-declared best-effort model.
# - **Null check:** inside a block the rest window should be at chance.
# - **Gains over `ts-lr`**, the muscle check (`ts-fine` vs `ts-low`), what `ts-sel` picked, and the blocked-fold sensitivity check.

# %%
res = pd.DataFrame(RESULTS)
SEL = pd.DataFrame(SELECT)
SEL.to_csv(f"{OUT}/selection.csv", index=False)
W = {"phoneme": 7 / 11, "word": 4 / 11}
pool = (res[res.task.isin(W)].assign(w=lambda t: t.task.map(W))
        .assign(bacc=lambda t: t.bacc * t.w)
        .groupby(["subject", "window", "protocol", "model"], as_index=False).bacc.sum()
        .assign(task="pooled", chance=2 / 11))
res = pd.concat([res, pool], ignore_index=True)
res.to_csv(f"{OUT}/results.csv", index=False)
CH = {"phoneme": 1 / 7, "word": 1 / 4, "pooled": 2 / 11}


def table(task, window, proto="shuffled"):
    t = res[(res.task == task) & (res.window == window) & (res.protocol == proto)]
    t = t.pivot_table(index="subject", columns="model", values="bacc")
    t = t[[m for m in MODELS if m in t]]
    t.loc["MEAN"] = t.mean()
    return t


def wil(diff):
    diff = diff.dropna()
    try:
        return float(wilcoxon(diff).pvalue) if (diff != 0).sum() >= 5 else float("nan")
    except ValueError:
        return float("nan")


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
    for m in MODELS:
        if m in im and m in re_:
            diff = im[m] - re_[m]
            rows.append(dict(task=task, model=m, chance=round(100 * CH[task], 1),
                             imagined=round(100 * im[m].mean(), 1), rest=round(100 * re_[m].mean(), 1),
                             imagined_minus_rest=round(100 * diff.mean(), 1), people_above=int((diff > 0).sum()),
                             people=len(diff), p_vs_rest=round(wil(diff), 4),
                             imagined_minus_chance=round(100 * (im[m].mean() - CH[task]), 1),
                             p_vs_chance=round(wil(im[m] - CH[task]), 4),
                             rest_p_vs_chance=round(wil(re_[m] - CH[task]), 4)))
HEAD = pd.DataFrame(rows)
HEAD.to_csv(f"{OUT}/headline.csv", index=False)
print("\nHEADLINE (shuffled folds inside each block; percentage points, Wilcoxon over people):")
print(HEAD.to_string(index=False))
pre = HEAD[(HEAD.task == "pooled") & HEAD.model.isin(["ts-lr", "ens"])]
print("\nPre-declared rows (pooled task):")
print(pre[["model", "imagined", "rest", "imagined_minus_rest", "people_above", "p_vs_rest"]].to_string(index=False))

bad = HEAD[(HEAD.rest_p_vs_chance < 0.05) & (HEAD.rest > HEAD.chance)]
if len(bad):
    print("\nWARNING: the rest null is above chance for:", bad[["task", "model"]].values.tolist(),
          "- something other than the imagined word still predicts the label inside a block.")
else:
    print("\nNull check passed: inside each block, no model's rest-window score is significantly above chance.")

rows = []
for task in CH:
    im = TAB[task, "imagined"].drop("MEAN")
    for a, b in [("ts-lr", m) for m in MODELS[1:]] + [("ts-low", "ts-fine")]:
        diff = im[b] - im[a]
        rows.append(dict(task=task, base=a, new=b, gain_points=round(100 * diff.mean(), 2), wins=int((diff > 0).sum()),
                         losses=int((diff < 0).sum()), wilcoxon_p=round(wil(diff), 4)))
PAIR = pd.DataFrame(rows)
PAIR.to_csv(f"{OUT}/paired.csv", index=False)
print("\nGains on the imagined window (shuffled folds). ts-low -> ts-fine adds only 30-45 Hz: a large gain there may be muscle:")
print(PAIR.to_string(index=False))

if len(SEL):
    print("\nWhat ts-sel picked (share of folds):")
    print((SEL.groupby(["task", "window"]).bands.value_counts(normalize=True).unstack().round(2)).to_string())
    print((SEL.groupby(["task", "window"]).C.value_counts(normalize=True).unstack().round(2)).to_string())

bl = res[res.protocol == "blocked"]
if len(bl):
    print("\nSensitivity: blocked folds inside each block, mean % over people (imagined / rest):")
    t = bl[bl.model.isin(["ts-lr", "ens"])].pivot_table(index=["task", "model"], columns="window", values="bacc")
    t["imagined_minus_rest"] = t.imagined - t.rest
    print((100 * t).round(1).to_string())
print(f"\nTotal time {(time.time() - T_LOAD) / 60:.0f} min")
