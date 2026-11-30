# %% [markdown]
# # EEG-JEPA v5 large: within-block decoding with the large JEPA transformer (GPU-server edition, full protocol)
#
# **What this is.** v5's fair evaluation, run in full, with the large JEPA transformer (dim 256, depth 8, 8 heads, about 6.9M parameters) and the controls needed to interpret it. Every trained network is saved for weight-space experiments.
#
# **Protocol (as v5, in full)**
# - **Tasks inside each block:**
#   - `phoneme`: 7-way, chance 14.3%
#   - `word`: 4-way, chance 25%
#   - `pooled` = (7 × phoneme + 4 × word) / 11, chance 18.2%
# - **Windows:**
#   - imagined seconds 1-5
#   - the last 4 s of the rest window before the prompt (the matched null)
#
#   The network sees 3 s crops: random crops in training, the mean of 3 crops at test time.
# - **Folds:**
#   - **all 3 repeats × 5 stratified shuffled folds of v5**, so `ts-lr` reproduces v5's table exactly (regression check)
#   - contiguous blocked folds with a 2-trial gap as a sensitivity check
#
#   15% of each training fold, stratified, is held out for early stopping.
# - **JEPA pretraining:** v4's person-held-out scheme. The 14 people are in 3 fixed groups, and each group is tested with a JEPA pretrained only on the other groups' unlabelled recordings.
#
# **Models:**
#
# | Model | What it is | Why |
# |---|---|---|
# | `ts-lr` | v5's baseline, same code | regression check against v5; comparator |
# | `scratch` | the large transformer, no pretraining | what pretraining adds (`scratch` → `jepa`) |
# | `jepa` | pretrained large transformer + attentive-pooling head | |
# | `jepa-cov` | `jepa` + v4's covariance stream | **pre-declared primary** |
# | `jepa-cov-low` | `jepa-cov` on input low-passed below 30 Hz, with covariance bands below 30 Hz | muscle check |
# | `ens-l` | mean probability of ts-lr, jepa, jepa-cov | best-effort |
#
# **Pre-declared:**
# 1. Primary: `jepa-cov` against `ts-lr`, pooled task, net gain = (imagined gain) − (rest gain), Wilcoxon over people.
# 2. Best-effort: `ens-l` against v5's `ens` (22.5%), per person.
#
# **Built for a big GPU** (A100, H100, L40S; it also runs on smaller ones): bf16 and TF32, data kept on the GPU, parallel download and preprocessing. It runs on Kaggle, Colab or any Linux GPU server.
#
# **Settings:**
#
# | Variable | Default | Meaning |
# |---|---|---|
# | `EEG_DATA` | `raw` | `raw` downloads from the University of Toronto and preprocesses; `release` uses the checksum-verified GitHub cache |
# | `EEG_GROUPS` | `all` | groups to run (`0`, `1,2`, …), to spread work over several GPUs |
# | `EEG_BUDGET_H` | `inf` | stop starting new people after this many hours |
# | `EEG_SAVE_REPEATS` | `0` | which repeats' networks to save (`0,1,2` for all) |
# | `EEG_SAVE_FP32` | off | `1`: save networks in float32 |
#
# **Resumable**, as v4 large. Attaching v4 large outputs (under `INPUT`) reuses their pretrained JEPAs, which have the same settings, groups and seeds.
#
# **Saved:**
# - `weights/<person>/<task>_<window>_<protocol>_<model>_r<repeat>f<fold>.pt`
# - `probs_<person>.npz`
# - `jepa_full_g<g>.pt`
# - `results.csv` and the tables

# %% [markdown]
# ## 0. Settings
# Edit the values below, or set the same environment variables before starting. Everything else is automatic.

# %%
import os
os.environ.setdefault("EEG_DATA", "raw")         # "raw": download from U Toronto and preprocess; "release": GitHub cache
os.environ.setdefault("EEG_GROUPS", "all")       # "all", or "0" / "1" / "2" / "0,2" to split groups across GPUs
os.environ.setdefault("EEG_BUDGET_H", "inf")     # stop starting new people after this many hours (11 on Kaggle)
os.environ.setdefault("EEG_DL_WORKERS", "4")     # people downloaded and preprocessed at the same time
os.environ.setdefault("EEG_SAVE_FP32", "0")      # "1": save networks in float32 instead of float16
os.environ.setdefault("EEG_SAVE_REPEATS", "0")   # v5 large: repeats whose networks are saved, e.g. "0,1,2"
# os.environ["EEG_OUT"] = "/data/eeg_out"       # output folder (default: detected per platform)
# os.environ["EEG_INPUT"] = "/data/eeg_inputs"  # where earlier outputs or a cache may be found

# %%
import contextlib, copy, glob, hashlib, math, os, random, shutil, subprocess, tarfile, time, traceback, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd, scipy.io as sio
from scipy.signal import butter, sosfiltfilt, resample_poly
from scipy.stats import wilcoxon, chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
import torch, torch.nn as nn, torch.nn.functional as F

warnings.filterwarnings("ignore")
SMOKE = os.environ.get("EEG_SMOKE") == "1"   # tiny synthetic run to test the code paths on CPU
FS = 128
WIN = 3 * FS             # network input: 3 s crops
PATCH = 32               # 0.25 s per token
BAND = (0.5, 45.0)
TRIAL = 5 * FS           # imagined-speech window, as cached
REST = int(4.5 * FS)     # rest window before each trial, as cached
EVAL = 4 * FS
IMAG = (FS, FS + EVAL)          # imagined seconds 1-5 (v5)
RESTW = (REST - EVAL, REST)     # last 4 s of rest (v5)
COV_BANDS = [(4, 8), (8, 13), (13, 30), (30, 45)]
LOW_BANDS = COV_BANDS[:3]       # muscle check: below 30 Hz
PLATFORM = "kaggle" if os.path.isdir("/kaggle/working") else "colab" if os.path.isdir("/content") else "local"
OUT = os.environ.get("EEG_OUT") or {"kaggle": "/kaggle/working", "colab": "/content/eeg_out"}.get(PLATFORM, "./work")
INPUT = os.environ.get("EEG_INPUT") or {"kaggle": "/kaggle/input",
                                        "colab": "/content/drive/MyDrive/eeg_inputs"}.get(PLATFORM, "./inputs")
CACHE = f"{OUT}/cache"
TMP = os.environ.get("EEG_TMP", "/tmp/ko")
os.makedirs(CACHE, exist_ok=True)
# Where Kara One comes from (a cache found under INPUT is always used first):
#   "raw"     - download the original recordings from the University of Toronto (about 24 GB) and preprocess here
#   "release" - download this project's preprocessed cache from GitHub (about 750 MB, SHA256-checked).
#               Same loader, same files; much faster.
DATA_SOURCE = os.environ.get("EEG_DATA", "raw")
DL_WORKERS = int(os.environ.get("EEG_DL_WORKERS", 4))     # people downloaded and preprocessed at the same time
RUN_GROUPS = os.environ.get("EEG_GROUPS", "all")          # "all", or e.g. "0" / "1,2" to split groups across GPUs
DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEV == "cuda"
AMP_DTYPE = torch.bfloat16 if AMP and torch.cuda.is_bf16_supported() else torch.float16   # bf16 on A100 / H100
if AMP:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    _gpu = torch.cuda.get_device_properties(0)
    print(f"GPU: {_gpu.name}, {_gpu.total_memory / 2**30:.0f} GB; mixed precision {AMP_DTYPE}; "
          f"platform {PLATFORM}; output {OUT}", flush=True)
else:
    print(f"No GPU: CPU only (use EEG_SMOKE=1 for a quick test); platform {PLATFORM}; output {OUT}", flush=True)

CFG = dict(   # the JEPA settings equal v4 large's, so its pretrained models can be reused
    dim=256, depth=8, heads=8, pred_dim=128, pred_depth=3, pretrain_lr=2e-4, ema=0.998,
    pretrain_steps=20 if SMOKE else 4000, pretrain_bs=8 if SMOKE else 64,
    ft_epochs=2 if SMOKE else 40, lp_epochs=1 if SMOKE else 5, ft_bs=8 if SMOKE else 32,
    ft_lr_scratch=5e-4, ft_lr_pre=2e-4,
    folds=2 if SMOKE else 5, repeats=1 if SMOKE else 3, gap=2, groups=2 if SMOKE else 3,
)
MODELS = ["ts-lr", "scratch", "jepa", "jepa-cov", "jepa-cov-low"]
BLOCKED_MODELS = ["ts-lr", "jepa-cov"]
ENS_L = ["ts-lr", "jepa", "jepa-cov"]
TASKS = {"phoneme": (0, 7), "word": (7, 11)}
FINE = [(1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]
V4B = [(4, 8), (8, 13), (13, 30), (30, 45)]
ALL_BANDS = sorted(set(FINE + V4B))
BI = {b: i for i, b in enumerate(ALL_BANDS)}
SAVE_REPEATS = {int(r) for r in os.environ.get("EEG_SAVE_REPEATS", "0").split(",") if r != ""}


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


seed_all(0)
BUDGET_H = float(os.environ.get("EEG_BUDGET_H", "inf"))   # stop starting new people after this many hours (inf: never)
FIRST_PERSON_H = float(os.environ.get("EEG_FIRST_PERSON_H", 1.0))   # time guess before any person has been timed
SAVE_FP32 = os.environ.get("EEG_SAVE_FP32") == "1"   # save networks in float32 (default float16: half the size)
T_SESSION = time.time()
WDIR = f"{OUT}/weights"
os.makedirs(WDIR, exist_ok=True)
CFG_KEY = {k: CFG[k] for k in ("dim", "depth", "heads", "pred_dim", "pred_depth", "pretrain_lr", "ema",
                                "pretrain_steps", "pretrain_bs")}
CUR = {}   # the person and window being run, for naming saved weights


def find_input(name):
    """A file saved by an earlier run: in this run's output folder first, then anywhere under INPUT."""
    if os.path.exists(f"{OUT}/{name}"):
        return f"{OUT}/{name}"
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    return hits[0] if hits else None


def save_net(net, path, **meta):
    """Save a trained network with its settings and trial indices (float16 unless EEG_SAVE_FP32=1)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cast = (lambda v: v.float()) if SAVE_FP32 else (lambda v: v.half())
    state = {k: (cast(v.detach()) if v.is_floating_point() else v.detach()).cpu() for k, v in net.state_dict().items()}
    meta = {k: torch.as_tensor(v) if isinstance(v, np.ndarray) else v for k, v in meta.items()}
    torch.save(dict(cfg=CFG_KEY, state=state, **meta), path)


print(DEV, torch.__version__, "SMOKE" if SMOKE else "", CFG,
      f"| run {'v5-large'}: groups {RUN_GROUPS}, data {DATA_SOURCE}, budget {BUDGET_H} h", flush=True)

# %% [markdown]
# ## 1. Load Kara One
# The cache (`cache/karaone3_<id>.npz`) holds the continuous recording too, which JEPA pretraining needs. It is found under `INPUT`, downloaded from the GitHub release, or built from the raw recordings (see `EEG_DATA`).

# %%
def bandpass_resample(x, fs_in):
    """x: (C, N) at fs_in -> band-passed, resampled to FS, float32."""
    sos = butter(4, BAND, btype="band", fs=fs_in, output="sos")
    g = math.gcd(int(fs_in), FS)
    out = []
    for i in range(0, x.shape[0], 8):  # 8 channels at a time keeps float64 memory small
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


RELEASE_URL = "https://github.com/Xenomorph27/weight_space_programming-EEG-/releases/download/karaone-cache"
RELEASE_SHA256 = {
    "MM05": "b6f107a6a5d607f896cbc5e294bb1a6ae37249a87ce05d0e8ac2a738493a6d62", "MM08": "33c5474805e23aa0a8b5e685b3a59e2e54ed22a628dbdb4f57e0a67835d03012", "MM09": "1ab741a5137396da0ce528158dd5b981477903ec929005d3e9b82b930bdf3db5", "MM10": "47d3cb8b5ddee54c2d97e851b159968b29cb1f77b055f3eeaf3db7126d39e715", "MM11": "cf51df9184cf9611155c02e0e8dc5eecd64b66afe2353aaceb3b186a63b82c8b",
    "MM12": "714f74f62fff29c96f3e25e10544f0407635bca551b0611578bd74c0b77100ed", "MM14": "96a9697e9bd8436564b64f46f44b6fc8f0e9ac129a148f6d9cda3e5ee9a52082", "MM15": "797e918f72ced160e832eedc657b54bffacea7ed75c6020526e69d6cae01257c", "MM16": "27321296608ca054082c2936b6c18c646c4a6755649ba092cbbf164a4801dafa", "MM18": "3cf2c7478b10679715ac4d330541cbe7e29e4b19c40cfcd02dc68892b6a39064",
    "MM19": "b75df19e706dbd9fa5cb578aebf0f5257ffcf2b77a898a87a7e4640f21bca948", "MM20": "efe9ef30418bb0f7af546915e5873751c03e8956ea338e2ffbbe761bfb525eda", "MM21": "e96b7e54739a082d40ec4a23efc499df6f0054f5190b211d918b61cde200e4b8", "P02": "c83df59e7c80cee7d5b4c2506536f92712519c9603eec3d399e869e93ab7b432"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def cache_path(s):
    name = f"karaone3_{s}.npz"
    attached = glob.glob(f"{INPUT}/**/cache/{name}", recursive=True)
    return attached[0] if attached else f"{CACHE}/{name}"


def ensure_cache(s):
    """Make sure person s is in the cache (download and preprocess if needed). Returns the cache path."""
    cache = cache_path(s)
    if os.path.exists(cache):
        return cache
    if DATA_SOURCE == "release":
        part = f"{CACHE}/karaone3_{s}.download"
        fetch(f"{RELEASE_URL}/karaone3_{s}.npz", part)
        if sha256(part) != RELEASE_SHA256[s]:
            os.remove(part)
            raise RuntimeError(f"{s}: checksum mismatch in the downloaded cache")
        os.replace(part, cache)
        return cache
    tmp, arc = f"{TMP}/{s}", f"{TMP}/{s}.tar.bz2"
    os.makedirs(tmp, exist_ok=True)
    fetch(f"{KO_URL}/{s}.tar.bz2", arc)
    with tarfile.open(arc, "r|bz2") as tf:   # streamed; keep only what the loader needs (no external tar)
        for m in tf:
            if m.isfile() and m.name.endswith((".set", ".fdt", "epoch_inds.mat", "labels.txt")):
                try:
                    tf.extract(m, tmp, filter="data")   # refuses unsafe paths
                except TypeError:                       # Python < 3.12
                    tf.extract(m, tmp)
    os.remove(arc)
    setf = glob.glob(f"{tmp}/**/*.set", recursive=True)[0]
    d = os.path.dirname(setf)
    E = sio.loadmat(setf, squeeze_me=True, struct_as_record=False)["EEG"]
    ch = [c.labels.upper() for c in np.atleast_1d(E.chanlocs)]
    if isinstance(E.data, str):  # samples stored in the .fdt, channel-interleaved float32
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
    to128 = lambda a: int(round((a - 1) * FS / float(E.srate)))   # 1-based MATLAB index -> 128 Hz sample
    X, y, R, ok, T = [], [], [], [], []
    for i, (a, lab) in enumerate(zip(think, labels)):
        i0 = to128(a)
        seg = x[:, i0:i0 + TRIAL]
        if seg.shape[1] != TRIAL:
            continue
        r0 = to128(clear[i]) if len(clear) == len(think) else -1   # rest window i precedes trial i
        rest = x[:, r0:r0 + REST] if r0 >= 0 else np.zeros((0, 0))
        good = rest.shape == (x.shape[0], REST)
        X.append(seg); y.append(KO_CLASSES.index(lab)); T.append(i0)
        R.append(rest if good else np.zeros((x.shape[0], REST), np.float32)); ok.append(good)
    part = f"{CACHE}/karaone3_{s}.partial.npz"
    np.savez(part, ch=np.array(ch), cont=normalize(x, med, sc), X=normalize(np.stack(X), med, sc),
             y=np.array(y), rest=normalize(np.stack(R), med, sc), rest_ok=np.array(ok), think=np.array(T))
    os.replace(part, cache)   # atomic: a crash never leaves a half-written cache
    shutil.rmtree(tmp, ignore_errors=True)
    return cache


def load_karaone_subject(s):
    z = np.load(ensure_cache(s))
    return dict(subj=s, ch=list(z["ch"]), cont=z["cont"], X=z["X"], y=z["y"],
                rest=z["rest"], rest_ok=z["rest_ok"], think=z["think"])


def load_all(subjects, t0):
    """Download and preprocess people in parallel (network- and CPU-bound), then load them in a fixed order."""
    failed = set()

    def prep(s):
        t = time.time()
        ensure_cache(s)
        return time.time() - t

    with ThreadPoolExecutor(max(1, DL_WORKERS)) as ex:
        futs = {ex.submit(prep, s): s for s in subjects}
        for f in as_completed(futs):
            s = futs[f]
            try:
                print(f"Kara One {s}: cache ready ({f.result():.0f}s) [{time.time() - t0:.0f}s]", flush=True)
            except Exception as e:   # no Internet, or a bad archive
                failed.add(s)
                print(f"Kara One {s} skipped: {e!r}", flush=True)
    data = []
    for s in subjects:            # fixed order: the person groups depend on it
        if s not in failed:
            data.append(load_karaone_subject(s))
            print(f"Kara One {s}: {data[-1]['X'].shape}, rest windows ok {data[-1]['rest_ok'].sum()}", flush=True)
    return data

def fake_subject(s, C, per_class, rng):
    """Synthetic stand-in for SMOKE runs: two blocks (phonemes, then words), a class rhythm on one channel."""
    ph = rng.permutation(np.repeat(np.arange(7), per_class)); wd = rng.permutation(np.repeat(np.arange(7, 11), per_class))
    y = np.r_[ph, wd]
    t = np.arange(TRIAL) / FS
    X = rng.standard_normal((len(y), C, TRIAL)).astype(np.float32)
    X[np.arange(len(y)), y % C] += np.sin(2 * np.pi * (5 + 2 * (y[:, None] % 7)) * t + rng.uniform(0, 6.3, (len(y), 1)))
    return dict(subj=s, ch=[f"E{k}" for k in range(C - 3)] + ["FZ", "CZ", "PZ"],
                cont=rng.standard_normal((C, 60 * FS)).astype(np.float16), X=X.astype(np.float16), y=y,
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
    DATA = [fake_subject(f"K{i}", 12, 6, rng) for i in range(4)]
else:
    DATA = load_all(KO_SUBJ, T_LOAD)
for d in DATA:
    o = np.argsort(d["think"], kind="stable")
    for k in ("X", "y", "rest", "rest_ok", "think"):
        d[k] = d[k][o]
    check_blocks(d)
assert len(DATA) >= 2 * CFG["groups"], "too few people loaded"

ORDER = pd.DataFrame([r for d in DATA for r in order_within(d)])
ORDER.to_csv(f"{OUT}/order_within_block.csv", index=False)
print("\nOrder inside each block. Random order means: lag1_p > 0.05, chi2 p > 0.05.")
print(ORDER.to_string(index=False))

CH_VOCAB = sorted({c for d in DATA for c in d["ch"]})
CH_ID = {c: i for i, c in enumerate(CH_VOCAB)}


def ch_index(d):
    return torch.tensor([CH_ID[c] for c in d["ch"]], device=DEV)


# the same fixed groups as v4 (same people, same seed): JEPA is pretrained once per group, without that group
perm = np.random.default_rng(0).permutation(len(DATA))
GROUPS = [[DATA[i] for i in idx] for idx in np.array_split(perm, CFG["groups"])]
for g, grp in enumerate(GROUPS):
    print(f"group {g}: test people {[d['subj'] for d in grp]}")

# %% [markdown]
# ## 2. Models
# The large transformer, JEPA and covariance stream are v4's code; the covariance helpers take an optional band list for the < 30 Hz control. `ts-lr` and the folds are v5's code, unchanged (functions prefixed `v5_`).

# %%
_IU = {}


def tri_index(C):
    if C not in _IU:
        iu = torch.triu_indices(C, C, device=DEV)
        w = torch.where(iu[0] == iu[1], 1.0, math.sqrt(2.0)).to(DEV)
        _IU[C] = (iu, w)
    return _IU[C]


def band_masks(L, bands=None):
    f = torch.fft.rfftfreq(L, 1 / FS).to(DEV)
    return torch.stack([((f >= lo) & (f < hi)).float() for lo, hi in (bands or COV_BANDS)])   # (K, L//2+1)


def covs_of(x, bands=None):
    """x (B, C, L) float32 tensor -> shrunk band covariances (B, K, C, C)."""
    L = x.shape[-1]
    xb = torch.fft.irfft(torch.fft.rfft(x, dim=-1)[:, None] * band_masks(L, bands)[None, :, None], n=L, dim=-1)
    c = xb @ xb.transpose(-1, -2) / L
    tr = c.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None]
    return 0.9 * c + 0.1 * tr * torch.eye(c.shape[-1], device=x.device)


def isqrtm(c):
    e, V = torch.linalg.eigh(c)
    return V @ torch.diag_embed(e.clamp_min(1e-10) ** -0.5) @ V.transpose(-1, -2)


def tangent(c, ref_isqrt):
    """Log map at the reference: c (..., C, C), ref_isqrt broadcastable -> (..., C(C+1)/2)."""
    e, V = torch.linalg.eigh(ref_isqrt @ c @ ref_isqrt)
    Lg = V @ torch.diag_embed(torch.log(e.clamp_min(1e-10))) @ V.transpose(-1, -2)
    iu, w = tri_index(c.shape[-1])
    return Lg[..., iu[0], iu[1]] * w


@torch.no_grad()
def band_covs(X, bs=256, bands=None):
    """X (n, C, L) numpy -> (n, K, C, C) tensor on DEV."""
    out = []
    for i in range(0, len(X), bs):
        out.append(covs_of(torch.tensor(X[i:i + bs], dtype=torch.float32, device=DEV), bands))
    return torch.cat(out)


def person_ref(X, bands=None):
    """Reference for re-centring, from one person's trials (middle 3 s crop, no labels used): (K, C, C)."""
    m = (X.shape[-1] - WIN) // 2
    return isqrtm(band_covs(X[:, :, m:m + WIN], bands=bands).mean(0))


def local_refs(d):
    """Per-trial reference (n, K, C, C): mean band covariance of the first 1.5 s of the rest windows of the
    last `rc_prev` trials up to trial i (time order). These 1.5 s pieces are never evaluated: the imagined
    window and the null (last 3 s of the rest window) never enter any reference, so both are treated alike.
    Every piece is recorded before trial i's prompt; rest i-1 follows the speech of trial i-2, not trial i."""
    R = band_covs(d["rest"][:, :, :REF_LEN])                   # (n, K, C, C)
    k, own, out = CFG["rc_prev"], int(CFG["rc_own"]), []
    for i in range(len(R)):
        lo, hi = max(0, i + own - k), i + own
        out.append(R[lo:hi].mean(0) if hi > lo else R.mean(0))
    w = CFG["rc_blend"]
    return isqrtm((1 - w) * torch.stack(out) + w * R.mean(0))


class Tokenizer(nn.Module):
    def __init__(self, dim, n_vocab, max_patches=64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, 15, padding=7), nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv1d(32, dim, PATCH, stride=PATCH))
        self.ch_emb = nn.Embedding(n_vocab, dim)
        nn.init.normal_(self.ch_emb.weight, std=0.02)
        self.t_emb = nn.Parameter(torch.randn(1, 1, max_patches, dim) * 0.02)
        # GroupNorm in the stem rescales every channel's crop to unit size, which erases how strong each
        # channel is. The log-amplitude of each patch is added back as a token feature.
        self.amp = nn.Linear(1, dim)
        nn.init.normal_(self.amp.weight, std=0.02); nn.init.zeros_(self.amp.bias)

    def forward(self, x, ch):                       # x (B, C, L)
        B, C, L = x.shape
        z = self.stem(x.reshape(B * C, 1, L))       # (B*C, D, P)
        P = z.shape[-1]
        z = z.transpose(1, 2).reshape(B, C, P, -1)
        amp = x[..., :P * PATCH].reshape(B, C, P, PATCH).float().pow(2).mean(-1, keepdim=True).add(1e-4).log()
        z = z + self.amp(amp.to(z.dtype)) + self.ch_emb(ch)[None, :, None] + self.t_emb[:, :, :P]
        return z.reshape(B, C * P, -1), (C, P)


def transformer(dim, depth, heads, drop=0.1):
    layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, drop, activation="gelu",
                                       batch_first=True, norm_first=True)
    return nn.Sequential(nn.TransformerEncoder(layer, depth, enable_nested_tensor=False), nn.LayerNorm(dim))


class Backbone(nn.Module):
    def __init__(self, dim, depth, heads, n_vocab):
        super().__init__()
        self.tok = Tokenizer(dim, n_vocab)
        self.enc = transformer(dim, depth, heads)

    def forward(self, x, ch, keep=None, extra=None):   # extra: (B, k, D) tokens appended before encoding
        z, cp = self.tok(x, ch)
        if keep is not None:
            z = z[:, keep]
        if extra is not None:
            z = torch.cat([z, extra.to(z.dtype)], 1)
        return self.enc(z), cp


class JEPA(nn.Module):
    def __init__(self, n_vocab, dim, depth, heads, pred_dim, pred_depth, **_):
        super().__init__()
        self.ctx = Backbone(dim, depth, heads, n_vocab)
        self.tgt = copy.deepcopy(self.ctx)
        for p in self.tgt.parameters():
            p.requires_grad = False
        self.p_in = nn.Linear(dim, pred_dim)
        self.p_ch = nn.Embedding(n_vocab, pred_dim)
        nn.init.normal_(self.p_ch.weight, std=0.02)
        self.p_t = nn.Parameter(torch.randn(1, 64, pred_dim) * 0.02)
        self.mask_tok = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.pred = transformer(pred_dim, pred_depth, 4)
        self.p_out = nn.Linear(pred_dim, dim)

    def forward(self, x, ch, mask):                 # mask (C, P) bool, True = masked
        m = mask.flatten()
        ctx, (C, P) = self.ctx(x, ch, keep=~m)
        with torch.no_grad():
            self.tgt.eval()
            tgt, _ = self.tgt(x, ch)
            tgt = F.layer_norm(tgt[:, m].float(), (tgt.shape[-1],))
        pos = (self.p_ch(ch)[:, None] + self.p_t[0, None, :P]).reshape(C * P, -1)
        B = x.shape[0]
        h_ctx = self.p_in(ctx) + pos[~m]
        h_m = self.mask_tok.expand(B, int(m.sum()), -1) + pos[m]
        h = self.pred(torch.cat([h_ctx, h_m], 1))[:, h_ctx.shape[1]:]
        return F.smooth_l1_loss(self.p_out(h).float(), tgt), tgt.std(0).mean()

    @torch.no_grad()
    def ema(self, mom):
        for pc, pt in zip(self.ctx.parameters(), self.tgt.parameters()):
            pt.mul_(mom).add_(pc.detach(), alpha=1 - mom)


def sample_mask(C, P, rng):
    while True:
        m = np.zeros((C, P), bool)
        for _ in range(2):                                    # time blocks across all channels
            w = max(1, int(round(P * rng.uniform(0.15, 0.25))))
            t0 = rng.integers(0, P - w + 1)
            m[:, t0:t0 + w] = True
        k = max(1, int(round(C * rng.uniform(0.2, 0.35))))    # whole channels
        m[rng.choice(C, k, replace=False)] = True
        if 0.4 <= m.mean() <= 0.8:
            return torch.tensor(m, device=DEV)


class CovHead(nn.Module):
    """Tangent-space logistic regression inside the network: band covariances, re-centred per person,
    log-mapped (fixed features, no gradient), then one linear layer to class logits."""
    def __init__(self, C, n_cls, bands=None):
        super().__init__()
        self.bands = bands or COV_BANDS
        n = len(self.bands) * C * (C + 1) // 2
        self.norm, self.drop = nn.LayerNorm(n), nn.Dropout(0.3)
        self.fc = nn.Linear(n, n_cls)
        nn.init.zeros_(self.fc.weight); nn.init.zeros_(self.fc.bias)   # starts silent

    def forward(self, x, ref_isqrt):                # x (B, C, L); ref_isqrt (B, K, C, C)
        with torch.no_grad(), torch.autocast(DEV, enabled=False):
            t = tangent(covs_of(x.float(), self.bands), ref_isqrt).flatten(1)   # (B, K * n)
        return self.fc(self.drop(self.norm(t)))


class Classifier(nn.Module):
    """Backbone + attentive-pooling head, with optional covariance tokens and per-person subject layers."""
    def __init__(self, backbone, n_cls, dim, C, cov=False, n_subj=0, cov_bands=None):
        super().__init__()
        self.bb = backbone
        self.cov = CovHead(C, n_cls, cov_bands) if cov else None
        self.subj = nn.Parameter(torch.eye(C).repeat(n_subj, 1, 1)) if n_subj else None
        self.s_emb = nn.Embedding(n_subj, dim) if n_subj else None
        if n_subj:
            nn.init.normal_(self.s_emb.weight, std=0.02)
        self.q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.norm, self.drop, self.fc = nn.LayerNorm(dim), nn.Dropout(0.3), nn.Linear(dim, n_cls)
        self.refs = None          # (n_subj or 1, K, C, C) re-centring matrices, set before training

    def forward(self, x, ch, sid):
        cov = self.cov(x, self.refs[sid]) if self.cov is not None else None
        extra = None
        if self.subj is not None:
            x = torch.einsum("bij,bjl->bil", self.subj[sid].to(x.dtype), x)
            extra = self.s_emb(sid)[:, None]
        z, _ = self.bb(x, ch, extra=extra)
        h = self.attn(self.q.expand(z.shape[0], -1, -1), z, z, need_weights=False)[0][:, 0]
        logits = self.fc(self.drop(self.norm(h)))
        return logits if cov is None else logits + cov.to(logits.dtype)   # two streams, summed logits


class EEGNet(nn.Module):
    """EEGNet-8,2 (Lawhern et al. 2018), at 128 Hz."""
    def __init__(self, C, n_cls, F1=8, D=2, F2=16, p=0.5):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False), nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (C, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(p),
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(p), nn.Flatten())
        with torch.no_grad():
            n = self.f(torch.zeros(1, 1, C, WIN)).shape[1]
        self.fc = nn.Linear(n, n_cls)

    def forward(self, x, ch=None, sid=None):
        return self.fc(self.f(x[:, None]))


def v5_band_masks(L):
    f = torch.fft.rfftfreq(L, 1 / FS).to(DEV)
    return torch.stack([((f >= lo) & (f < hi)).float() for lo, hi in ALL_BANDS])


@torch.no_grad()
def v5_band_covs(X, bs=64):
    """X (n, C, L) numpy -> shrunk band covariances (n, B, C, C), float64 on DEV."""
    out, L = [], X.shape[-1]
    m = v5_band_masks(L)
    for i in range(0, len(X), bs):
        x = torch.tensor(np.asarray(X[i:i + bs], np.float32), device=DEV)
        xb = torch.fft.irfft(torch.fft.rfft(x, dim=-1)[:, None] * m[None, :, None], n=L, dim=-1)
        c = (xb @ xb.transpose(-1, -2) / L).double()
        tr = c.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None]
        out.append(0.9 * c + 0.1 * tr * torch.eye(c.shape[-1], device=DEV, dtype=c.dtype))
    return torch.cat(out)


def v5_isqrtm(c):
    e, V = torch.linalg.eigh(c)
    return V @ torch.diag_embed(e.clamp_min(1e-12) ** -0.5) @ V.transpose(-1, -2)


@torch.no_grad()
def v5_ts_feats(Cv, tr, bands):
    """Tangent-space features of all trials for a band set, reference = mean of training trials."""
    c = Cv[:, [BI[b] for b in bands]]
    ref = v5_isqrtm(c[tr].mean(0))
    e, V = torch.linalg.eigh(ref @ c @ ref)
    Lg = V @ torch.diag_embed(torch.log(e.clamp_min(1e-12))) @ V.transpose(-1, -2)
    C = c.shape[-1]
    iu = torch.triu_indices(C, C, device=DEV)
    w = torch.where(iu[0] == iu[1], 1.0, math.sqrt(2.0)).to(DEV, Lg.dtype)
    return (Lg[..., iu[0], iu[1]] * w).reshape(len(c), -1).cpu().numpy()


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



def shuffled_splits(y):
    return [(r, f, tr, te) for r in range(CFG["repeats"])
            for f, (tr, te) in enumerate(StratifiedKFold(CFG["folds"], shuffle=True, random_state=r).split(y, y))]


def blocked_splits(n):
    out = []
    for f, (a, b) in enumerate(KFold(CFG["folds"], shuffle=False).split(np.arange(n))):
        out.append((0, f, a[(a < b.min() - CFG["gap"]) | (a > b.max() + CFG["gap"])], b))
    return out


def random_windows(arr, starts_or_n, rng):
    """arr (C, N): WIN-length crops at the given start positions (or n random ones)."""
    if np.isscalar(starts_or_n):
        starts_or_n = rng.integers(0, arr.shape[1] - WIN + 1, starts_or_n)
    return np.stack([arr[:, s:s + WIN] for s in starts_or_n])


def jepa_steps(model, sample, steps, lr, ema0, rng, log_every=0, tag=""):
    """Run JEPA training steps; `sample()` returns (x numpy (B, C, WIN), ch tensor)."""
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr,
                            weight_decay=0.05, betas=(0.9, 0.95))
    warm = max(1, steps // 15)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler(enabled=AMP and AMP_DTYPE == torch.float16)
    log, t0 = [], time.time()
    model.train()
    for step in range(steps):
        xs, ch = sample()
        x = xs.float() if torch.is_tensor(xs) else torch.tensor(xs, dtype=torch.float32, device=DEV)
        x = x * torch.empty(x.shape[0], 1, 1, device=DEV).uniform_(0.8, 1.2)
        with torch.autocast(DEV, dtype=AMP_DTYPE, enabled=AMP):
            loss, tstd = model(x, ch, sample_mask(x.shape[1], WIN // PATCH, rng))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        model.ema(ema0 + (1 - ema0) * step / steps)
        if log_every and (step % log_every == 0 or step == steps - 1):
            log.append(dict(tag=tag, step=step, loss=loss.item(), target_std=tstd.item(), sec=time.time() - t0))
            print(log[-1], flush=True)
    return log


def pretrain(corpus, g):
    """JEPA on the continuous recordings of `corpus` (people outside group g). Returns the full JEPA state."""
    rng = np.random.default_rng(100 + g)
    seed_all(100 + g)
    model = JEPA(len(CH_VOCAB), **CFG).to(DEV)

    conts = [torch.as_tensor(np.asarray(d["cont"]), device=DEV) for d in corpus]   # recordings live on the GPU
    ar = torch.arange(WIN, device=DEV)

    def sample():   # same random draws as the CPU version: identical crops
        i = int(rng.integers(len(corpus)))
        c = conts[i]
        st = torch.as_tensor(rng.integers(0, c.shape[1] - WIN + 1, CFG["pretrain_bs"]), device=DEV)
        return c[:, st[:, None] + ar].permute(1, 0, 2), ch_index(corpus[i])

    log = jepa_steps(model, sample, CFG["pretrain_steps"], CFG["pretrain_lr"], CFG["ema"], rng,
                     log_every=max(1, CFG["pretrain_steps"] // 20), tag=f"pretrain-g{g}")
    pd.DataFrame(log).to_csv(f"{OUT}/pretrain_log_g{g}.csv", index=False)
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def augment(x):
    B, C, _ = x.shape
    x = x * torch.empty(B, 1, 1, device=DEV).uniform_(0.8, 1.2)
    x = x + 0.05 * torch.randn_like(x)
    keep = (torch.rand(B, C, 1, device=DEV) > 0.1).float()
    return x * keep


@torch.no_grad()
def predict(model, X, ch, s=None, bs=256):
    """Mean class probabilities over 3 crops (start, middle, end). X: numpy or a tensor already on the GPU."""
    model.eval()
    Xg = X if torch.is_tensor(X) else torch.as_tensor(np.asarray(X), device=DEV)
    L = Xg.shape[-1]
    sg = torch.as_tensor(np.zeros(len(Xg), np.int64) if s is None else s, device=DEV)
    starts = sorted({0, (L - WIN) // 2, L - WIN})
    out = 0
    for st in starts:
        probs = []
        for i in range(0, len(Xg), bs):
            xb = Xg[i:i + bs, :, st:st + WIN].float()
            with torch.autocast(DEV, dtype=AMP_DTYPE, enabled=AMP):
                probs.append(model(xb, ch, sg[i:i + bs]).float().softmax(-1))
        out = out + torch.cat(probs)
    return (out / len(starts)).cpu().numpy()


def fit(model, Xtr, ytr, Xva, yva, ch, seed, s_tr=None, s_va=None, epochs=None):
    """Early stopping on validation balanced accuracy; returns the best model.
    The linear-probe phase applies only to pretrained backbones."""
    seed_all(seed)
    rng = np.random.default_rng(seed)
    s_tr = np.zeros(len(Xtr), np.int64) if s_tr is None else s_tr
    pre = getattr(model, "pretrained", False)
    E = epochs or CFG["ft_epochs"]
    LP = CFG["lp_epochs"] if pre else 0
    is_tf = isinstance(model, Classifier)
    best, best_state = -1, None
    Xg = torch.as_tensor(np.asarray(Xtr), device=DEV)
    Xv = torch.as_tensor(np.asarray(Xva), device=DEV)
    ar = torch.arange(WIN, device=DEV)
    for phase, n_ep in (("lp", LP), ("ft", E - LP)):
        if n_ep <= 0:
            continue
        if is_tf:
            for p in model.bb.parameters():
                p.requires_grad = phase == "ft"
            groups = [{"params": [p for n, p in model.named_parameters() if not n.startswith("bb.")], "lr": 1e-3}]
            if phase == "ft":
                groups.append({"params": model.bb.parameters(),
                               "lr": CFG["ft_lr_pre"] if pre else CFG["ft_lr_scratch"]})
        else:
            groups = [{"params": model.parameters(), "lr": 1e-3}]
        opt = torch.optim.AdamW(groups, weight_decay=0.05)
        warm = max(1, n_ep // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda e: min(1.0, (e + 1) / warm) * 0.5 * (1 + math.cos(math.pi * e / n_ep)))
        scaler = torch.amp.GradScaler(enabled=AMP and AMP_DTYPE == torch.float16)
        for ep in range(n_ep):
            model.train()
            perm = rng.permutation(len(Xtr))
            for i in range(0, len(perm), CFG["ft_bs"]):
                idx = perm[i:i + CFG["ft_bs"]]
                st = rng.integers(0, Xtr.shape[-1] - WIN + 1, len(idx))
                cols = (torch.as_tensor(st, device=DEV)[:, None] + ar)[:, None, :].expand(-1, Xg.shape[1], -1)
                xb = torch.gather(Xg[torch.as_tensor(idx, device=DEV)], 2, cols).float()
                yb = torch.tensor(ytr[idx], device=DEV)
                sb = torch.tensor(s_tr[idx], device=DEV)
                with torch.autocast(DEV, dtype=AMP_DTYPE, enabled=AMP):
                    loss = F.cross_entropy(model(augment(xb), ch, sb).float(), yb, label_smoothing=0.1)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update()
            sched.step()
            acc = balanced_accuracy_score(yva, predict(model, Xv, ch, s_va).argmax(1))
            if acc > best:
                best, best_state = acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best


RESULTS, PROBS = [], {}


def record(**r):
    RESULTS.append(r)
    pd.DataFrame(RESULTS).to_csv(f"{OUT}/results.csv", index=False)


@contextlib.contextmanager
def guard(name):
    try:
        yield
    except Exception:
        print(f"FAILED: {name}", flush=True)
        traceback.print_exc()
        if DEV == "cuda":
            torch.cuda.empty_cache()


def new_classifier(bb_state, K, C, cov=False, cov_bands=None):
    bb = Backbone(CFG["dim"], CFG["depth"], CFG["heads"], len(CH_VOCAB))
    if bb_state is not None:
        bb.load_state_dict(bb_state)
    clf = Classifier(bb, K, CFG["dim"], C, cov=cov, cov_bands=cov_bands).to(DEV)
    clf.pretrained = bb_state is not None
    return clf


def lowpass(W, hi=30.0):
    """Remove everything at and above `hi` Hz (FFT mask), for the muscle check."""
    f = np.fft.rfftfreq(W.shape[-1], 1 / FS)
    Z = np.fft.rfft(np.asarray(W, np.float32), axis=-1)
    Z[..., f >= hi] = 0
    return np.fft.irfft(Z, n=W.shape[-1], axis=-1).astype(np.float32)


def inner_split(tr, y, K, seed):
    """15% of the training fold for early stopping, stratified when every class allows it."""
    n_va = max(K, int(round(0.15 * len(tr))))
    try:
        return train_test_split(tr, test_size=n_va, stratify=y[tr], random_state=seed)
    except ValueError:   # a class with a single training trial (possible in blocked folds)
        return train_test_split(tr, test_size=n_va, random_state=seed)


def evaluate(d, g, task, window, W, Wlow, Cv, y, K, idx, proto, splits, models, bb_pre):
    """All models on one task, window and protocol; predictions pooled over the folds of each repeat."""
    ch, C, lo = ch_index(d), W.shape[1], TASKS[task][0]
    reps = sorted({r for r, *_ in splits})
    P = {m: {r: np.zeros((len(y), K)) for r in reps} for m in models}
    for r, f, tr, te in splits:
        for kind in models:
            if kind == "ts-lr":
                Fe = v5_ts_feats(Cv, tr, V4B)
                P[kind][r][te] = lr(Fe[tr], y[tr], Fe[te], 0.1, K)
                continue
            low = kind == "jepa-cov-low"
            Win, bands = (Wlow, LOW_BANDS) if low else (W, None)
            fit_i, va = inner_split(tr, y, K, 1000 * r + f)
            m = new_classifier(None if kind == "scratch" else bb_pre, K, C,
                               cov=kind in ("jepa-cov", "jepa-cov-low"), cov_bands=bands)
            if m.cov is not None:
                m.refs = person_ref(Win[fit_i], bands)[None]
            m, _ = fit(m, Win[fit_i], y[fit_i], Win[va], y[va], ch, 1000 * r + f)
            P[kind][r][te] = predict(m, Win[te], ch)
            if r in SAVE_REPEATS:
                save_net(m, f"{WDIR}/{d['subj']}/{task}_{window}_{proto}_{kind}_r{r}f{f}.pt", model=kind, task=task,
                         window=window, protocol=proto, repeat=r, fold=f, group=g, classes=KO_CLASSES[lo:lo + K],
                         trials=idx, train=fit_i, val=va, test=te, input_lowpass_hz=30.0 if low else None)
            del m
    if all(m in P for m in ENS_L):
        P["ens-l"] = {r: np.mean([P[m][r] for m in ENS_L], 0) for r in reps}
    for m, pr in P.items():
        s = [balanced_accuracy_score(y, pr[r].argmax(1)) for r in reps]
        PROBS[(d["subj"], task, window, proto, m)] = np.stack([pr[r] for r in reps])
        record(subject=d["subj"], group=g, task=task, window=window, protocol=proto, model=m,
               bacc=float(np.mean(s)), bacc_sd=float(np.std(s)), chance=1 / K)


def run_person(d, g, bb_pre):
    keep, t0 = d["rest_ok"].astype(bool), time.time()
    for task, (lo, hi) in TASKS.items():
        idx = np.flatnonzero(keep & (d["y"] >= lo) & (d["y"] < hi))
        y, K = d["y"][idx] - lo, hi - lo
        for window, arr, (a, b) in (("imagined", d["X"], IMAG), ("rest", d["rest"], RESTW)):
            W = np.ascontiguousarray(arr[idx][:, :, a:b])
            Wlow, Cv = lowpass(W), v5_band_covs(W)
            for proto, splits, models in (("shuffled", shuffled_splits(y), MODELS),
                                          ("blocked", blocked_splits(len(y)), BLOCKED_MODELS)):
                with guard(f"{d['subj']} {task} {window} {proto}"):
                    evaluate(d, g, task, window, W, Wlow, Cv, y, K, idx, proto, splits, models, bb_pre)
            del Cv
    np.savez(f"{OUT}/probs_{d['subj']}.npz", **{"|".join(k[1:]): v for k, v in PROBS.items() if k[0] == d["subj"]})
    open(f"{OUT}/done_{d['subj']}.txt", "w").write(f"v5-large g{g}")
    r = pd.DataFrame([x for x in RESULTS if x["subject"] == d["subj"] and x["protocol"] == "shuffled"])
    print(f"\n{d['subj']} ({(time.time() - t0) / 60:.0f} min), shuffled folds, balanced accuracy %:")
    print((100 * r.pivot_table(index=["task", "window"], columns="model", values="bacc")).round(1).to_string(), flush=True)


# %% [markdown]
# ## 3. Run: for each group, the pretrained JEPA (reused when found) → every person in the group
# Resumable: finished people are skipped, and their scores are kept.

# %%
T_START = time.time()
GROUPS_RUN = [g for g in range(len(GROUPS)) if RUN_GROUPS == "all" or str(g) in RUN_GROUPS.split(",")]
MAX_PEOPLE = int(os.environ.get("EEG_MAX_PEOPLE", 10 ** 6))   # testing only
DONE = set()
for f in sorted(glob.glob(f"{OUT}/done_*.txt") + glob.glob(f"{INPUT}/**/done_*.txt", recursive=True)):
    subj = os.path.basename(f)[5:-4]
    if not open(f).read().strip().startswith("v5-large") or subj in DONE:
        continue
    DONE.add(subj)
    folder = os.path.dirname(f)
    rf = os.path.join(folder, "results.csv")
    if os.path.exists(rf):
        old = pd.read_csv(rf)
        RESULTS.extend(old[old.subject == subj].to_dict("records"))
    if os.path.abspath(folder) != os.path.abspath(OUT):
        for extra in (f"probs_{subj}.npz", os.path.basename(f)):
            if os.path.exists(os.path.join(folder, extra)):
                subprocess.run(["cp", os.path.join(folder, extra), OUT])
if DONE:
    print(f"Already finished in earlier runs, skipped here: {sorted(DONE)}", flush=True)
    pd.DataFrame(RESULTS).to_csv(f"{OUT}/results.csv", index=False)

times, stopped = [], False
for g in GROUPS_RUN:
    todo = [d for d in GROUPS[g] if d["subj"] not in DONE]
    if not todo or stopped:
        continue
    corpus = [d for d in DATA if all(d is not t for t in GROUPS[g])]
    names = [d["subj"] for d in corpus]
    path = find_input(f"jepa_full_g{g}.pt")
    saved = torch.load(path, map_location=DEV, weights_only=False) if path else None
    if saved is not None and saved.get("cfg") == CFG_KEY and saved.get("corpus") == names:
        jepa_state = saved["state"]
        print(f"group {g}: reusing the pretrained JEPA from {path}", flush=True)
    else:
        t0 = time.time()
        jepa_state = pretrain(corpus, g)
        print(f"group {g}: pretraining on {len(corpus)} people done in {(time.time() - t0) / 60:.1f} min", flush=True)
    if path != f"{OUT}/jepa_full_g{g}.pt":   # keep a copy in this output, so it is complete on its own
        torch.save(dict(cfg=CFG_KEY, corpus=names, state=jepa_state), f"{OUT}/jepa_full_g{g}.pt")
    bb_pre = {k[4:]: v for k, v in jepa_state.items() if k.startswith("ctx.")}
    for d in todo:
        used, need = (time.time() - T_SESSION) / 3600, (max(times) if times else FIRST_PERSON_H)
        if used + need > BUDGET_H or len(times) >= MAX_PEOPLE:
            print(f"Stopping: {used:.1f} h used (budget {BUDGET_H} h) or the people limit was reached.", flush=True)
            stopped = True
            break
        t1 = time.time()
        with guard(f"person {d['subj']}"):
            run_person(d, g, bb_pre)
            DONE.add(d["subj"])
        times.append((time.time() - t1) / 3600)
    del jepa_state, bb_pre
    if DEV == "cuda":
        torch.cuda.empty_cache()

LEFT = [d["subj"] for g in GROUPS_RUN for d in GROUPS[g] if d["subj"] not in DONE]
print(f"\nNOT FINISHED. Still to run: {LEFT}. Run again: it continues from here." if LEFT
      else f"\nCOMPLETE: all people in groups {GROUPS_RUN} done.", flush=True)

# %% [markdown]
# ## 4. Results (every finished person, including resumed ones)
# - **Regression check:** `ts-lr` against v5's printed table (same code, same 3 × 5 folds).
# - **Tables**, **imagined − rest**, the **pre-declared** rows, the **null check**, **paired net gains**:
#   - pretraining: `scratch` → `jepa`
#   - covariance stream: `jepa` → `jepa-cov`
#   - muscle: `jepa-cov-low` → `jepa-cov`
#   - against v5's `ens`
# - **Blocked folds.**

# %%
V5 = {("ts-lr", "phoneme", "imagined"): [20.6, 6.7, 18.7, 33.3, 12.3, 9.9, 12.7, 16.3, 18.3, 18.3, 13.9, 11.9, 15.5, 19.4],
      ("ts-lr", "phoneme", "rest"): [12.7, 10.8, 11.9, 17.1, 14.7, 11.9, 8.3, 14.3, 17.1, 13.9, 13.1, 11.9, 7.9, 16.2],
      ("ts-lr", "word", "imagined"): [15.0, 22.2, 31.2, 34.7, 27.1, 16.7, 30.6, 28.5, 22.9, 36.8, 30.6, 34.7, 30.6, 28.9],
      ("ts-lr", "word", "rest"): [20.6, 29.9, 27.8, 31.9, 23.6, 33.3, 14.6, 32.6, 25.7, 28.5, 22.2, 29.9, 10.4, 27.2],
      ("v5-ens", "pooled", "imagined"): [17.6, 16.7, 28.5, 33.8, 17.9, 17.9, 27.5, 25.3, 18.9, 26.0, 19.7, 18.7, 21.0, 26.1],
      ("v5-ens", "pooled", "rest"): [15.4, 17.0, 17.4, 18.4, 19.7, 17.7, 11.6, 15.7, 17.4, 17.7, 17.4, 19.9, 11.4, 18.4]}

res = pd.DataFrame(RESULTS)
W8 = {"phoneme": 7 / 11, "word": 4 / 11}
CH = {"phoneme": 1 / 7, "word": 1 / 4, "pooled": 2 / 11}
both = res.groupby(["subject", "window", "protocol", "model"]).task.transform("nunique") == 2
pool_ = (res[both].assign(bacc=lambda t: t.bacc * t.task.map(W8))
         .groupby(["subject", "window", "protocol", "model"], as_index=False).bacc.sum()
         .assign(task="pooled", chance=2 / 11))
res = pd.concat([res, pool_], ignore_index=True)
res.to_csv(f"{OUT}/results.csv", index=False)
if not SMOKE:
    v5r = pd.DataFrame([dict(subject=s, model=m, task=t, window=w, bacc=v / 100)
                        for (m, t, w), vals in V5.items() for s, v in zip(KO_SUBJ, vals)])
    v5r["model"] = v5r.model.map(lambda m: "v5 " + m if m == "ts-lr" else m)
    res = pd.concat([res, v5r.assign(protocol="shuffled", chance=lambda t: t.task.map(CH))], ignore_index=True)
SHOW = MODELS + ["ens-l", "v5-ens"]


def wil(diff):
    diff = diff.dropna()
    try:
        return float(wilcoxon(diff).pvalue) if (diff != 0).sum() >= 5 else float("nan")
    except ValueError:
        return float("nan")


def table(task, window, proto="shuffled", models=SHOW):
    t = res[(res.task == task) & (res.window == window) & (res.protocol == proto)]
    t = t.pivot_table(index="subject", columns="model", values="bacc")
    t = t[[m for m in models if m in t]]
    t.loc["MEAN"] = t.mean()
    return t


if not SMOKE:
    reg = []
    for task in ("phoneme", "word"):
        for window in ("imagined", "rest"):
            t = res[(res.task == task) & (res.window == window) & (res.protocol == "shuffled")]
            t = t.pivot_table(index="subject", columns="model", values="bacc")
            if {"ts-lr", "v5 ts-lr"} <= set(t):
                reg.append((100 * (t["ts-lr"] - t["v5 ts-lr"])).abs().max())
    if reg:
        worst = max(reg)
        print(f"Regression check, ts-lr here against v5's table (largest difference {worst:.2f} points):",
              "PASSED" if worst <= 0.15 else "FAILED - not the same folds or features as v5")

TAB = {}
for task in CH:
    for window in ("imagined", "rest"):
        TAB[task, window] = t = table(task, window)
        t.to_csv(f"{OUT}/table_{task}_{window}.csv")
        print(f"\n{task}, {window} window, shuffled folds, balanced accuracy % (chance {100 * CH[task]:.1f}):")
        print((100 * t).round(1).to_string())

rows, prs = [], []
for task in CH:
    im, re_ = TAB[task, "imagined"].drop("MEAN"), TAB[task, "rest"].drop("MEAN")
    for m in SHOW:
        if m in im and m in re_:
            diff = im[m] - re_[m]
            rows.append(dict(task=task, model=m, chance=round(100 * CH[task], 1), imagined=round(100 * im[m].mean(), 1),
                             rest=round(100 * re_[m].mean(), 1), imagined_minus_rest=round(100 * diff.mean(), 1),
                             people_above=int((diff > 0).sum()), people=int(diff.notna().sum()),
                             p_vs_rest=round(wil(diff), 4), p_vs_chance=round(wil(im[m] - CH[task]), 4),
                             rest_p_vs_chance=round(wil(re_[m] - CH[task]), 4)))
    for a, b in [("ts-lr", "jepa-cov"), ("ts-lr", "jepa"), ("scratch", "jepa"), ("jepa", "jepa-cov"),
                 ("jepa-cov-low", "jepa-cov"), ("ts-lr", "ens-l"), ("v5-ens", "ens-l"), ("v5-ens", "jepa-cov")]:
        if a in im and b in im and a in re_ and b in re_:
            gi, gr = im[b] - im[a], re_[b] - re_[a]
            net = (gi - gr).dropna()
            prs.append(dict(task=task, base=a, new=b, gain_points=round(100 * gi.mean(), 2), wins=int((gi > 0).sum()),
                            p=round(wil(gi), 4), rest_gain=round(100 * gr.mean(), 2), net_gain=round(100 * net.mean(), 2),
                            net_wins=int((net > 0).sum()), net_p=round(wil(net), 4)))
HEAD = pd.DataFrame(rows)
PAIR = pd.DataFrame(prs)
HEAD.to_csv(f"{OUT}/headline.csv", index=False)
PAIR.to_csv(f"{OUT}/paired.csv", index=False)
print("\nHEADLINE (percentage points, Wilcoxon over people):")
print(HEAD.to_string(index=False))
print("\nGains; net_gain = imagined gain - rest gain. scratch -> jepa = pretraining; jepa -> jepa-cov = covariance "
      "stream; jepa-cov-low -> jepa-cov = what 30-45 Hz adds (possible muscle):")
print(PAIR.to_string(index=False))
print("\nPRE-DECLARED (pooled task):")
print(PAIR[(PAIR.task == "pooled") & (((PAIR.base == "ts-lr") & (PAIR.new == "jepa-cov")) |
                                      ((PAIR.base == "v5-ens") & (PAIR.new == "ens-l")))].to_string(index=False))
bad = HEAD[(HEAD.rest_p_vs_chance < 0.05) & (HEAD.rest > HEAD.chance)]
print("\nWARNING: rest null above chance for " + str(bad[["task", "model"]].values.tolist()) if len(bad)
      else "\nNull check passed: no rest-window score significantly above chance.")

bl = res[res.protocol == "blocked"]
if len(bl):
    t = bl.pivot_table(index=["task", "model"], columns="window", values="bacc")
    if {"imagined", "rest"} <= set(t):
        t["imagined_minus_rest"] = t.imagined - t.rest
    print("\nSensitivity: blocked folds inside each block, mean % over people:")
    print((100 * t).round(1).to_string())
print(f"\nTotal time {(time.time() - T_SESSION) / 60:.0f} min")
