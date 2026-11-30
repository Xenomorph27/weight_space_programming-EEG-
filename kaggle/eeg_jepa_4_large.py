# %% [markdown]
# # EEG-JEPA v4 large: Kara One, leak-controlled evaluation, large transformer (GPU-server edition)
#
# **What this is.** v4, unchanged in method, with the large transformer: dim 256, depth 8, 8 heads, about 6.9M parameters per network (the v2 "large" setting, pretraining lr 2e-4, EMA 0.998). The same 14 people are split into the same 3 groups, with the same blocked folds, models, rest-window nulls and checks. Every trained network is saved for weight-space experiments.
#
# **Built for a big GPU** (A100, H100, L40S; it also runs on smaller ones):
# - one run covers all 3 groups end to end: download, preprocessing, JEPA pretraining, the multi-subject stage, every person, results
# - bf16 mixed precision and TF32 on GPUs that support them
# - each person's recordings and trials stay on the GPU; training crops are cut there, with the same random draws as before
# - people are downloaded and preprocessed in parallel (`EEG_DL_WORKERS`, default 4)
# - runs on Kaggle, Colab or any Linux GPU server; paths are detected (`EEG_OUT`, `EEG_INPUT` override them)
#
# **Settings** (environment variables, or edit the first code cell):
#
# | Variable | Default | Meaning |
# |---|---|---|
# | `EEG_DATA` | `raw` | `raw`: download Kara One from the University of Toronto (about 24 GB) and preprocess. `release`: download this project's preprocessed cache from GitHub (about 750 MB, SHA256-checked). |
# | `EEG_GROUPS` | `all` | `0`, `1`, `2` or e.g. `0,2`: run only those person groups. Use it to spread groups over several GPUs, then merge with `eeg_jepa_4_large_results`. |
# | `EEG_BUDGET_H` | `inf` | stop starting new people after this many hours (set 11 on Kaggle) |
# | `EEG_SAVE_FP32` | off | `1`: save networks in float32 instead of float16 |
#
# **Resumable.** Finished people, pretrained JEPAs and multi-subject models are reused from the output folder, or from an earlier run's output placed under `INPUT`. Rerunning continues where it stopped.
#
# **Saved:**
# - `weights/<person>/<window>_<model>_fold<k>.pt`: every trained network (eegnet, scratch, jepa, jepa-cov, jepa-cov-rc, msup, and the rest-window nulls), with its train, validation and test trial indices
# - `jepa_full_g<g>.pt`: the whole pretrained JEPA
# - `jepa_backbone_g<g>.pt`, `msup_g<g>.pt`
# - `probs_<person>.npz`: test-fold class probabilities
# - `results.csv` and the v4 tables
#
# **Caution.** v4's 11-way task includes the Kara One block shortcut (phoneme block, then word block). Treat this as a record of v4 at large size, and use v5 large for fair numbers.
#
# ---
# *v4 description, unchanged:*
#
# **Why v4.** In v3, a classifier given only the rest window *before* each trial (recorded before the person hears the prompt) predicted the trial's label at 17.7% on average, against 9.1% chance. Pre-prompt brain activity cannot contain the imagined word, so some non-speech information reaches the label. The cause is not known yet. v4 measures it and reports results that it cannot inflate.
#
# **What changed from v3**
# 1. **Trial-order report** printed straight after loading, before any training:
#    - how often the same word repeats on the next trial (random order: about 1/11)
#    - mean run length
#    - word × session-fifth counts, with a chi-square test
#    - classes missing from any training fold
#    - whether the previous word predicts the next one (lag-1), compared with shuffled orders
#    - per person, whether the rest window predicts the *previous* trial's word (the rest window starts about 10 ms after that word is spoken)
# 2. **Blocked folds are now the main protocol.** Trials are sorted by time, the session is cut into 5 contiguous blocks, and 2 trials on each side of the test block are removed from training (purge gap). Inner validation is also a contiguous block.
# 3. **Matched null for every key model.** The same pipeline and the same folds are run on the rest window instead of the imagined window. **Headline = imagined minus rest**, per person, with a Wilcoxon test over people. This stays calibrated even when blocked folds shift class priors, which can push raw scores below 9.1%.
#    - Both windows are 3 s long: imagined seconds 1-4 (this also skips the first second after the heard prompt), and the last 3 s of the 4.5 s rest window.
# 4. **Re-centring arm (`-rc`), kept separate.** The covariance features are mapped to tangent space at a *local* reference: the mean covariance of the first 1.5 s of the rest windows of trials i-2, i-1, and i, blended 50/50 with the person's overall rest mean. A 62 × 62 reference built only from 1.5 s pieces is too noisy, which a synthetic 62-channel test showed. All of it is recorded before trial i's prompt, and it reduces slow drift.
#    - These 1.5 s pieces are never evaluated, so the imagined window and the null are treated alike. A synthetic test showed that putting evaluated windows inside the references biases the null.
#    - Applied only to the covariance features (`ts-lr-rc`, `jepa-cov-rc`); the raw signal is not whitened. `ts-lr` and `jepa-cov` stay as in v3.
# 5. **Shuffled folds kept for `ts-lr`** (imagined and rest, raw and `-rc`), plus `ts-lr 5s` (the exact v3 setting), to link back to v3.
# 6. **Removed:** subject-adaptive JEPA and `full` (2.3 points below `jepa-cov` over 9 people in v3). Pretraining is cut to 4,000 steps (the loss is lowest near step 500).
#
# | Model | What it is | Rest-window null |
# |---|---|---|
# | `eegnet` | baseline CNN | |
# | `ts-lr` | tangent space + logistic regression, reference = mean of training trials | yes |
# | `ts-lr-rc` | same, local rest reference per trial | yes |
# | `scratch` | transformer, random init | |
# | `jepa` | + JEPA pretraining | |
# | `jepa-cov` | + covariance stream | yes |
# | `jepa-cov-rc` | covariance stream with local rest reference | yes |
# | `msup` | multi-subject training + subject layer, calibrated per person | |
# | `ensemble` | mean of ts-lr, ts-lr-rc, jepa-cov, jepa-cov-rc | yes |
#
# Outputs:
# - `results.csv`: every score
# - `order_report.csv`: trial-order statistics per person
# - `imagined_table.csv`, `rest_table.csv`: people × models, blocked folds
# - `headline.csv`: imagined − rest, per model
# - `paired.csv`: step-by-step gains on the imagined window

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
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
import torch, torch.nn as nn, torch.nn.functional as F

warnings.filterwarnings("ignore")
SMOKE = os.environ.get("EEG_SMOKE") == "1"   # tiny synthetic run to test the code paths on CPU
FS = 128                 # common sample rate
WIN = 3 * FS             # model input: 3 s crops (384 samples)
PATCH = 32               # 0.25 s per token
BAND = (0.5, 45.0)
TRIAL = 5 * FS           # imagined-speech window
REST = int(4.5 * FS)     # rest ("clearing") window before each trial, as cached
REF_LEN = REST - WIN     # first 1.5 s of each rest window: used only to build re-centring references
IMAG_START = FS          # evaluated imagined window = seconds 1-4 (3 s), the same length as the null window
COV_BANDS = [(4, 8), (8, 13), (13, 30), (30, 45)]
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

CFG = dict(
    dim=256, depth=8, heads=8, pred_dim=128, pred_depth=3, pretrain_lr=2e-4, ema=0.998,   # "large" (v2); base was 128/4/4, 5e-4, 0.996
    pretrain_steps=20 if SMOKE else 4000,    # v3 logs: the JEPA loss is lowest near step 500
    pretrain_bs=8 if SMOKE else 64,
    ft_epochs=2 if SMOKE else 40, lp_epochs=1 if SMOKE else 5, ft_bs=8 if SMOKE else 32,
    ft_lr_scratch=5e-4, ft_lr_pre=2e-4,      # backbone learning rates (heads use 1e-3)
    msup_epochs=2 if SMOKE else 30,          # multi-subject stage
    folds=2 if SMOKE else 5, groups=2 if SMOKE else 3,
    gap=2,        # purge: trials this close to the test block are dropped from training
    rc_prev=3,    # local reference = rest-window starts of this many trials up to trial i
    rc_own=True,  # include trial i's own rest-window start (recorded before its prompt)
    rc_blend=0.5, # weight of the person's overall rest mean in each local reference (keeps 62 x 62 well-conditioned)
)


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
      f"| run {'v4-large'}: groups {RUN_GROUPS}, data {DATA_SOURCE}, budget {BUDGET_H} h", flush=True)

# %% [markdown]
# ## 1. Load Kara One
# The data comes straight from the University of Toronto, so Internet must be on (about 45 min for 14 people). Each person is cached to `cache/karaone3_<id>.npz`. If a previous v3 run's output is attached as an input, its cache is reused and the download is skipped.
#
# Each person's dict holds:
# - `cont`: the continuous session (channels × time), for JEPA pretraining
# - `X`, `y`: the 5 s imagined-speech trials and their labels
# - `rest`: the rest window before each trial, for the leakage check
# - `think`: where each imagined window starts in `cont`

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

def fake_subject(s, C, n_trials, rng):
    """Synthetic stand-in for SMOKE runs: a class-specific rhythm on channel 0."""
    ch = [f"E{k}" for k in range(C - 3)] + ["FZ", "CZ", "PZ"]
    y = np.arange(n_trials) % N_CLS
    rng.shuffle(y)
    t = np.arange(TRIAL) / FS
    X = rng.standard_normal((n_trials, C, TRIAL)).astype(np.float32)
    X[:, 0] += np.sin(2 * np.pi * (4 + 2 * y[:, None]) * t + rng.uniform(0, 6.3, (n_trials, 1)))
    cont = rng.standard_normal((C, 60 * FS)).astype(np.float16)
    return dict(subj=s, ch=ch, cont=cont, X=X.astype(np.float16), y=y,
                rest=rng.standard_normal((n_trials, C, REST)).astype(np.float16),
                rest_ok=np.ones(n_trials, bool), think=np.arange(n_trials) * 40 + 100)


t0 = time.time()
if SMOKE:
    rng = np.random.default_rng(0)
    DATA = [fake_subject(f"K{i}", 12, 44, rng) for i in range(4)]
else:
    DATA = load_all(KO_SUBJ, t0)
for d in DATA:
    o = np.argsort(d["think"], kind="stable")            # trials in time order
    for k in ("X", "y", "rest", "rest_ok", "think"):
        d[k] = d[k][o]
    counts = np.bincount(d["y"], minlength=N_CLS)
    print(f"   {d['subj']} y: {counts.tolist()}")
    assert SMOKE or counts.min() > 0 and counts.max() <= 2 * counts.min(), f"unbalanced labels in {d['subj']}"
assert len(DATA) >= 2 * CFG["groups"], "too few people loaded"


def blocked_folds(n):
    """Contiguous test blocks in time order; trials within `gap` of the test block are purged from training."""
    out = []
    for a, b in KFold(CFG["folds"], shuffle=False).split(np.arange(n)):
        a = a[(a < b.min() - CFG["gap"]) | (a > b.max() + CFG["gap"])]
        out.append((a, b))
    return out


def order_report(d):
    """How structured is the label sequence? (computed from labels and timing only)"""
    from scipy.stats import chi2_contingency
    y = d["y"]
    runs = np.diff(np.flatnonzero(np.r_[True, y[1:] != y[:-1], True]))
    blocks = np.array_split(np.arange(len(y)), 5)
    tab = np.array([np.bincount(y[b], minlength=N_CLS) for b in blocks])      # (5, N_CLS)
    tab = tab[:, tab.sum(0) > 0]
    p = float(chi2_contingency(tab)[1])
    missing = [N_CLS - len(np.unique(y[a])) for a, _ in blocked_folds(len(y))]

    def lag1(z):   # accuracy of guessing y[i] as the most common follower of y[i-1]
        T = np.zeros((N_CLS, N_CLS)); np.add.at(T, (z[:-1], z[1:]), 1)
        return T.max(1).sum() / (len(z) - 1)
    rng = np.random.default_rng(0)
    null = np.array([lag1(rng.permutation(y)) for _ in range(500)])
    return dict(subject=d["subj"], trials=len(y), repeat_next=round(float((y[1:] == y[:-1]).mean()), 3),
                repeat_if_random=round(1 / N_CLS, 3), mean_run=round(float(runs.mean()), 2), max_run=int(runs.max()),
                class_x_fifth_chi2_p=round(p, 4), classes_missing_in_train_folds=missing,
                lag1_guess=round(float(lag1(y)), 3), lag1_guess_if_random=round(float(null.mean()), 3),
                lag1_p=round(float((np.sum(null >= lag1(y)) + 1) / (len(null) + 1)), 4),
                median_gap_s=round(float(np.median(np.diff(d["think"]))) / FS, 1))


ORDER = pd.DataFrame([order_report(d) for d in DATA])
ORDER.to_csv(f"{OUT}/order_report.csv", index=False)
print("\nTrial-order report. No visible structure means: repeat_next ~0.09, chi2 p > 0.05, and lag1_guess close to\n"
      "lag1_guess_if_random with lag1_p > 0.05 (lag1 = can the previous word predict the next one?):")
print(ORDER.to_string(index=False))
for d in DATA:
    print(f"   {d['subj']} label sequence: {''.join('0123456789A'[c] for c in d['y'])}")
if (ORDER.classes_missing_in_train_folds.map(max) > 0).any():
    print("NOTE: some blocked training folds miss a class; those classes cannot be predicted in that fold.")

CH_VOCAB = sorted({c for d in DATA for c in d["ch"]})
CH_ID = {c: i for i, c in enumerate(CH_VOCAB)}


def ch_index(d):
    return torch.tensor([CH_ID[c] for c in d["ch"]], device=DEV)


# fixed person groups: JEPA is pretrained once per group, without that group's people
perm = np.random.default_rng(0).permutation(len(DATA))
GROUPS = [[DATA[i] for i in idx] for idx in np.array_split(perm, CFG["groups"])]
for g, grp in enumerate(GROUPS):
    print(f"group {g}: test people {[d['subj'] for d in grp]}")

# %% [markdown]
# ## 2. Model
# - **Tokens:** one per channel × 0.25 s, from a shared conv stem, plus a learned electrode embedding and a time embedding (same as v2).
# - **Encoder:** pre-norm transformer.
# - **Amplitude feature:** each token also carries its patch's log-amplitude, because the stem's GroupNorm removes it.
# - **Covariance stream:** Riemannian tangent-space features in 4 bands, re-centred per person and computed without gradients. One linear layer maps them to class scores, which are added to the transformer's scores.
# - **Subject layer:** a per-person 62 × 62 spatial map plus a subject token. Used by the multi-subject models.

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

# %% [markdown]
# ## 3. Training helpers
# - **JEPA steps:** used for pretraining.
# - **Fine-tuning:** a linear-probe phase (pretrained models only), then full fine-tuning.
#   - Augmentation: random 3 s crop, amplitude scaling, noise, channel dropout.
#   - Prediction: the average of 3 crops (start, middle, end).
#   - Early stopping on validation balanced accuracy.

# %%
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


def ts_lr(Xtr, ytr, Xte, rtr=None, rte=None):
    """Tangent-space + logistic regression on the whole window. Reference: the mean of the training trials,
    or (re-centring arm) a per-trial reference rtr / rte of shape (n, K, C, C)."""
    with torch.no_grad():
        if rtr is None:
            ref = isqrtm(band_covs(Xtr).mean(0))
            f = lambda X, r: tangent(band_covs(X), ref).reshape(len(X), -1).cpu().numpy()
        else:
            f = lambda X, r: tangent(band_covs(X), r).reshape(len(X), -1).cpu().numpy()
        clf = LogisticRegression(C=0.1, max_iter=5000).fit(f(Xtr, rtr), ytr)
        P = np.zeros((len(Xte), N_CLS))
        P[:, clf.classes_] = clf.predict_proba(f(Xte, rte))   # a class can be missing from a blocked training fold
        return P


RESULTS = []


def record(**r):
    RESULTS.append(r)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    pd.DataFrame(RESULTS).to_csv(f"{OUT}/results.csv", index=False)


@contextlib.contextmanager
def guard(name):
    """One failed experiment prints its error and the run moves on."""
    try:
        yield
    except Exception:
        print(f"FAILED: {name}", flush=True)
        traceback.print_exc()
        if DEV == "cuda":
            torch.cuda.empty_cache()

# %% [markdown]
# ## 4. Multi-subject stage
# Starting from a group's JEPA backbone (with the covariance stream and a subject layer per person), the model is trained on all labelled trials of the people *outside* that group.
#
# For each test person, `calibrate()` makes a copy for that person:
# - the subject layer is set to the average of the learned ones
# - the subject token is set to the average token
# - the re-centring uses the person's own training trials
#
# The copy is then fine-tuned on that person's training folds.

# %%
def new_classifier(bb_state=None, cov=False, n_subj=0, C=None):
    bb = Backbone(CFG["dim"], CFG["depth"], CFG["heads"], len(CH_VOCAB))
    if bb_state is not None:
        bb.load_state_dict(bb_state)
    clf = Classifier(bb, N_CLS, CFG["dim"], C, cov=cov, n_subj=n_subj).to(DEV)
    clf.pretrained = bb_state is not None
    return clf


def multi_subject(bb_state, people, g):
    C = people[0]["X"].shape[1]
    model = new_classifier(bb_state, cov=True, n_subj=len(people), C=C)
    model.refs = torch.stack([person_ref(d["X"]) for d in people])
    X = np.concatenate([d["X"] for d in people]); y = np.concatenate([d["y"] for d in people])
    s = np.concatenate([np.full(len(d["y"]), i) for i, d in enumerate(people)])
    a, b = train_test_split(np.arange(len(y)), test_size=max(N_CLS, round(0.1 * len(y))), stratify=y, random_state=g)
    model, val = fit(model, X[a], y[a], X[b], y[b], ch_index(people[0]), 200 + g, s[a], s[b],
                     epochs=CFG["msup_epochs"])
    print(f"multi-subject stage g{g}: {len(people)} people, {len(a)} trials, pooled val bacc {val:.3f}", flush=True)
    return model


def calibrate(model_a, ref, bb_state=None):
    m = copy.deepcopy(model_a)
    m.subj = nn.Parameter(model_a.subj.detach().mean(0, keepdim=True).clone())
    m.s_emb = nn.Embedding(1, CFG["dim"]).to(DEV)
    m.s_emb.weight.data = model_a.s_emb.weight.detach().mean(0, keepdim=True).clone()
    m.refs = ref[None]
    if bb_state is not None:
        m.bb.load_state_dict(bb_state)
    m.pretrained = True
    return m

# %% [markdown]
# ## 5. Run: for each group, pretrain → multi-subject stage → test each person in the group
# For each person, every model uses the same blocked folds. The models with a null are then run again on the rest window, with the same folds.

# %%
IMAG_MODELS = ["eegnet", "ts-lr", "ts-lr-rc", "scratch", "jepa", "jepa-cov", "jepa-cov-rc", "msup"]
NULL_MODELS = ["ts-lr", "ts-lr-rc", "jepa-cov", "jepa-cov-rc"]
ENSEMBLE = ["ts-lr", "ts-lr-rc", "jepa-cov", "jepa-cov-rc"]
PROBS = {}


def inner_split(a, f):
    """Contiguous validation block inside the training trials (time order), purged from the rest of training."""
    if SMOKE:
        return a, a
    n_va = max(N_CLS, round(0.15 * len(a)))
    j = int(np.random.default_rng(f).integers(0, len(a) - n_va + 1))
    va = a[j:j + n_va]
    tr = np.concatenate([a[:max(0, j - CFG["gap"])], a[j + n_va + CFG["gap"]:]])
    return tr, va


def run_model(kind, W, y, folds, ch, C, bb_pre, model_a, refs):
    """One model on window array W (n, C, L) over the given folds -> (probabilities (n, N_CLS), per-fold bacc)."""
    P, accs, idx = np.zeros((len(y), N_CLS)), [], np.arange(len(y))
    for f, (a, b) in enumerate(folds):
        if kind == "ts-lr":
            p = ts_lr(W[a], y[a], W[b])
        elif kind == "ts-lr-rc":
            p = ts_lr(W[a], y[a], W[b], refs[a], refs[b])
        else:
            tr, va = inner_split(a, f)
            s_tr = s_va = s_te = None
            if kind == "eegnet":
                m = EEGNet(C, N_CLS).to(DEV)
            elif kind == "scratch":
                m = new_classifier(None, C=C)
            elif kind == "jepa":
                m = new_classifier(bb_pre, C=C)
            elif kind == "jepa-cov":
                m = new_classifier(bb_pre, cov=True, C=C)
                m.refs = person_ref(W[tr])[None]
            elif kind == "jepa-cov-rc":
                m = new_classifier(bb_pre, cov=True, C=C)
                m.refs = refs                                  # one reference per trial, indexed by trial number
                s_tr, s_va, s_te = idx[tr], idx[va], idx[b]
            elif kind == "msup":
                m = calibrate(model_a, person_ref(W[tr]))
            else:
                raise ValueError(kind)
            m, _ = fit(m, W[tr], y[tr], W[va], y[va], ch, f, s_tr, s_va)
            p = predict(m, W[b], ch, s_te)
            if CUR:
                save_net(m, f"{WDIR}/{CUR['subj']}/{CUR['window']}_{kind}_fold{f}.pt", model=kind,
                         window=CUR["window"], fold=f, classes=KO_CLASSES, train=tr, val=va, test=b)
        P[b] = p
        accs.append(balanced_accuracy_score(y[b], p.argmax(1)))
    return P, accs


def run_person(d, g, bb_pre, model_a):
    y, ch, C = d["y"], ch_index(d), d["X"].shape[1]
    X = d["X"][:, :, IMAG_START:IMAG_START + WIN]       # imagined seconds 1-4
    XR = d["rest"][:, :, REF_LEN:REF_LEN + WIN]         # null: last 3 s of the rest window, same length
    refs = local_refs(d)
    rest_ok = bool(d["rest_ok"].all())
    if not rest_ok:
        print(f"  {d['subj']}: some rest windows missing, rest-window nulls skipped", flush=True)
    folds = blocked_folds(len(y))
    base = dict(subject=d["subj"], group=g, chance=1 / N_CLS)

    jobs = [("imagined", k) for k in IMAG_MODELS] + ([("rest", k) for k in NULL_MODELS] if rest_ok else [])
    for window, kind in jobs:
        W = X if window == "imagined" else XR
        CUR.update(subj=d["subj"], window=window)
        with guard(f"{d['subj']} {window} {kind}"):
            t1 = time.time()
            P, accs = run_model(kind, W, y, folds, ch, C, bb_pre, model_a, refs)
            PROBS[(d["subj"], window, kind)] = P
            record(task="blocked", window=window, model=kind, test_bacc=float(np.mean(accs)),
                   test_bacc_sd=float(np.std(accs)), min=(time.time() - t1) / 60, **base)

    CUR.clear()
    for window in ("imagined", "rest"):
        if all((d["subj"], window, k) in PROBS for k in ENSEMBLE):
            P = np.mean([PROBS[(d["subj"], window, k)] for k in ENSEMBLE], 0)
            accs = [balanced_accuracy_score(y[b], P[b].argmax(1)) for _, b in folds]
            record(task="blocked", window=window, model="ensemble", test_bacc=float(np.mean(accs)),
                   test_bacc_sd=float(np.std(accs)), **base)

    # link to v3: shuffled stratified folds, covariance models only ("ts-lr 5s" = the exact v3 setting)
    with guard(f"{d['subj']} shuffled"):
        skf = list(StratifiedKFold(CFG["folds"], shuffle=True, random_state=0).split(X, y))
        _, accs = run_model("ts-lr", d["X"], y, skf, ch, C, None, None, refs)
        record(task="shuffled", window="imagined", model="ts-lr 5s", test_bacc=float(np.mean(accs)), **base)
        for window in (("imagined", "rest") if rest_ok else ("imagined",)):
            W = X if window == "imagined" else XR
            for kind in ("ts-lr", "ts-lr-rc"):
                _, accs = run_model(kind, W, y, skf, ch, C, None, None, refs)
                record(task="shuffled", window=window, model=kind, test_bacc=float(np.mean(accs)), **base)

    # mechanism check: rest window i starts right after trial i-1's spoken word. Does it carry that previous word?
    with guard(f"{d['subj']} previous-word check"):
        yp, Wp = y[:-1], XR[1:]
        skf = StratifiedKFold(CFG["folds"], shuffle=True, random_state=0)
        accs = [balanced_accuracy_score(yp[b], ts_lr(Wp[a], yp[a], Wp[b]).argmax(1)) for a, b in skf.split(Wp, yp)]
        record(task="check", window="rest", model="ts-lr rest -> previous word", test_bacc=float(np.mean(accs)), **base)

    # zero-shot: the multi-subject model on a person it never saw, no labels from them
    with guard(f"{d['subj']} zero-shot"):
        m = calibrate(model_a, person_ref(X))   # X is 3 s, so one crop
        record(task="cross", window="imagined", model="msup-zeroshot",
               test_bacc=float(balanced_accuracy_score(y, predict(m, X, ch).argmax(1))), **base)

    fold_of = np.zeros(len(y), np.int64)
    for f, (_, b) in enumerate(folds):
        fold_of[b] = f
    np.savez(f"{OUT}/probs_{d['subj']}.npz", y=y, test_fold=fold_of,
             **{f"{w}|{k}": P for (s, w, k), P in PROBS.items() if s == d["subj"]})
    open(f"{OUT}/done_{d['subj']}.txt", "w").write(f"v4-large g{g}")


T_START = time.time()
GROUPS_RUN = [g for g in range(len(GROUPS)) if RUN_GROUPS == "all" or str(g) in RUN_GROUPS.split(",")]
MAX_PEOPLE = int(os.environ.get("EEG_MAX_PEOPLE", 10 ** 6))   # testing only: stop after this many people
print(f"Groups run here: {GROUPS_RUN}", flush=True)


def load_saved(name, names):
    """A file saved by an earlier run, if it was made with the same settings and pretraining people."""
    path = find_input(name)
    if path is None:
        return None, None
    z = torch.load(path, map_location=DEV, weights_only=False)
    return (z, path) if z.get("cfg") == CFG_KEY and z.get("corpus") == names else (None, None)


# people finished in earlier runs (this output folder, or outputs under INPUT): keep their scores, skip them
DONE = set()
for f in sorted(glob.glob(f"{OUT}/done_*.txt") + glob.glob(f"{INPUT}/**/done_*.txt", recursive=True)):
    subj = os.path.basename(f)[5:-4]
    if not open(f).read().strip().startswith("v4-large") or subj in DONE:
        continue
    DONE.add(subj)
    folder = os.path.dirname(f)
    rf = os.path.join(folder, "results.csv")
    if os.path.exists(rf):
        old = pd.read_csv(rf)
        RESULTS.extend(old[old.subject == subj].to_dict("records"))
    pf = os.path.join(folder, f"probs_{subj}.npz")
    if os.path.exists(pf):
        z = np.load(pf)
        for k in z.files:
            if "|" in k:
                PROBS[(subj, *k.split("|"))] = z[k]
        if os.path.abspath(folder) != os.path.abspath(OUT):
            subprocess.run(["cp", pf, OUT])
            subprocess.run(["cp", f, OUT])
if DONE:
    print(f"Already finished in earlier runs, skipped here: {sorted(DONE)}", flush=True)
    pd.DataFrame(RESULTS).to_csv(f"{OUT}/results.csv", index=False)

times, stopped = [], False
for g in GROUPS_RUN:
    grp = GROUPS[g]
    todo = [d for d in grp if d["subj"] not in DONE]
    if not todo or stopped:
        continue
    corpus = [d for d in DATA if all(d is not t for t in grp)]
    names = [d["subj"] for d in corpus]
    print(f"\ngroup {g}: test people {[d['subj'] for d in grp]}; JEPA pretrained on {names}", flush=True)

    saved, path = load_saved(f"jepa_full_g{g}.pt", names)
    if saved is not None:
        jepa_state = saved["state"]
        print(f"group {g}: reusing the pretrained JEPA from {path}", flush=True)
    else:
        t0 = time.time()
        jepa_state = pretrain(corpus, g)
        print(f"group {g}: pretraining on {len(corpus)} people done in {(time.time() - t0) / 60:.1f} min", flush=True)
    if path != f"{OUT}/jepa_full_g{g}.pt":   # keep a copy in this output, so it is complete on its own
        torch.save(dict(cfg=CFG_KEY, corpus=names, state=jepa_state), f"{OUT}/jepa_full_g{g}.pt")
    bb_pre = {k[4:]: v for k, v in jepa_state.items() if k.startswith("ctx.")}
    torch.save(bb_pre, f"{OUT}/jepa_backbone_g{g}.pt")

    saved, path = load_saved(f"msup_g{g}.pt", names)
    if saved is not None:
        model_a = new_classifier(bb_pre, cov=True, n_subj=len(corpus), C=corpus[0]["X"].shape[1])
        model_a.load_state_dict(saved["state"])
        model_a.refs = torch.stack([person_ref(d["X"]) for d in corpus])
        print(f"group {g}: reusing the multi-subject model from {path}", flush=True)
    else:
        model_a = multi_subject(bb_pre, corpus, g)
    if path != f"{OUT}/msup_g{g}.pt":
        torch.save(dict(cfg=CFG_KEY, corpus=names, state=model_a.state_dict()), f"{OUT}/msup_g{g}.pt")

    for d in todo:
        used, need = (time.time() - T_SESSION) / 3600, (max(times) if times else FIRST_PERSON_H)
        if used + need > BUDGET_H or len(times) >= MAX_PEOPLE:
            print(f"Stopping: {used:.1f} h used (budget {BUDGET_H} h) or the people limit was reached.", flush=True)
            stopped = True
            break
        t1 = time.time()
        with guard(f"person {d['subj']}"):
            run_person(d, g, bb_pre, model_a)
            DONE.add(d["subj"])
        times.append((time.time() - t1) / 3600)
        print(f"  {d['subj']} done in {60 * times[-1]:.0f} min, total {(time.time() - T_START) / 60:.0f} min", flush=True)
    del jepa_state, bb_pre, model_a
    if DEV == "cuda":
        torch.cuda.empty_cache()

LEFT = [d["subj"] for g in GROUPS_RUN for d in GROUPS[g] if d["subj"] not in DONE]
if LEFT:
    print(f"\nNOT FINISHED. Still to run: {LEFT}. Run again (same output folder, or with this output under INPUT): "
          f"it continues from here.", flush=True)
else:
    print(f"\nCOMPLETE: all people in groups {GROUPS_RUN} done.", flush=True)

# %% [markdown]
# ## 6. Results
# - **Imagined table:** blocked-fold balanced accuracy, people × models.
# - **Rest table:** the same models and folds on the rest window before each trial (the null).
# - **Headline:** imagined minus rest, per person, with a Wilcoxon test over people. A model shows imagined-speech information only if this difference is clearly above 0.
# - **Step-by-step gains** on the imagined window.
# - **Shuffled folds** (ts-lr only), to compare with v3.

# %%
res = pd.DataFrame(RESULTS)
print(f"Results for {res.subject.nunique()} people (groups run here: {GROUPS_RUN}, plus any resumed people).")
blk = res[res.task == "blocked"]


def table(window, models):
    t = blk[blk.window == window].pivot_table(index="subject", columns="model", values="test_bacc")
    t = t[[m for m in models if m in t]]
    t.loc["MEAN"] = t.mean()
    return t


def paired(a, b):
    diff = (b - a).dropna()
    try:
        p = float(wilcoxon(diff).pvalue) if (diff != 0).sum() >= 5 else float("nan")
    except ValueError:
        p = float("nan")
    return diff, p


imag = table("imagined", IMAG_MODELS + ["ensemble"])
rest = table("rest", NULL_MODELS + ["ensemble"])
imag.to_csv(f"{OUT}/imagined_table.csv"); rest.to_csv(f"{OUT}/rest_table.csv")
print("Imagined window, blocked folds, balanced accuracy % (chance 9.1):")
print((100 * imag).round(1).to_string())
print("\nRest window before each trial (null), same models and folds:")
print((100 * rest).round(1).to_string())

rows = []
for m in NULL_MODELS + ["ensemble"]:
    if m in imag and m in rest:
        diff, p = paired(rest[m].drop("MEAN"), imag[m].drop("MEAN"))
        rows.append(dict(model=m, imagined=round(100 * imag.loc["MEAN", m], 1), rest=round(100 * rest.loc["MEAN", m], 1),
                         imagined_minus_rest=round(100 * diff.mean(), 1), people_above=int((diff > 0).sum()),
                         people=len(diff), wilcoxon_p=round(p, 4),
                         verdict="above the leak" if p < 0.05 and diff.mean() > 0 else "not separable from the leak"))
head = pd.DataFrame(rows)
head.to_csv(f"{OUT}/headline.csv", index=False)
print("\nHEADLINE: imagined minus rest (percentage points, paired over people):")
print(head.to_string(index=False))

PAIRS = [("eegnet", "ts-lr"), ("ts-lr", "ts-lr-rc"), ("scratch", "jepa"), ("jepa", "jepa-cov"),
         ("jepa-cov", "jepa-cov-rc"), ("jepa-cov", "msup"), ("ts-lr", "jepa-cov"), ("jepa-cov", "ensemble")]
rows = []
wp = imag.drop(index="MEAN")
for a, b in PAIRS:
    if a in wp and b in wp:
        diff, p = paired(wp[a], wp[b])
        rows.append(dict(base=a, new=b, gain_points=round(100 * diff.mean(), 2), wins=int((diff > 0).sum()),
                         losses=int((diff < 0).sum()), people=len(diff), wilcoxon_p=round(p, 4)))
pair_df = pd.DataFrame(rows)
pair_df.to_csv(f"{OUT}/paired.csv", index=False)
print("\nStep-by-step gains on the imagined window (blocked folds):")
print(pair_df.to_string(index=False))

sh = res[res.task == "shuffled"]
if len(sh):
    print("\nShuffled folds (v3 protocol), mean % over people:")
    print((100 * sh.pivot_table(index="model", columns="window", values="test_bacc")).round(1).to_string())
cr = res[res.task == "cross"]
if len(cr):
    print(f"\nZero-shot multi-subject model: {100 * cr.test_bacc.mean():.1f}% (chance 9.1%)")
ck = res[res.task == "check"]
if len(ck):
    print(f"\nRest window -> previous trial's word (shuffled folds): {100 * ck.test_bacc.mean():.1f}% (chance 9.1%)")
print("\nTrial order (from section 1):")
print(ORDER[["subject", "repeat_next", "mean_run", "max_run", "class_x_fifth_chi2_p",
             "lag1_guess", "lag1_guess_if_random", "lag1_p"]].to_string(index=False))
print(f"\nTotal time {(time.time() - T_START) / 60:.0f} min")
