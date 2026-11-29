# %% [markdown]
# # EEG-JEPA v2: imagined speech decoding (Kara One, FEIS, BCI 2020)
#
# Pipeline:
# 1. Load and preprocess the datasets onto a common format: 0.5-45 Hz band-pass, 128 Hz, robust z-score per channel.
#    - **Kara One** is downloaded from the University of Toronto (needs Internet on).
#    - **FEIS** and **BCI 2020** come from attached Kaggle inputs.
# 2. Fix the subject splits *before* pretraining. Held-out subjects never enter JEPA pretraining.
# 3. **JEPA pretraining** on unlabelled EEG: every segment of the training subjects, plus BCI 2020 train and test epochs.
# 4. Fine-tuning and evaluation, scored with balanced accuracy:
#    - **Cross-subject:** train on some subjects, test on unseen ones (Kara One, FEIS).
#    - **Within-subject:** 5-fold CV on the held-out subjects (Kara One, FEIS).
#    - **BCI 2020:** pooled train → validation split, comparable to CBraMod and EEG-JEPA.
#
#    The cross-subject task compares all of these models. Within-subject runs EEGNet, the scratch transformer and JEPA + attention.
#    BCI 2020 runs EEGNet, the scratch transformer and JEPA + attention.
#
#    | Model | Role |
#    |---|---|
#    | EEGNet | Baseline from scratch |
#    | Same transformer, random init | Isolates what pretraining adds |
#    | JEPA + attentive-pooling head | Main model |
#    | JEPA + GRU head | Ablation |
#    | JEPA + mean-pool head | Ablation |
#    | JEPA on shuffled labels | Control; should sit at chance |
#    | 3-seed JEPA ensemble | Accuracy from averaging seeds |
#
# Results are written to `/kaggle/working/results.csv`.

# %%
import contextlib, copy, glob, math, os, random, subprocess, time, traceback, warnings
import numpy as np, pandas as pd, scipy.io as sio, h5py
from scipy.signal import butter, sosfiltfilt, resample_poly
from sklearn.metrics import balanced_accuracy_score
import torch, torch.nn as nn, torch.nn.functional as F

warnings.filterwarnings("ignore")
SMOKE = os.environ.get("EEG_SMOKE") == "1"   # tiny synthetic run to test the code paths on CPU
QUICK = False  # first Kaggle run: real data, short training, to catch crashes. Set False for the full run (~3-4 h).
FS = 128                 # common sample rate
WIN = 3 * FS             # model input: 3 s windows (384 samples)
PATCH = 32               # 0.25 s per token
BAND = (0.5, 45.0)
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "./work"
CACHE = f"{OUT}/cache"
os.makedirs(CACHE, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEV == "cuda"

MODEL_SIZE = "large"   # "base" (~0.9M params) or "large" (~6.5M); base was more stable on ~1-3k labelled trials
ONLY_JEPA = MODEL_SIZE == "large"   # large run trains only the JEPA model
SIZES = {"base": dict(dim=128, depth=4, heads=4, pretrain_lr=5e-4, ema=0.996),
         "large": dict(dim=256, depth=8, heads=8, pretrain_lr=2e-4, ema=0.998)}  # large slid towards collapse at 5e-4 / 0.996

CFG = dict(
    **SIZES[MODEL_SIZE], pred_dim=128, pred_depth=3,
    pretrain_steps=20 if SMOKE else 15000, pretrain_bs=8 if SMOKE else 64,
    ft_epochs=2 if SMOKE else 40, lp_epochs=1 if SMOKE else 5, ft_bs=8 if SMOKE else 32,
    ft_lr_scratch=5e-4, ft_lr_pre=2e-4,   # backbone learning rates (heads use 1e-3)
    seeds=[0, 1] if SMOKE else [0, 1, 2], folds=2 if SMOKE else 5,
)
if QUICK and not SMOKE:
    CFG.update(pretrain_steps=300, ft_epochs=3, lp_epochs=1, seeds=[0], folds=2)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


seed_all(0)
print(DEV, torch.__version__, "SMOKE" if SMOKE else "", MODEL_SIZE, CFG)

# %% [markdown]
# ## 1. Data loading and preprocessing
# Each subject becomes a dict with:
# - `ch`: channel names
# - `cont`: continuous signal (C × N), for pretraining
# - `X`: labelled trials (n × C × L, L ≥ 3 s)
# - `y`: integer labels

# %%
def bandpass_resample(x, fs_in):
    """x: (C, N) at fs_in -> band-passed, resampled to FS, float32."""
    sos = butter(4, BAND, btype="band", fs=fs_in, output="sos")
    g = math.gcd(int(fs_in), FS)
    out = []
    for i in range(0, x.shape[0], 8):  # 8 channels at a time keeps float64 memory small for long recordings
        xi = sosfiltfilt(sos, np.asarray(x[i:i + 8], np.float64), axis=-1)
        out.append(resample_poly(xi, FS // g, int(fs_in) // g, axis=-1).astype(np.float32))
    return np.concatenate(out)


def robust_stats(x):
    """Per-channel median and robust scale over the last axes of x (C, ...)."""
    flat = x.reshape(x.shape[0], -1)
    med = np.median(flat, axis=1)
    q75, q25 = np.percentile(flat, [75, 25], axis=1)
    return med, np.maximum((q75 - q25) / 1.349, 1e-6)


def normalize(x, med, scale):
    """x is continuous (C, N) or trials (n, C, L); med/scale are per channel."""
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


# ---------------- Kara One (Zhao & Rudzicz 2015), 62 ch @ 1000 Hz ----------------
KO_URL = "https://www.cs.toronto.edu/~complingweb/data/karaOne"
KO_SUBJ = ["MM05", "MM08", "MM09", "MM10", "MM11", "MM12", "MM14", "MM15",
           "MM16", "MM18", "MM19", "MM20", "MM21", "P02"]
KO_CLASSES = ["/diy/", "/iy/", "/m/", "/n/", "/piy/", "/tiy/", "/uw/", "gnaw", "knew", "pat", "pot"]


def load_karaone_subject(s):
    cache = f"{CACHE}/karaone_{s}.npz"
    attached = glob.glob(f"/kaggle/input/**/cache/karaone_{s}.npz", recursive=True)  # cache from an earlier run's output
    if attached:
        cache = attached[0]
    if not os.path.exists(cache):
        tmp = f"/tmp/ko/{s}"
        os.makedirs(tmp, exist_ok=True)
        arc = f"/tmp/ko/{s}.tar.bz2"
        fetch(f"{KO_URL}/{s}.tar.bz2", arc)
        subprocess.run(["tar", "-xjf", arc, "-C", tmp, "--wildcards",
                        "*.set", "*.fdt", "*epoch_inds.mat", "*labels.txt"], check=True)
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
        think = [np.asarray(v).ravel().astype(np.int64) for v in ep["thinking_inds"].ravel()]
        labels = [l.strip() for l in open(glob.glob(f"{tmp}/**/labels.txt", recursive=True)[0]) if l.strip()]
        assert len(think) == len(labels), (s, len(think), len(labels))
        L = 5 * FS
        X, y = [], []
        for (a, _), lab in zip(think, labels):
            i0 = int(round((a - 1) * FS / float(E.srate)))
            seg = x[:, i0:i0 + L]
            if seg.shape[1] == L:
                X.append(seg); y.append(KO_CLASSES.index(lab))
        np.savez(cache, ch=np.array(ch), cont=normalize(x, med, sc),
                 X=normalize(np.stack(X), med, sc), y=np.array(y))
        subprocess.run(["rm", "-rf", tmp])
    z = np.load(cache)
    return dict(ds="karaone", subj=s, ch=list(z["ch"]), cont=z["cont"], X=z["X"], y=z["y"])


# ---------------- FEIS (Wellington & Clayton 2019), 14 ch Emotiv @ 256 Hz ----------------
FEIS_CLASSES = ["f", "fleece", "goose", "k", "m", "n", "ng", "p", "s", "sh", "t", "thought", "trap", "v", "z", "zh"]


def load_feis_subject(sdir):
    s = os.path.basename(sdir)
    cache = f"{CACHE}/feis_{s}.npz"
    if not os.path.exists(cache):
        think = pd.read_csv(f"{sdir}/thinking.csv")
        ch = [c for c in think.columns if c not in ("Time:256Hz", "Epoch", "Label", "Stage", "Flag")]
        # continuous session (all stages) for pretraining; trials are cut from it after filtering
        if os.path.exists(f"{sdir}/full_eeg.csv"):
            cont_df = pd.read_csv(f"{sdir}/full_eeg.csv", usecols=["Time:256Hz"] + ch)
        else:
            cont_df = pd.concat([pd.read_csv(p, usecols=["Time:256Hz"] + ch) for p in glob.glob(f"{sdir}/*.csv")])
        cont_df = cont_df.drop_duplicates("Time:256Hz").sort_values("Time:256Hz")
        times = cont_df["Time:256Hz"].to_numpy()
        cont = bandpass_resample(cont_df[ch].to_numpy().T, 256)
        med, sc = robust_stats(cont)
        L = 5 * FS
        X, y = [], []
        for _, g in think.groupby("Epoch", sort=True):
            i0 = int(np.searchsorted(times, g["Time:256Hz"].iloc[0])) * FS // 256
            if i0 + L <= cont.shape[1]:
                X.append(cont[:, i0:i0 + L])
                y.append(FEIS_CLASSES.index(g["Label"].iloc[0]))
        np.savez(cache, ch=np.array([c.upper() for c in ch]), cont=normalize(cont, med, sc),
                 X=normalize(np.stack(X), med, sc), y=np.array(y))
    z = np.load(cache)
    return dict(ds="feis", subj=s, ch=list(z["ch"]), cont=z["cont"], X=z["X"], y=z["y"])


# ---------------- BCI Competition 2020 Track 3, 64 ch @ 256 Hz, 5 phrases ----------------
def read_bci_mat(path):
    """Returns x (n, 64, 795), channel names, labels (or None) and fs.
    Training/Validation files are MATLAB v5 with y one-hot (5, n); the Test files are v7.3 (HDF5) without labels."""
    try:
        m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
        e = m[[k for k in m if k.startswith("epo")][0]]
        x = np.asarray(e.x, np.float32).transpose(2, 1, 0)   # (795, 64, n) -> (n, 64, 795)
        y = np.asarray(e.y).argmax(0) if hasattr(e, "y") and np.ndim(e.y) == 2 else None
        return x, [str(c).upper() for c in e.clab], y, float(e.fs)
    except NotImplementedError:
        f = h5py.File(path, "r")
        g = f[[k for k in f.keys() if k.startswith("epo")][0]]
        x = np.asarray(g["x"], np.float32)                  # h5py already gives (n, 64, 795)
        ch = ["".join(map(chr, f[r][()].ravel())).upper() for r in g["clab"][()].ravel()]
        return x, ch, None, float(np.asarray(g["fs"]).ravel()[0])


def find_bci_folders():
    """{"train"/"val"/"test": folder}, found by the Data_Sample01.mat files, whatever the mirror calls the folders."""
    folders = {}
    for p in glob.glob("/kaggle/input/**/Data_Sample01.mat", recursive=True):
        d = os.path.dirname(p); name = os.path.basename(d).lower()
        split = "train" if "train" in name else "val" if "valid" in name else "test" if "test" in name else None
        if split and split not in folders:
            folders[split] = d
    return folders


def load_bci_subject(i, folders):
    cache = f"{CACHE}/bci_{i:02d}.npz"
    if not os.path.exists(cache):
        out = {}
        for split, folder in folders.items():
            p = f"{folder}/Data_Sample{i:02d}.mat"
            if not os.path.exists(p):
                continue
            x, ch, y, fs = read_bci_mat(p)
            out[split] = (np.stack([bandpass_resample(e, fs) for e in x]), y)
        med, sc = robust_stats(out["train"][0].transpose(1, 0, 2))
        arrs = {"ch": np.array(ch)}
        for split, (x, y) in out.items():
            arrs[f"X_{split}"] = normalize(x, med, sc)
            if y is not None:
                arrs[f"y_{split}"] = y
        np.savez(cache, **arrs)
    z = dict(np.load(cache))
    return dict(ds="bci2020", subj=f"{i:02d}", ch=list(z.pop("ch")), **z)


# ---------------- synthetic stand-in for SMOKE runs ----------------
def fake_subject(ds, s, C, n_cls, n_trials, L, rng):
    ch = [f"{ds[:2].upper()}{k}" for k in range(C - 3)] + ["FZ", "CZ", "PZ"]
    y = rng.integers(0, n_cls, n_trials)
    X = rng.standard_normal((n_trials, C, L)).astype(np.float16)
    t = np.arange(L) / FS                                     # learnable signal: class-specific rhythm on channel 0
    X[:, 0, :] += np.sin(2 * np.pi * (4 + 2 * y[:, None]) * t).astype(np.float16)
    return dict(ds=ds, subj=s, ch=ch, cont=rng.standard_normal((C, 40 * FS)).astype(np.float16), X=X, y=y)


# %%
t0 = time.time()
DATA = {"karaone": [], "feis": [], "bci2020": []}
if SMOKE:
    rng = np.random.default_rng(0)
    DATA["karaone"] = [fake_subject("karaone", f"K{i}", 12, 11, 44, 5 * FS, rng) for i in range(6)]
    DATA["feis"] = [fake_subject("feis", f"F{i}", 6, 16, 48, 5 * FS, rng) for i in range(7)]
    for i in range(3):
        b = fake_subject("bci2020", f"{i:02d}", 10, 5, 30, 397, rng)
        DATA["bci2020"].append(dict(ds="bci2020", subj=b["subj"], ch=b["ch"], X_train=b["X"], y_train=b["y"],
                                    X_val=b["X"][:10], y_val=b["y"][:10], X_test=b["X"][:5]))
else:
    for s in KO_SUBJ:
        try:
            DATA["karaone"].append(load_karaone_subject(s))
            print(f"Kara One {s}: {DATA['karaone'][-1]['X'].shape}  [{time.time() - t0:.0f}s]", flush=True)
        except Exception as e:  # no Internet, or a bad archive
            print(f"Kara One {s} skipped: {e!r}", flush=True)
    print("attached inputs:", sorted(os.listdir("/kaggle/input")) if os.path.isdir("/kaggle/input") else "none")
    # FEIS: any folder named 01..21 holding thinking.csv (English subjects only, skips chinese-1/2)
    feis_dirs = {}
    for p in sorted(glob.glob("/kaggle/input/**/thinking.csv", recursive=True)):
        sdir = os.path.dirname(p)
        if os.path.basename(sdir).isdigit():
            feis_dirs.setdefault(os.path.basename(sdir), sdir)   # first copy wins if the mirror has duplicates
    for s, sdir in sorted(feis_dirs.items()):
        try:
            DATA["feis"].append(load_feis_subject(sdir))
            print(f"FEIS {s}: {DATA['feis'][-1]['X'].shape}  [{time.time() - t0:.0f}s]", flush=True)
        except Exception as e:
            print(f"FEIS {s} skipped: {e!r}", flush=True)
    folders = find_bci_folders()
    print("BCI 2020 folders:", folders)
    if "train" in folders:
        for i in range(1, 16):
            try:
                DATA["bci2020"].append(load_bci_subject(i, folders))
            except Exception as e:
                print(f"BCI 2020 subject {i} skipped: {e!r}", flush=True)
        print(f"BCI 2020: {len(DATA['bci2020'])} subjects  [{time.time() - t0:.0f}s]")
    for k in ("feis", "bci2020"):
        if not DATA[k]:
            print(f"WARNING: {k} not found under /kaggle/input. Attach it with 'Add Input' and rerun.", flush=True)
for k, v in DATA.items():
    print(k, len(v), "subjects")
    for d in v:  # every subject should have (near-)equal trials per class
        for key in [k_ for k_ in d if k_ == "y" or k_.startswith("y_")]:
            counts = np.bincount(d[key])
            print(f"   {d['subj']} {key}: {counts.tolist()}")
            assert SMOKE or counts.min() > 0 and counts.max() <= 2 * counts.min(), f"unbalanced labels in {k} {d['subj']} {key}"
if not SMOKE and len(DATA["karaone"]) < 7:  # too few subjects for a train/val/test split
    print(f"Kara One: only {len(DATA['karaone'])} subjects loaded, dataset skipped")
    DATA["karaone"] = []

# %% [markdown]
# ## 2. Fixed subject splits
# These are chosen before pretraining. Test subjects are never seen by JEPA, not even unlabelled.

# %%
def split_subjects(subjs, n_test, n_val, seed=0):
    r = np.random.default_rng(seed).permutation(len(subjs))
    return ([subjs[i] for i in r[n_test + n_val:]], [subjs[i] for i in r[n_test:n_test + n_val]],
            [subjs[i] for i in r[:n_test]])


SPLITS = {}
if DATA["karaone"]:
    SPLITS["karaone"] = split_subjects(DATA["karaone"], n_test=4 if not SMOKE else 2, n_val=2 if not SMOKE else 1)
if DATA["feis"]:
    SPLITS["feis"] = split_subjects(DATA["feis"], n_test=5 if not SMOKE else 2, n_val=2 if not SMOKE else 1)
for k, (tr, va, te) in SPLITS.items():
    print(k, "train", [d["subj"] for d in tr], "val", [d["subj"] for d in va], "test", [d["subj"] for d in te])

CH_VOCAB = sorted({c for v in DATA.values() for d in v for c in d["ch"]})
CH_ID = {c: i for i, c in enumerate(CH_VOCAB)}


def ch_index(d):
    return torch.tensor([CH_ID[c] for c in d["ch"]], device=DEV)

# %% [markdown]
# ## 3. Model
# Each token is one channel × 0.25 s.
# - **Stem:** a shared temporal conv encodes each channel's patch (the conv stem).
# - **Embeddings:** each token gets a learned electrode embedding (by channel name, shared across datasets) plus a time embedding.
# - **Encoder:** a pre-norm transformer.
#
# **JEPA:** the context encoder sees the unmasked tokens. The predictor regresses the EMA target encoder's (layer-normed) embeddings of the masked tokens. The mask covers both time blocks and whole channels.

# %%
class Tokenizer(nn.Module):
    def __init__(self, dim, n_vocab, max_patches=64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, 15, padding=7), nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv1d(32, dim, PATCH, stride=PATCH))
        self.ch_emb = nn.Embedding(n_vocab, dim)
        nn.init.normal_(self.ch_emb.weight, std=0.02)   # default N(0,1) would drown the signal tokens (std ~0.4)
        self.t_emb = nn.Parameter(torch.randn(1, 1, max_patches, dim) * 0.02)

    def forward(self, x, ch):                       # x (B, C, L)
        B, C, L = x.shape
        z = self.stem(x.reshape(B * C, 1, L))       # (B*C, D, P)
        P = z.shape[-1]
        z = z.transpose(1, 2).reshape(B, C, P, -1)
        z = z + self.ch_emb(ch)[None, :, None] + self.t_emb[:, :, :P]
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

    def forward(self, x, ch, keep=None):            # keep: flat bool mask of tokens to encode
        z, cp = self.tok(x, ch)
        if keep is not None:
            z = z[:, keep]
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
            self.tgt.eval()                         # targets without dropout noise
            tgt, _ = self.tgt(x, ch)
            tgt = F.layer_norm(tgt[:, m].float(), (tgt.shape[-1],))
        pos = (self.p_ch(ch)[:, None] + self.p_t[0, None, :P]).reshape(C * P, -1)
        B = x.shape[0]
        h_ctx = self.p_in(ctx) + pos[~m]
        h_m = self.mask_tok.expand(B, int(m.sum()), -1) + pos[m]
        h = self.pred(torch.cat([h_ctx, h_m], 1))[:, h_ctx.shape[1]:]
        pred = self.p_out(h).float()
        return F.smooth_l1_loss(pred, tgt), tgt.std(0).mean()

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


class Classifier(nn.Module):
    """Backbone + head: 'attn' (attentive pooling), 'gru' (BiGRU over time), or 'mean'."""
    def __init__(self, backbone, n_cls, dim, head="attn"):
        super().__init__()
        self.bb, self.head = backbone, head
        if head == "attn":
            self.q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
            self.attn = nn.MultiheadAttention(dim, 4, batch_first=True)
        elif head == "gru":
            self.gru = nn.GRU(dim, dim // 2, batch_first=True, bidirectional=True)
        self.norm, self.drop, self.fc = nn.LayerNorm(dim), nn.Dropout(0.3), nn.Linear(dim, n_cls)

    def forward(self, x, ch):
        z, (C, P) = self.bb(x, ch)
        B = z.shape[0]
        if self.head == "attn":
            h = self.attn(self.q.expand(B, -1, -1), z, z, need_weights=False)[0][:, 0]
        elif self.head == "gru":
            h = self.gru(z.reshape(B, C, P, -1).mean(1))[0].mean(1)
        else:
            h = z.mean(1)
        return self.fc(self.drop(self.norm(h)))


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

    def forward(self, x, ch=None):
        return self.fc(self.f(x[:, None]))

# %% [markdown]
# ## 4. JEPA pretraining (unlabelled)
# The pretraining corpus is:
# - Kara One and FEIS: the continuous recordings of the train and val subjects (every segment)
# - BCI 2020: train and test epochs
#
# The BCI 2020 validation epochs are held out because they are the BCI evaluation set.

# %%
def pretrain_sources():
    src = []
    for ds in ("karaone", "feis"):
        if ds in SPLITS:
            tr, va, _ = SPLITS[ds]
            src += [(d, d["cont"][None]) for d in tr + va]
    for d in DATA["bci2020"]:
        arrs = [d[k] for k in ("X_train", "X_test") if k in d]
        src.append((d, np.concatenate(arrs)))
    return src


def random_windows(arr, n, rng):
    """arr (k, C, L): n random WIN-length crops from random rows."""
    rows = rng.integers(0, arr.shape[0], n)
    starts = rng.integers(0, arr.shape[2] - WIN + 1, n)
    return np.stack([arr[r, :, s:s + WIN] for r, s in zip(rows, starts)])


def pretrain():
    rng = np.random.default_rng(0)
    src = pretrain_sources()
    by_ds = {}
    for d, arr in src:
        by_ds.setdefault(d["ds"], []).append((d, arr))
    names = list(by_ds)
    w = np.array([{"karaone": 0.4, "feis": 0.4, "bci2020": 0.2}[n] for n in names]); w /= w.sum()
    model = JEPA(len(CH_VOCAB), **CFG).to(DEV)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=CFG["pretrain_lr"],
                            weight_decay=0.05, betas=(0.9, 0.95))
    steps, warm = CFG["pretrain_steps"], max(1, CFG["pretrain_steps"] // 15)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler(enabled=AMP)
    log, t0 = [], time.time()
    for step in range(steps):
        ds = names[rng.choice(len(names), p=w)]
        d, arr = by_ds[ds][rng.integers(len(by_ds[ds]))]
        x = torch.tensor(random_windows(arr, CFG["pretrain_bs"], rng), dtype=torch.float32, device=DEV)
        x = x * torch.empty(x.shape[0], 1, 1, device=DEV).uniform_(0.8, 1.2)
        C, P = x.shape[1], WIN // PATCH
        with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
            loss, tstd = model(x, ch_index(d), sample_mask(C, P, rng))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        model.ema(CFG["ema"] + (1 - CFG["ema"]) * step / steps)
        if step % max(1, steps // 30) == 0 or step == steps - 1:
            log.append(dict(step=step, ds=ds, loss=loss.item(), target_std=tstd.item(), sec=time.time() - t0))
            print(log[-1], flush=True)
    pd.DataFrame(log).to_csv(f"{OUT}/pretrain_log.csv", index=False)
    torch.save(model.ctx.state_dict(), f"{OUT}/jepa_backbone.pt")
    # collapse check: if target_std falls towards 0 the embeddings have collapsed
    return model.ctx


t0 = time.time()
PRETRAINED = pretrain()
print(f"pretraining done in {(time.time() - t0) / 60:.1f} min")

# %% [markdown]
# ## 5. Fine-tuning
# Fine-tuning has two phases:
# 1. Linear probe: the encoder is frozen and only the head is trained.
# 2. Full fine-tuning: the encoder is unfrozen at a lower learning rate.
#
# Training augmentations:
# - random 3 s crop from the trial
# - amplitude scaling
# - Gaussian noise
# - channel dropout
#
# For evaluation, predictions are averaged over three crops (start, middle, end). The checkpoint with the best validation balanced accuracy is kept.

# %%
def crops(X, starts):
    return np.stack([X[:, :, s:s + WIN] for s in starts], 0)    # (k, n, C, WIN)


def augment(x):
    B, C, _ = x.shape
    x = x * torch.empty(B, 1, 1, device=DEV).uniform_(0.8, 1.2)
    x = x + 0.05 * torch.randn_like(x)
    keep = (torch.rand(B, C, 1, device=DEV) > 0.1).float()
    return x * keep


@torch.no_grad()
def predict(model, X, ch, bs=64):
    model.eval()
    L = X.shape[-1]
    starts = sorted({0, (L - WIN) // 2, L - WIN})
    out = 0
    for xs in crops(X, starts):
        logits = []
        for i in range(0, len(xs), bs):
            xb = torch.tensor(xs[i:i + bs], dtype=torch.float32, device=DEV)
            with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
                logits.append(model(xb, ch).float().softmax(-1).cpu())
        out = out + torch.cat(logits)
    return (out / len(starts)).numpy()


def fit(model, Xtr, ytr, Xva, yva, ch, is_tf, seed):
    """Train with early stopping on validation balanced accuracy; returns the best model.
    The linear-probe phase only applies to pretrained backbones (a frozen random backbone would bias the scratch baseline)."""
    seed_all(seed)
    rng = np.random.default_rng(seed)
    E, LP = CFG["ft_epochs"], (CFG["lp_epochs"] if getattr(model, "pretrained", False) else 0)
    best, best_state = -1, None
    for phase, n_ep in (("lp", LP), ("ft", E - LP)):
        if n_ep <= 0:
            continue
        if is_tf:
            for p in model.bb.parameters():
                p.requires_grad = phase == "ft"
            groups = [{"params": [p for n, p in model.named_parameters() if not n.startswith("bb.")], "lr": 1e-3}]
            if phase == "ft":
                lr_bb = CFG["ft_lr_pre"] if getattr(model, "pretrained", False) else CFG["ft_lr_scratch"]
                groups.append({"params": model.bb.parameters(), "lr": lr_bb})
        else:
            groups = [{"params": model.parameters(), "lr": 1e-3}]
        opt = torch.optim.AdamW(groups, weight_decay=0.05)
        warm = max(1, n_ep // 10)                     # short linear warmup, then cosine (stepped per epoch)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda e: min(1.0, (e + 1) / warm) * 0.5 * (1 + math.cos(math.pi * e / n_ep)))
        scaler = torch.amp.GradScaler(enabled=AMP)
        for ep in range(n_ep):
            model.train()
            perm = rng.permutation(len(Xtr))
            for i in range(0, len(perm), CFG["ft_bs"]):
                idx = perm[i:i + CFG["ft_bs"]]
                s = rng.integers(0, Xtr.shape[-1] - WIN + 1, len(idx))
                xb = torch.tensor(np.stack([Xtr[j, :, a:a + WIN] for j, a in zip(idx, s)]), dtype=torch.float32, device=DEV)
                yb = torch.tensor(ytr[idx], device=DEV)
                with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
                    loss = F.cross_entropy(model(augment(xb), ch).float(), yb, label_smoothing=0.1)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update()
            sched.step()
            acc = balanced_accuracy_score(yva, predict(model, Xva, ch).argmax(1))
            if acc > best:
                best, best_state = acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best


def make_model(kind, C, n_cls):
    if kind == "eegnet":
        return EEGNet(C, n_cls).to(DEV), False
    bb = Backbone(CFG["dim"], CFG["depth"], CFG["heads"], len(CH_VOCAB))
    if kind.startswith("jepa"):
        bb.load_state_dict(PRETRAINED.state_dict())
    head = kind.split("-")[1] if "-" in kind else "attn"
    clf = Classifier(bb, n_cls, CFG["dim"], head).to(DEV)
    clf.pretrained = kind.startswith("jepa")
    return clf, True


RESULTS = []


def record(**r):
    RESULTS.append(r)
    print(r, flush=True)
    pd.DataFrame(RESULTS).to_csv(f"{OUT}/results.csv", index=False)


@contextlib.contextmanager
def guard(name):
    """One failed experiment prints its error and the run moves on, so a late crash never loses earlier results."""
    try:
        yield
    except Exception:
        print(f"FAILED: {name}", flush=True)
        traceback.print_exc()
        torch.cuda.empty_cache()


def stack(subjs):
    return np.concatenate([d["X"] for d in subjs]), np.concatenate([d["y"] for d in subjs])

# %% [markdown]
# ## 6. Cross-subject: train on the training subjects, test on unseen subjects

# %%
N_CLS = {"karaone": len(KO_CLASSES), "feis": len(FEIS_CLASSES), "bci2020": 5}
# kind -> seeds (main models get all seeds; ablations one)
CROSS_RUNS = {"eegnet": CFG["seeds"], "scratch-attn": CFG["seeds"][:1], "jepa-attn": CFG["seeds"],
              "jepa-gru": CFG["seeds"][:1], "jepa-mean": CFG["seeds"][:1], "jepa-attn-shuffled": CFG["seeds"][:1]}
WITHIN_RUNS, BCI_RUNS = ("eegnet", "scratch-attn", "jepa-attn"), ("eegnet", "scratch-attn", "jepa-attn")
if ONLY_JEPA:  # baselines and head ablations come from the base run
    CROSS_RUNS = {"jepa-attn": CFG["seeds"], "jepa-attn-shuffled": CFG["seeds"][:1]}
    WITHIN_RUNS, BCI_RUNS = ("scratch-attn", "jepa-attn"), ("jepa-attn",)

for ds, (tr, va, te) in SPLITS.items():
    Xtr, ytr = stack(tr); Xva, yva = stack(va); Xte, yte = stack(te)
    ch, C = ch_index(tr[0]), Xtr.shape[1]
    probs = {}
    for kind, seeds in CROSS_RUNS.items():
        for seed in seeds:
            with guard(f"cross-subject {ds} {kind} seed {seed}"):
                t0 = time.time()
                y_fit = np.random.default_rng(seed).permutation(ytr) if kind.endswith("shuffled") else ytr
                model, is_tf = make_model(kind.replace("-shuffled", ""), C, N_CLS[ds])
                model, val_acc = fit(model, Xtr, y_fit, Xva, yva, ch, is_tf, seed)
                p = predict(model, Xte, ch)
                probs.setdefault(kind, []).append(p)
                record(task="cross-subject", ds=ds, model=kind, seed=seed, val_bacc=val_acc,
                       test_bacc=balanced_accuracy_score(yte, p.argmax(1)), chance=1 / N_CLS[ds],
                       min=(time.time() - t0) / 60)
    for kind in ("eegnet", "jepa-attn"):
        if len(probs.get(kind, [])) > 1:
            record(task="cross-subject", ds=ds, model=f"{kind}-ensemble{len(probs[kind])}", seed=-1,
                   test_bacc=balanced_accuracy_score(yte, np.mean(probs[kind], 0).argmax(1)), chance=1 / N_CLS[ds])

# %% [markdown]
# ## 7. Within-subject on the held-out subjects: stratified k-fold CV
# JEPA never saw these subjects during pretraining.

# %%
from sklearn.model_selection import StratifiedKFold, train_test_split

for ds, (_, _, te) in SPLITS.items():
    for d in te:
        X, y, ch = d["X"], d["y"], ch_index(d)
        for kind in WITHIN_RUNS:
            with guard(f"within-subject {ds} {d['subj']} {kind}"):
                accs = []
                for f, (a, b) in enumerate(StratifiedKFold(CFG["folds"], shuffle=True, random_state=0).split(X, y)):
                    n_va = max(N_CLS[ds], round(0.15 * len(a)))   # stratified split needs >= 1 trial per class
                    a_tr, a_va = train_test_split(a, test_size=n_va, stratify=y[a], random_state=f) if not SMOKE else (a, a)
                    model, is_tf = make_model(kind, X.shape[1], N_CLS[ds])
                    model, _ = fit(model, X[a_tr], y[a_tr], X[a_va], y[a_va], ch, is_tf, f)
                    accs.append(balanced_accuracy_score(y[b], predict(model, X[b], ch).argmax(1)))
                record(task="within-subject", ds=ds, model=kind, subject=d["subj"], seed=0,
                       test_bacc=float(np.mean(accs)), test_bacc_sd=float(np.std(accs)), chance=1 / N_CLS[ds])

# %% [markdown]
# ## 8. BCI 2020 Track 3: subjects pooled, train → validation split (as in CBraMod / EEG-JEPA)

# %%
bci = [d for d in DATA["bci2020"] if "y_train" in d and "y_val" in d]
if bci:
    Xtr = np.concatenate([d["X_train"] for d in bci]); ytr = np.concatenate([d["y_train"] for d in bci])
    Xte = np.concatenate([d["X_val"] for d in bci]); yte = np.concatenate([d["y_val"] for d in bci])
    a_tr, a_va = train_test_split(np.arange(len(ytr)), test_size=0.1, stratify=ytr, random_state=0)
    ch = ch_index(bci[0])
    for kind in BCI_RUNS:
        for seed in CFG["seeds"][:1] if kind == "scratch-attn" else CFG["seeds"]:
            with guard(f"bci2020 {kind} seed {seed}"):
                model, is_tf = make_model(kind, Xtr.shape[1], 5)
                model, val_acc = fit(model, Xtr[a_tr], ytr[a_tr], Xtr[a_va], ytr[a_va], ch, is_tf, seed)
                record(task="pooled", ds="bci2020", model=kind, seed=seed, val_bacc=val_acc,
                       test_bacc=balanced_accuracy_score(yte, predict(model, Xte, ch).argmax(1)), chance=0.2)

# %% [markdown]
# ## 9. Summary

# %%
res = pd.DataFrame(RESULTS)
summary = (res.groupby(["task", "ds", "model"])["test_bacc"].agg(["mean", "std", "count"])
           .round(3).reset_index().sort_values(["task", "ds", "mean"], ascending=[True, True, False]))
summary.to_csv(f"{OUT}/summary.csv", index=False)
print(summary.to_string(index=False))
