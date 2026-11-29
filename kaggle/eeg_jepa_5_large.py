# %% [markdown]
# # EEG-JEPA v5 large: within-block decoding with the large JEPA transformer
#
# **What this is.** v5's fair evaluation, with the large JEPA transformer (dim 256, depth 8, 8 heads, about 6.5M parameters) added back. It produces trained networks for weight-space experiments under the honest protocol.
#
# **Protocol (as v5)**
# - Tasks inside each block: `phoneme` 7-way (chance 14.3%), `word` 4-way (25%), `pooled` = (7 × phoneme + 4 × word) / 11 (chance 18.2%).
# - Windows: imagined seconds 1-5, and the last 4 s of the rest window before the prompt (the matched null). The network sees 3 s crops: random crops in training, the mean of 3 crops at test time.
# - Folds: v5's first repeat (stratified 5-fold, seed 0) inside each block. 15% of each training fold, stratified, is held out for early stopping.
# - JEPA pretraining: v4's person-held-out scheme. The 14 people are in 3 fixed groups, and each group's people are tested with a JEPA pretrained only on the other groups' unlabelled recordings.
#
# **Models:**
# - `ts-lr`: v5's baseline, same code and folds
# - `jepa`: the pretrained large transformer with an attentive-pooling head
# - `jepa-cov`: the same, plus v4's covariance stream (tangent-space logistic regression inside the network)
#
# Every trained network is saved in float16 with its trial indices: `weights/<person>/<task>_<window>_<model>_fold<k>.pt`. Class probabilities go to `probs_<person>.npz`.
#
# **Runs in parts.**
# - It stops starting new people when `BUDGET_H` (11 h) is near. Run it again with the previous output attached and it continues.
# - If the **eeg-jepa-4-large** outputs are attached, their pretrained JEPAs are reused. They use the same settings, groups and seeds, which saves about 1 h of pretraining per group.
#
# **Pre-declared:** `jepa-cov` against `ts-lr`, pooled task, as a net gain: (gain on the imagined window) − (gain on the rest window), Wilcoxon over people.

# %%
import contextlib, copy, glob, math, os, random, subprocess, time, traceback, warnings
import numpy as np, pandas as pd, scipy.io as sio
from scipy.signal import butter, sosfiltfilt, resample_poly
from scipy.stats import wilcoxon, chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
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
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "./work"
CACHE = f"{OUT}/cache"
os.makedirs(CACHE, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEV == "cuda"

CFG = dict(   # the JEPA settings must equal v4 large's for its pretrained models to be reused
    dim=256, depth=8, heads=8, pred_dim=128, pred_depth=3, pretrain_lr=2e-4, ema=0.998,
    pretrain_steps=20 if SMOKE else 4000, pretrain_bs=8 if SMOKE else 64,
    ft_epochs=2 if SMOKE else 40, lp_epochs=1 if SMOKE else 5, ft_bs=8 if SMOKE else 32,
    ft_lr_scratch=5e-4, ft_lr_pre=2e-4,
    folds=2 if SMOKE else 5, groups=2 if SMOKE else 3,
)
MODELS = ["ts-lr", "jepa", "jepa-cov"]
TASKS = {"phoneme": (0, 7), "word": (7, 11)}
FINE = [(1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]
V4B = [(4, 8), (8, 13), (13, 30), (30, 45)]
ALL_BANDS = sorted(set(FINE + V4B))
BI = {b: i for i, b in enumerate(ALL_BANDS)}
BUDGET_H = float(os.environ.get("EEG_BUDGET_H", 11.0))
FIRST_PERSON_H = float(os.environ.get("EEG_FIRST_PERSON_H", 1.0))
INPUT = os.environ.get("EEG_INPUT", "/kaggle/input")
TAG = "v5-large"
T_SESSION = time.time()
WDIR = f"{OUT}/weights"
os.makedirs(WDIR, exist_ok=True)
CFG_KEY = {k: CFG[k] for k in ("dim", "depth", "heads", "pred_dim", "pred_depth", "pretrain_lr", "ema",
                                "pretrain_steps", "pretrain_bs")}


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def find_input(name):
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    return hits[0] if hits else None


def half_state(model):
    return {k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu())
            for k, v in model.state_dict().items()}


seed_all(0)
print(DEV, torch.__version__, "SMOKE" if SMOKE else "", CFG, f"budget {BUDGET_H} h")

# %% [markdown]
# ## 1. Load Kara One
# The v3-v6 cache (`cache/karaone3_<id>.npz`), which includes the continuous recording used for JEPA pretraining. Attach a v5, v6 or v4-large output to reuse it.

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


def load_karaone_subject(s):
    name = f"karaone3_{s}.npz"
    attached = glob.glob(f"{INPUT}/**/cache/{name}", recursive=True)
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
        np.savez(cache, ch=np.array(ch), cont=normalize(x, med, sc), X=normalize(np.stack(X), med, sc),
                 y=np.array(y), rest=normalize(np.stack(R), med, sc), rest_ok=np.array(ok), think=np.array(T))
        subprocess.run(["rm", "-rf", tmp])
    z = np.load(cache)
    return dict(subj=s, ch=list(z["ch"]), cont=z["cont"], X=z["X"], y=z["y"],
                rest=z["rest"], rest_ok=z["rest_ok"], think=z["think"])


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
# The large transformer, JEPA and covariance stream are v4's code, unchanged. `ts-lr` is v5's code, unchanged (its functions carry a `v5_` prefix here).

# %%
_IU = {}


def tri_index(C):
    if C not in _IU:
        iu = torch.triu_indices(C, C, device=DEV)
        w = torch.where(iu[0] == iu[1], 1.0, math.sqrt(2.0)).to(DEV)
        _IU[C] = (iu, w)
    return _IU[C]


def band_masks(L):
    f = torch.fft.rfftfreq(L, 1 / FS).to(DEV)
    return torch.stack([((f >= lo) & (f < hi)).float() for lo, hi in COV_BANDS])   # (K, L//2+1)


def covs_of(x):
    """x (B, C, L) float32 tensor -> shrunk band covariances (B, K, C, C)."""
    L = x.shape[-1]
    xb = torch.fft.irfft(torch.fft.rfft(x, dim=-1)[:, None] * band_masks(L)[None, :, None], n=L, dim=-1)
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
def band_covs(X, bs=64):
    """X (n, C, L) numpy -> (n, K, C, C) tensor on DEV."""
    out = []
    for i in range(0, len(X), bs):
        out.append(covs_of(torch.tensor(X[i:i + bs], dtype=torch.float32, device=DEV)))
    return torch.cat(out)


def person_ref(X):
    """Reference for re-centring, from one person's trials (middle 3 s crop, no labels used): (K, C, C)."""
    m = (X.shape[-1] - WIN) // 2
    return isqrtm(band_covs(X[:, :, m:m + WIN]).mean(0))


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
    def __init__(self, C, n_cls):
        super().__init__()
        n = len(COV_BANDS) * C * (C + 1) // 2
        self.norm, self.drop = nn.LayerNorm(n), nn.Dropout(0.3)
        self.fc = nn.Linear(n, n_cls)
        nn.init.zeros_(self.fc.weight); nn.init.zeros_(self.fc.bias)   # starts silent

    def forward(self, x, ref_isqrt):                # x (B, C, L); ref_isqrt (B, K, C, C)
        with torch.no_grad(), torch.autocast(DEV, enabled=False):
            t = tangent(covs_of(x.float()), ref_isqrt).flatten(1)   # (B, K * n)
        return self.fc(self.drop(self.norm(t)))


class Classifier(nn.Module):
    """Backbone + attentive-pooling head, with optional covariance tokens and per-person subject layers."""
    def __init__(self, backbone, n_cls, dim, C, cov=False, n_subj=0):
        super().__init__()
        self.bb = backbone
        self.cov = CovHead(C, n_cls) if cov else None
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
    scaler = torch.amp.GradScaler(enabled=AMP)
    log, t0 = [], time.time()
    model.train()
    for step in range(steps):
        xs, ch = sample()
        x = torch.tensor(xs, dtype=torch.float32, device=DEV)
        x = x * torch.empty(x.shape[0], 1, 1, device=DEV).uniform_(0.8, 1.2)
        with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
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

    def sample():
        d = corpus[rng.integers(len(corpus))]
        return random_windows(d["cont"], CFG["pretrain_bs"], rng), ch_index(d)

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
def predict(model, X, ch, s=None, bs=64):
    model.eval()
    L = X.shape[-1]
    s = np.zeros(len(X), np.int64) if s is None else s
    starts = sorted({0, (L - WIN) // 2, L - WIN})
    out = 0
    for st in starts:
        probs = []
        for i in range(0, len(X), bs):
            xb = torch.tensor(X[i:i + bs, :, st:st + WIN], dtype=torch.float32, device=DEV)
            sb = torch.tensor(s[i:i + bs], device=DEV)
            with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
                probs.append(model(xb, ch, sb).float().softmax(-1).cpu())
        out = out + torch.cat(probs)
    return (out / len(starts)).numpy()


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
        scaler = torch.amp.GradScaler(enabled=AMP)
        for ep in range(n_ep):
            model.train()
            perm = rng.permutation(len(Xtr))
            for i in range(0, len(perm), CFG["ft_bs"]):
                idx = perm[i:i + CFG["ft_bs"]]
                st = rng.integers(0, Xtr.shape[-1] - WIN + 1, len(idx))
                xb = torch.tensor(np.stack([Xtr[j, :, a:a + WIN] for j, a in zip(idx, st)]),
                                  dtype=torch.float32, device=DEV)
                yb = torch.tensor(ytr[idx], device=DEV)
                sb = torch.tensor(s_tr[idx], device=DEV)
                with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
                    loss = F.cross_entropy(model(augment(xb), ch, sb).float(), yb, label_smoothing=0.1)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update()
            sched.step()
            acc = balanced_accuracy_score(yva, predict(model, Xva, ch, s_va).argmax(1))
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


def new_classifier(bb_state, K, C, cov=False):
    bb = Backbone(CFG["dim"], CFG["depth"], CFG["heads"], len(CH_VOCAB))
    if bb_state is not None:
        bb.load_state_dict(bb_state)
    clf = Classifier(bb, K, CFG["dim"], C, cov=cov).to(DEV)
    clf.pretrained = bb_state is not None
    return clf


def run_person(d, g, bb_pre):
    keep, ch, C = d["rest_ok"].astype(bool), ch_index(d), d["X"].shape[1]
    t0 = time.time()
    for task, (lo, hi) in TASKS.items():
        idx = np.flatnonzero(keep & (d["y"] >= lo) & (d["y"] < hi))
        y, K = d["y"][idx] - lo, hi - lo
        splits = list(StratifiedKFold(CFG["folds"], shuffle=True, random_state=0).split(y, y))   # v5's first repeat
        for window, arr, (a, b) in (("imagined", d["X"], IMAG), ("rest", d["rest"], RESTW)):
            W = np.ascontiguousarray(arr[idx][:, :, a:b])
            Cv = v5_band_covs(W)
            for kind in MODELS:
                with guard(f"{d['subj']} {task} {window} {kind}"):
                    t1, P = time.time(), np.zeros((len(y), K))
                    for f, (tr, te) in enumerate(splits):
                        if kind == "ts-lr":
                            Fe = v5_ts_feats(Cv, tr, V4B)
                            P[te] = lr(Fe[tr], y[tr], Fe[te], 0.1, K)
                            continue
                        fit_i, va = train_test_split(tr, test_size=max(K, round(0.15 * len(tr))), stratify=y[tr],
                                                     random_state=f)
                        m = new_classifier(bb_pre, K, C, cov=kind == "jepa-cov")
                        if kind == "jepa-cov":
                            m.refs = person_ref(W[fit_i])[None]
                        m, _ = fit(m, W[fit_i], y[fit_i], W[va], y[va], ch, f)
                        P[te] = predict(m, W[te], ch)
                        os.makedirs(f"{WDIR}/{d['subj']}", exist_ok=True)
                        torch.save(dict(model=kind, task=task, window=window, fold=f, cfg=CFG_KEY,
                                        classes=KO_CLASSES[lo:hi], trials=torch.as_tensor(idx),
                                        train=torch.as_tensor(fit_i), val=torch.as_tensor(va), test=torch.as_tensor(te),
                                        state=half_state(m)), f"{WDIR}/{d['subj']}/{task}_{window}_{kind}_fold{f}.pt")
                    PROBS[(d["subj"], task, window, kind)] = P
                    record(subject=d["subj"], group=g, task=task, window=window, model=kind,
                           bacc=float(balanced_accuracy_score(y, P.argmax(1))), chance=1 / K,
                           min=(time.time() - t1) / 60)
            del Cv
    np.savez(f"{OUT}/probs_{d['subj']}.npz", **{f"{t}|{w}|{k}": P for (s, t, w, k), P in PROBS.items() if s == d["subj"]})
    open(f"{OUT}/done_{d['subj']}.txt", "w").write(TAG)
    r = pd.DataFrame([x for x in RESULTS if x["subject"] == d["subj"]])
    print(f"\n{d['subj']} ({(time.time() - t0) / 60:.0f} min), balanced accuracy %:")
    print((100 * r.pivot_table(index=["task", "window"], columns="model", values="bacc")).round(1).to_string(), flush=True)


# %% [markdown]
# ## 3. Run: for each group, pretrained JEPA (reused if attached) → test each person in the group
# Stops starting new people when the time budget is near; run again with this output attached to continue.

# %%
T_START = time.time()
DONE = set()
for f in sorted(glob.glob(f"{INPUT}/**/done_*.txt", recursive=True)):
    subj = os.path.basename(f)[5:-4]
    if open(f).read().strip() != TAG or subj in DONE:
        continue
    DONE.add(subj)
    rf = os.path.join(os.path.dirname(f), "results.csv")
    if os.path.exists(rf):
        old = pd.read_csv(rf)
        RESULTS.extend(old[old.subject == subj].to_dict("records"))
    pf = os.path.join(os.path.dirname(f), f"probs_{subj}.npz")
    if os.path.exists(pf):
        subprocess.run(["cp", pf, OUT])
    open(f"{OUT}/done_{subj}.txt", "w").write(TAG)
if DONE:
    print(f"Already finished in earlier runs, skipped here: {sorted(DONE)}", flush=True)
    pd.DataFrame(RESULTS).to_csv(f"{OUT}/results.csv", index=False)

times, stopped = [], False
for g, grp in enumerate(GROUPS):
    todo = [d for d in grp if d["subj"] not in DONE]
    if not todo or stopped:
        continue
    corpus = [d for d in DATA if all(d is not t for t in grp)]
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
    torch.save(dict(cfg=CFG_KEY, corpus=names, state=jepa_state), f"{OUT}/jepa_full_g{g}.pt")
    bb_pre = {k[4:]: v for k, v in jepa_state.items() if k.startswith("ctx.")}
    for d in todo:
        used, need = (time.time() - T_SESSION) / 3600, (max(times) if times else FIRST_PERSON_H)
        if used + need > BUDGET_H:
            print(f"Time budget: {used:.1f} h used, the next person needs about {need:.1f} h; stopping here.", flush=True)
            stopped = True
            break
        t1 = time.time()
        with guard(f"person {d['subj']}"):
            run_person(d, g, bb_pre)
            DONE.add(d["subj"])
        times.append((time.time() - t1) / 3600)
    del jepa_state, bb_pre

LEFT = [d["subj"] for d in DATA if d["subj"] not in DONE]
if LEFT:
    print(f"\nNOT FINISHED. Still to run: {LEFT}. Run this notebook again with THIS run's output attached "
          f"as an input; it continues from here.", flush=True)
else:
    print(f"\nCOMPLETE: all {len(DATA)} people done.", flush=True)

# %% [markdown]
# ## 4. Results (every finished person, including earlier runs)
# Tables per task and window, the pooled task, imagined − rest, and gains over `ts-lr` with their rest-window gains and net gains.

# %%
res = pd.DataFrame(RESULTS)
W8 = {"phoneme": 7 / 11, "word": 4 / 11}
CH = {"phoneme": 1 / 7, "word": 1 / 4, "pooled": 2 / 11}
both = res.groupby(["subject", "window", "model"]).task.transform("nunique") == 2
pool_ = (res[both].assign(bacc=lambda t: t.bacc * t.task.map(W8))
         .groupby(["subject", "window", "model"], as_index=False).bacc.sum().assign(task="pooled", chance=2 / 11))
res = pd.concat([res, pool_], ignore_index=True)
res.to_csv(f"{OUT}/results.csv", index=False)


def wil(diff):
    diff = diff.dropna()
    try:
        return float(wilcoxon(diff).pvalue) if (diff != 0).sum() >= 5 else float("nan")
    except ValueError:
        return float("nan")


TAB = {}
for task in CH:
    for window in ("imagined", "rest"):
        t = res[(res.task == task) & (res.window == window)].pivot_table(index="subject", columns="model", values="bacc")
        t = t[[m for m in MODELS if m in t]]
        t.loc["MEAN"] = t.mean()
        TAB[task, window] = t
        t.to_csv(f"{OUT}/table_{task}_{window}.csv")
        print(f"\n{task}, {window} window, balanced accuracy % (chance {100 * CH[task]:.1f}):")
        print((100 * t).round(1).to_string())

rows, prs = [], []
for task in CH:
    im, re_ = TAB[task, "imagined"].drop("MEAN"), TAB[task, "rest"].drop("MEAN")
    for m in MODELS:
        if m in im and m in re_:
            diff = im[m] - re_[m]
            rows.append(dict(task=task, model=m, chance=round(100 * CH[task], 1), imagined=round(100 * im[m].mean(), 1),
                             rest=round(100 * re_[m].mean(), 1), imagined_minus_rest=round(100 * diff.mean(), 1),
                             people_above=int((diff > 0).sum()), people=int(diff.notna().sum()),
                             p_vs_rest=round(wil(diff), 4), rest_p_vs_chance=round(wil(re_[m] - CH[task]), 4)))
    for a, b in [("ts-lr", "jepa"), ("ts-lr", "jepa-cov"), ("jepa", "jepa-cov")]:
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
print("\nGains over ts-lr; net_gain = imagined gain - rest gain (pre-declared: jepa-cov vs ts-lr, pooled, net gain):")
print(PAIR.to_string(index=False))
bad = HEAD[(HEAD.rest_p_vs_chance < 0.05) & (HEAD.rest > HEAD.chance)]
print("\nWARNING: rest null above chance for " + str(bad[["task", "model"]].values.tolist()) if len(bad)
      else "\nNull check passed: no rest-window score significantly above chance.")
print("\nNote: ts-lr here uses v5's first repeat only, so it can differ slightly from v5's 3-repeat table.")
print(f"\nTotal time {(time.time() - T_SESSION) / 60:.0f} min")
