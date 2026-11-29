# %% [markdown]
# # EEG-JEPA v3: Kara One only, best within-subject accuracy
#
# **What changed from v2**
# 1. **Kara One only.** FEIS and BCI 2020 are dropped.
# 2. **All 14 people are tested.** The 14 people are split into 3 groups and JEPA is pretrained 3 times, each time without one group. Every person is then tested within-subject (5-fold CV) with the JEPA that never saw them.
# 3. **Covariance stream.** For each 3 s crop, channel-covariance matrices in 4 bands (4-8, 8-13, 13-30, 30-45 Hz) are re-centred on the person's own mean and mapped to Riemannian tangent space. A linear layer turns them into class scores, which are added to the transformer's scores and trained jointly (a tangent-space logistic regression inside the network).
# 3b. **Amplitude feature in every token.** The conv stem's GroupNorm rescales each channel's crop to unit size, which erased how strong each channel is. Each token now also gets its patch's log-amplitude.
# 4. **Multi-subject training with a subject layer.** After JEPA, the model is trained on all labelled trials of the other groups. A per-person spatial layer (62 × 62, starts as identity) and a subject token let the shared model fit each person. Then it is calibrated on the test person.
# 5. **Subject-adaptive JEPA.** Before calibration, JEPA keeps training on the test person's own unlabelled recording (the predictor is re-fitted first, with the encoder frozen). All imagined-speech windows are excluded, so no test trial is used in any form.
# 6. **Mixed-model ensemble:** the full model + tangent-space logistic regression + EEGNet.
# 7. **Confound checks** with cheap models:
#    - decode the trial label from the rest window before the trial; this must be chance
#    - decode from the imagined window with its first second removed, since it starts 15 ms after the spoken prompt ends
#    - contiguous (blocked) folds instead of shuffled ones
#
# **Ablation chain.** Each step adds one thing, scored on the same folds for every person:
#
# | Model | Adds |
# |---|---|
# | `eegnet` | baseline |
# | `ts-lr` | covariance baseline |
# | `scratch` | transformer, random init |
# | `jepa` | + JEPA pretraining (the v2 model) |
# | `jepa-cov` | + covariance stream |
# | `msup` | + multi-subject training with subject layer |
# | `full` | + subject-adaptive JEPA |
# | `ensemble` | full + ts-lr + eegnet |
#
# Outputs: `results.csv` (per person and model), `within_table.csv` (people × models), `paired.csv` (step-by-step gains with Wilcoxon tests).

# %%
import contextlib, copy, glob, math, os, random, subprocess, time, traceback, warnings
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
REST = int(4.5 * FS)     # rest ("clearing") window used by the leakage check
COV_BANDS = [(4, 8), (8, 13), (13, 30), (30, 45)]
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "./work"
CACHE = f"{OUT}/cache"
os.makedirs(CACHE, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEV == "cuda"

CFG = dict(
    dim=128, depth=4, heads=4, pred_dim=128, pred_depth=3, pretrain_lr=5e-4, ema=0.996,
    pretrain_steps=20 if SMOKE else 10000,   # v2 logs: the JEPA loss is flat after ~2,500 steps
    pretrain_bs=8 if SMOKE else 64,
    ft_epochs=2 if SMOKE else 40, lp_epochs=1 if SMOKE else 5, ft_bs=8 if SMOKE else 32,
    ft_lr_scratch=5e-4, ft_lr_pre=2e-4,      # backbone learning rates (heads use 1e-3)
    msup_epochs=2 if SMOKE else 30,          # multi-subject stage
    adapt_steps=5 if SMOKE else 1000, adapt_lr=1e-4,
    folds=2 if SMOKE else 5, groups=2 if SMOKE else 3,
)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


seed_all(0)
print(DEV, torch.__version__, "SMOKE" if SMOKE else "", CFG)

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


def fake_subject(s, C, n_trials, rng):
    """Synthetic stand-in for SMOKE runs: a class-specific rhythm on channel 0."""
    ch = [f"E{k}" for k in range(C - 3)] + ["FZ", "CZ", "PZ"]
    y = np.arange(n_trials) % N_CLS
    rng.shuffle(y)
    t = np.arange(TRIAL) / FS
    X = rng.standard_normal((n_trials, C, TRIAL)).astype(np.float32)
    X[:, 0] += np.sin(2 * np.pi * (4 + 2 * y[:, None]) * t)
    cont = rng.standard_normal((C, 60 * FS)).astype(np.float16)
    return dict(subj=s, ch=ch, cont=cont, X=X.astype(np.float16), y=y,
                rest=rng.standard_normal((n_trials, C, REST)).astype(np.float16),
                rest_ok=np.ones(n_trials, bool), think=np.arange(n_trials) * 40 + 100)


t0 = time.time()
if SMOKE:
    rng = np.random.default_rng(0)
    DATA = [fake_subject(f"K{i}", 12, 44, rng) for i in range(4)]
else:
    DATA = []
    for s in KO_SUBJ:
        try:
            DATA.append(load_karaone_subject(s))
            print(f"Kara One {s}: {DATA[-1]['X'].shape}, rest windows ok {DATA[-1]['rest_ok'].sum()}  "
                  f"[{time.time() - t0:.0f}s]", flush=True)
        except Exception as e:  # no Internet, or a bad archive
            print(f"Kara One {s} skipped: {e!r}", flush=True)
for d in DATA:
    counts = np.bincount(d["y"], minlength=N_CLS)
    print(f"   {d['subj']} y: {counts.tolist()}")
    assert SMOKE or counts.min() > 0 and counts.max() <= 2 * counts.min(), f"unbalanced labels in {d['subj']}"
assert len(DATA) >= 2 * CFG["groups"], "too few people loaded"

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

# %% [markdown]
# ## 3. Training helpers
# - **JEPA steps:** used for both pretraining and subject-adaptive training.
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


def adapt_to_person(jepa_state, bb_state, d, seed):
    """Subject-adaptive JEPA: continue on person d's own recording, skipping every imagined-speech window."""
    rng = np.random.default_rng(seed)
    seed_all(seed)
    model = JEPA(len(CH_VOCAB), **CFG).to(DEV)
    model.load_state_dict(jepa_state)
    model.ctx.load_state_dict(bb_state); model.tgt.load_state_dict(bb_state)
    N = d["cont"].shape[1]
    ok = np.ones(N - WIN + 1, bool)
    for t in d["think"]:                      # no crop may overlap any imagined window
        ok[max(0, t - WIN + 1):t + TRIAL] = False
    starts = np.flatnonzero(ok)
    ch = ch_index(d)

    def sample():
        return random_windows(d["cont"], rng.choice(starts, CFG["pretrain_bs"]), rng), ch

    # the predictor was trained against the pre-multi-subject backbone: re-fit it first with the encoder frozen,
    # so its mismatch does not push noise into the supervised features
    for p in model.ctx.parameters():
        p.requires_grad = False
    jepa_steps(model, sample, max(1, CFG["adapt_steps"] // 3), 5e-4, 1.0, rng)
    for p in model.ctx.parameters():
        p.requires_grad = True
    jepa_steps(model, sample, CFG["adapt_steps"], CFG["adapt_lr"], 0.998, rng)
    return {k: v.detach().clone() for k, v in model.ctx.state_dict().items()}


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


def ts_lr(Xtr, ytr, Xte):
    """Tangent-space + logistic regression on the whole window; reference from the training trials only."""
    ref = isqrtm(band_covs(Xtr).mean(0))
    with torch.no_grad():
        f = lambda X: tangent(band_covs(X), ref).reshape(len(X), -1).cpu().numpy()
        clf = LogisticRegression(C=0.1, max_iter=5000).fit(f(Xtr), ytr)
        P = np.zeros((len(Xte), N_CLS))
        P[:, clf.classes_] = clf.predict_proba(f(Xte))   # a class can be missing from a blocked training fold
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

# %%
MAIN = ["eegnet", "ts-lr", "scratch", "jepa", "jepa-cov", "msup", "full"]
ENSEMBLES = {"ensemble": ["full", "ts-lr", "eegnet"], "ensemble-all": MAIN}
PROBS = {}


def run_person(d, g, jepa_state, model_a):
    X, y, ch, C = d["X"], d["y"], ch_index(d), d["X"].shape[1]
    folds = list(StratifiedKFold(CFG["folds"], shuffle=True, random_state=0).split(X, y))
    bb_pre = {k[4:]: v for k, v in jepa_state.items() if k.startswith("ctx.")}
    t0 = time.time()
    bb_adapt = adapt_to_person(jepa_state, model_a.bb.state_dict(), d, seed=300 + g)
    print(f"  {d['subj']}: subject-adaptive JEPA {time.time() - t0:.0f}s", flush=True)

    def build(kind, Xtr):
        if kind == "eegnet":
            return EEGNet(C, N_CLS).to(DEV)
        if kind == "scratch":
            return new_classifier(None, C=C)
        if kind == "jepa":
            return new_classifier(bb_pre, C=C)
        ref = person_ref(Xtr)
        if kind == "jepa-cov":
            m = new_classifier(bb_pre, cov=True, C=C)
            m.refs = ref[None]
            return m
        return calibrate(model_a, ref, bb_adapt if kind == "full" else None)

    for kind in MAIN:
        with guard(f"{d['subj']} {kind}"):
            t1, P, accs = time.time(), np.zeros((len(y), N_CLS)), []
            for f, (a, b) in enumerate(folds):
                if kind == "ts-lr":
                    p = ts_lr(X[a], y[a], X[b])
                else:
                    n_va = max(N_CLS, round(0.15 * len(a)))
                    a_tr, a_va = train_test_split(a, test_size=n_va, stratify=y[a], random_state=f) if not SMOKE else (a, a)
                    model = build(kind, X[a_tr])
                    model, _ = fit(model, X[a_tr], y[a_tr], X[a_va], y[a_va], ch, f)
                    p = predict(model, X[b], ch)
                P[b] = p
                accs.append(balanced_accuracy_score(y[b], p.argmax(1)))
            PROBS[(d["subj"], kind)] = P
            record(task="within", model=kind, subject=d["subj"], group=g, test_bacc=float(np.mean(accs)),
                   test_bacc_sd=float(np.std(accs)), chance=1 / N_CLS, min=(time.time() - t1) / 60)

    for name, members in ENSEMBLES.items():
        have = [k for k in members if (d["subj"], k) in PROBS]
        if len(have) >= 2:
            P = np.mean([PROBS[(d["subj"], k)] for k in have], 0)
            accs = [balanced_accuracy_score(y[b], P[b].argmax(1)) for _, b in folds]
            record(task="within", model=name, subject=d["subj"], group=g, test_bacc=float(np.mean(accs)),
                   test_bacc_sd=float(np.std(accs)), chance=1 / N_CLS, members="+".join(have))

    # zero-shot: the multi-subject model on a person it never saw, no labels from them
    with guard(f"{d['subj']} zero-shot"):
        m = calibrate(model_a, person_ref(X))
        record(task="cross", model="msup-zeroshot", subject=d["subj"], group=g,
               test_bacc=balanced_accuracy_score(y, predict(m, X, ch).argmax(1)), chance=1 / N_CLS)

    # confound checks with cheap models (each should drop towards chance if the gain is a confound)
    with guard(f"{d['subj']} checks"):
        def cv(Xc, yc, splitter, kind="ts-lr"):
            accs = []
            for f, (a, b) in enumerate(splitter.split(Xc, yc)):
                if kind == "ts-lr":
                    p = ts_lr(Xc[a], yc[a], Xc[b])
                else:
                    a_tr, a_va = train_test_split(a, test_size=max(N_CLS, round(0.15 * len(a))), stratify=yc[a],
                                                  random_state=f) if not SMOKE else (a, a)
                    m, _ = fit(EEGNet(C, N_CLS).to(DEV), Xc[a_tr], yc[a_tr], Xc[a_va], yc[a_va], ch, f)
                    p = predict(m, Xc[b], ch)
                accs.append(balanced_accuracy_score(yc[b], p.argmax(1)))
            return float(np.mean(accs))

        skf = StratifiedKFold(CFG["folds"], shuffle=True, random_state=0)
        ok = d["rest_ok"]
        checks = {"ts-lr late (1-5 s)": cv(X[:, :, FS:], y, skf),
                  "ts-lr blocked folds": cv(X, y, KFold(CFG["folds"], shuffle=False))}
        if ok.sum() >= 4 * N_CLS:
            checks["ts-lr rest window"] = cv(d["rest"][ok], y[ok], skf)
            checks["eegnet rest window"] = cv(d["rest"][ok], y[ok], skf, kind="eegnet")
        for name, acc in checks.items():
            record(task="check", model=name, subject=d["subj"], group=g, test_bacc=acc, chance=1 / N_CLS)


T_START = time.time()
for g, grp in enumerate(GROUPS):
    corpus = [d for d in DATA if all(d is not t for t in grp)]
    t0 = time.time()
    jepa_state = pretrain(corpus, g)
    print(f"group {g}: pretraining on {len(corpus)} people done in {(time.time() - t0) / 60:.1f} min", flush=True)
    bb_pre = {k[4:]: v for k, v in jepa_state.items() if k.startswith("ctx.")}
    torch.save(bb_pre, f"{OUT}/jepa_backbone_g{g}.pt")
    model_a = multi_subject(bb_pre, corpus, g)
    for d in grp:
        with guard(f"person {d['subj']}"):
            run_person(d, g, jepa_state, model_a)
        print(f"  {d['subj']} done, total {(time.time() - T_START) / 60:.0f} min", flush=True)

# %% [markdown]
# ## 6. Results
# - **Per-person table:** each model's within-subject balanced accuracy (5-fold mean) for every person, and the mean over people.
# - **Step-by-step gains:** each step of the ablation chain against the one before it, with wins/losses and a paired Wilcoxon test over people.
# - **Confound checks:** these should sit near chance (9.1%). If the rest-window check is clearly above chance, the within-subject numbers are inflated by drift or trial order.

# %%
res = pd.DataFrame(RESULTS)
w = res[res.task == "within"].pivot_table(index="subject", columns="model", values="test_bacc")
order = [m for m in MAIN + list(ENSEMBLES) if m in w]
w = w[order]
w.loc["MEAN"] = w.mean()
w.to_csv(f"{OUT}/within_table.csv")
print("Within-subject balanced accuracy (chance 0.091):")
print((100 * w).round(1).to_string())

PAIRS = [("eegnet", "jepa"), ("scratch", "jepa"), ("jepa", "jepa-cov"), ("jepa-cov", "msup"),
         ("msup", "full"), ("jepa", "full"), ("ts-lr", "full"), ("full", "ensemble"), ("full", "ensemble-all")]
rows = []
wp = w.drop(index="MEAN")
for a, b in PAIRS:
    if a in wp and b in wp:
        diff = (wp[b] - wp[a]).dropna()
        try:
            p = float(wilcoxon(diff).pvalue) if (diff != 0).sum() >= 5 else float("nan")
        except ValueError:
            p = float("nan")
        rows.append(dict(base=a, new=b, gain_points=round(100 * diff.mean(), 2), wins=int((diff > 0).sum()),
                         losses=int((diff < 0).sum()), people=len(diff), wilcoxon_p=round(p, 4)))
paired = pd.DataFrame(rows)
paired.to_csv(f"{OUT}/paired.csv", index=False)
print("\nStep-by-step gains (percentage points, paired over people):")
print(paired.to_string(index=False))

cr = res[res.task == "cross"]
if len(cr):
    print(f"\nZero-shot (cross-subject) multi-subject model: {100 * cr.test_bacc.mean():.1f}% (chance 9.1%)")
ck = res[res.task == "check"]
if len(ck):
    print("\nConfound checks (mean over people; chance 9.1%):")
    agg = ck.groupby("model").test_bacc.agg(["mean", "std", "count"])
    agg[["mean", "std"]] = (100 * agg[["mean", "std"]]).round(1)
    print(agg.to_string())
    rest = ck[ck.model == "ts-lr rest window"].test_bacc
    if len(rest) and rest.mean() > 1 / N_CLS + 2 * rest.std() / math.sqrt(len(rest)):
        print("WARNING: the rest window predicts the label above chance -> trial-order or drift leakage. "
              "Compare the 'blocked folds' check and treat within-subject numbers with caution.")
print(f"\nTotal time {(time.time() - T_START) / 60:.0f} min")
