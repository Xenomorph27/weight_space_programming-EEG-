"""Build eeg_jepa_4_large.py and eeg_jepa_5_large.py (GPU-server editions) from eeg_jepa_4.py and eeg_jepa_5.py.

Run from the kaggle/ folder:  python tools/make_large_gpu.py
Model code, folds and seeds stay those of v4; only scale, data handling and speed change, plus v5 large's protocol.
"""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(os.path.dirname(HERE))
import large_gpu_parts as parts

SHA = dict(l.split()[::-1] for l in open(os.path.join(HERE, "karaone_sha256.txt")) if l.strip())
SHA = {k.lstrip("*").replace("karaone3_", "").replace(".npz", ""): v for k, v in SHA.items()}
RELEASE = parts.RELEASE
for s, h in SHA.items():
    RELEASE = RELEASE.replace(f"SHA_{s}", h)
assert "SHA_" not in RELEASE


def rep(s, a, b, n=1):
    assert s.count(a) == n, (s.count(a), a[:90])
    return s.replace(a, b)


def cut(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


SETTINGS = """# %% [markdown]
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

"""


def add_settings(src):
    key = "# %%\nimport contextlib, copy, glob, hashlib"
    return rep(src, key, SETTINGS + key)


# ---------------------------------------------------------------- shared v4 code, GPU edition
v4 = open("eeg_jepa_4.py", encoding="utf-8").read()
s = v4
s = rep(s, "import contextlib, copy, glob, math, os, random, subprocess, time, traceback, warnings",
        "import contextlib, copy, glob, hashlib, math, os, random, shutil, subprocess, tarfile, time, traceback, warnings\n"
        "from concurrent.futures import ThreadPoolExecutor, as_completed")
s = rep(s, '''OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "./work"
CACHE = f"{OUT}/cache"
os.makedirs(CACHE, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEV == "cuda"
''', parts.PLATFORM)
s = rep(s, '    dim=128, depth=4, heads=4, pred_dim=128, pred_depth=3, pretrain_lr=5e-4, ema=0.996,',
        '    dim=256, depth=8, heads=8, pred_dim=128, pred_depth=3, pretrain_lr=2e-4, ema=0.998,   # "large" (v2); base was 128/4/4, 5e-4, 0.996')

# loader: cache path / release download / raw preprocessing written atomically / parallel loading
old_loader = cut(s, "def load_karaone_subject(s):", "def fake_subject")
body = old_loader[old_loader.index('        setf = glob.glob'):old_loader.index('    z = np.load(cache)')]
body = "\n".join(l[4:] if l.startswith("    ") else l for l in body.split("\n"))
body = rep(body, "    np.savez(cache, ch=np.array(ch),",
           '    part = f"{CACHE}/karaone3_{s}.partial.npz"\n    np.savez(part, ch=np.array(ch),')
body = rep(body, '    subprocess.run(["rm", "-rf", tmp])\n',
           '    os.replace(part, cache)   # atomic: a crash never leaves a half-written cache\n'
           '    shutil.rmtree(tmp, ignore_errors=True)\n    return cache\n')
s = s.replace(old_loader, RELEASE + body + parts.LOAD_ALL)

# covariance helpers take an optional band list (default: v4's four bands), for the < 30 Hz control
s = rep(s, '''def band_masks(L):
    f = torch.fft.rfftfreq(L, 1 / FS).to(DEV)
    return torch.stack([((f >= lo) & (f < hi)).float() for lo, hi in COV_BANDS])''', '''def band_masks(L, bands=None):
    f = torch.fft.rfftfreq(L, 1 / FS).to(DEV)
    return torch.stack([((f >= lo) & (f < hi)).float() for lo, hi in (bands or COV_BANDS)])''')
s = rep(s, '''def covs_of(x):
    """x (B, C, L) float32 tensor -> shrunk band covariances (B, K, C, C)."""
    L = x.shape[-1]
    xb = torch.fft.irfft(torch.fft.rfft(x, dim=-1)[:, None] * band_masks(L)[None, :, None], n=L, dim=-1)''',
'''def covs_of(x, bands=None):
    """x (B, C, L) float32 tensor -> shrunk band covariances (B, K, C, C)."""
    L = x.shape[-1]
    xb = torch.fft.irfft(torch.fft.rfft(x, dim=-1)[:, None] * band_masks(L, bands)[None, :, None], n=L, dim=-1)''')
s = rep(s, '''def band_covs(X, bs=64):
    """X (n, C, L) numpy -> (n, K, C, C) tensor on DEV."""
    out = []
    for i in range(0, len(X), bs):
        out.append(covs_of(torch.tensor(X[i:i + bs], dtype=torch.float32, device=DEV)))''',
'''def band_covs(X, bs=256, bands=None):
    """X (n, C, L) numpy -> (n, K, C, C) tensor on DEV."""
    out = []
    for i in range(0, len(X), bs):
        out.append(covs_of(torch.tensor(X[i:i + bs], dtype=torch.float32, device=DEV), bands))''')
s = rep(s, '''def person_ref(X):
    """Reference for re-centring, from one person's trials (middle 3 s crop, no labels used): (K, C, C)."""
    m = (X.shape[-1] - WIN) // 2
    return isqrtm(band_covs(X[:, :, m:m + WIN]).mean(0))''', '''def person_ref(X, bands=None):
    """Reference for re-centring, from one person's trials (middle 3 s crop, no labels used): (K, C, C)."""
    m = (X.shape[-1] - WIN) // 2
    return isqrtm(band_covs(X[:, :, m:m + WIN], bands=bands).mean(0))''')
s = rep(s, '''    def __init__(self, C, n_cls):
        super().__init__()
        n = len(COV_BANDS) * C * (C + 1) // 2''', '''    def __init__(self, C, n_cls, bands=None):
        super().__init__()
        self.bands = bands or COV_BANDS
        n = len(self.bands) * C * (C + 1) // 2''')
s = rep(s, "            t = tangent(covs_of(x.float()), ref_isqrt).flatten(1)   # (B, K * n)",
        "            t = tangent(covs_of(x.float(), self.bands), ref_isqrt).flatten(1)   # (B, K * n)")
s = rep(s, '''    def __init__(self, backbone, n_cls, dim, C, cov=False, n_subj=0):
        super().__init__()
        self.bb = backbone
        self.cov = CovHead(C, n_cls) if cov else None''', '''    def __init__(self, backbone, n_cls, dim, C, cov=False, n_subj=0, cov_bands=None):
        super().__init__()
        self.bb = backbone
        self.cov = CovHead(C, n_cls, cov_bands) if cov else None''')

# mixed precision: bf16 where supported (no loss scaling needed), fp16 + scaling otherwise
s = rep(s, "scaler = torch.amp.GradScaler(enabled=AMP)",
        "scaler = torch.amp.GradScaler(enabled=AMP and AMP_DTYPE == torch.float16)", n=2)
s = rep(s, "with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):",
        "with torch.autocast(DEV, dtype=AMP_DTYPE, enabled=AMP):", n=3)
s = rep(s, "        x = torch.tensor(xs, dtype=torch.float32, device=DEV)\n",
        "        x = xs.float() if torch.is_tensor(xs) else torch.tensor(xs, dtype=torch.float32, device=DEV)\n")
# pretraining crops drawn on the GPU
s = rep(s, '''    def sample():
        d = corpus[rng.integers(len(corpus))]
        return random_windows(d["cont"], CFG["pretrain_bs"], rng), ch_index(d)
''', parts.PRETRAIN_SAMPLE)
# inference on the GPU in large batches
old_pred = cut(s, "@torch.no_grad()\ndef predict(", "def fit(")
s = s.replace(old_pred, parts.PREDICT + "\n\n")
# fine-tuning: each person's trials stay on the GPU; crops gathered there (same random draws as before)
s = rep(s, '''    is_tf = isinstance(model, Classifier)
    best, best_state = -1, None''', '''    is_tf = isinstance(model, Classifier)
    best, best_state = -1, None
    Xg = torch.as_tensor(np.asarray(Xtr), device=DEV)
    Xv = torch.as_tensor(np.asarray(Xva), device=DEV)
    ar = torch.arange(WIN, device=DEV)''')
s = rep(s, '''                xb = torch.tensor(np.stack([Xtr[j, :, a:a + WIN] for j, a in zip(idx, st)]),
                                  dtype=torch.float32, device=DEV)''', '''                cols = (torch.as_tensor(st, device=DEV)[:, None] + ar)[:, None, :].expand(-1, Xg.shape[1], -1)
                xb = torch.gather(Xg[torch.as_tensor(idx, device=DEV)], 2, cols).float()''')
s = rep(s, "            acc = balanced_accuracy_score(yva, predict(model, Xva, ch, s_va).argmax(1))",
        "            acc = balanced_accuracy_score(yva, predict(model, Xv, ch, s_va).argmax(1))")
GPU_V4 = s

# ---------------------------------------------------------------- v4 large
s = GPU_V4
s = rep(s, '# # EEG-JEPA v4: Kara One, leak-controlled evaluation\n#\n',
        open(os.path.join(HERE, "v4_large_header.md"), encoding="utf-8").read())
s = rep(s, '''seed_all(0)
print(DEV, torch.__version__, "SMOKE" if SMOKE else "", CFG)
''', open(os.path.join(HERE, "run_setup.py"), encoding="utf-8").read().replace("{TAGNAME}", "v4-large"))
old_load = cut(s, "t0 = time.time()\nif SMOKE:", "for d in DATA:\n    o = np.argsort")
s = s.replace(old_load, '''t0 = time.time()
if SMOKE:
    rng = np.random.default_rng(0)
    DATA = [fake_subject(f"K{i}", 12, 44, rng) for i in range(4)]
else:
    DATA = load_all(KO_SUBJ, t0)
''')
s = rep(s, '''            m, _ = fit(m, W[tr], y[tr], W[va], y[va], ch, f, s_tr, s_va)
            p = predict(m, W[b], ch, s_te)''', '''            m, _ = fit(m, W[tr], y[tr], W[va], y[va], ch, f, s_tr, s_va)
            p = predict(m, W[b], ch, s_te)
            if CUR:
                save_net(m, f"{WDIR}/{CUR['subj']}/{CUR['window']}_{kind}_fold{f}.pt", model=kind,
                         window=CUR["window"], fold=f, classes=KO_CLASSES, train=tr, val=va, test=b)''')
s = rep(s, '''        W = X if window == "imagined" else XR
        with guard(f"{d['subj']} {window} {kind}"):
            t1 = time.time()''', '''        W = X if window == "imagined" else XR
        CUR.update(subj=d["subj"], window=window)
        with guard(f"{d['subj']} {window} {kind}"):
            t1 = time.time()''')
s = rep(s, '''    for window in ("imagined", "rest"):
        if all((d["subj"], window, k) in PROBS for k in ENSEMBLE):''', '''    CUR.clear()
    for window in ("imagined", "rest"):
        if all((d["subj"], window, k) in PROBS for k in ENSEMBLE):''')
s = rep(s, '''        record(task="cross", window="imagined", model="msup-zeroshot",
               test_bacc=float(balanced_accuracy_score(y, predict(m, X, ch).argmax(1))), **base)
''', '''        record(task="cross", window="imagined", model="msup-zeroshot",
               test_bacc=float(balanced_accuracy_score(y, predict(m, X, ch).argmax(1))), **base)

    fold_of = np.zeros(len(y), np.int64)
    for f, (_, b) in enumerate(folds):
        fold_of[b] = f
    np.savez(f"{OUT}/probs_{d['subj']}.npz", y=y, test_fold=fold_of,
             **{f"{w}|{k}": P for (s, w, k), P in PROBS.items() if s == d["subj"]})
    open(f"{OUT}/done_{d['subj']}.txt", "w").write(f"v4-large g{g}")
''')
old_main = cut(s, 'T_START = time.time()\nfor g, grp in enumerate(GROUPS):', '# %% [markdown]\n# ## 6. Results')
s = s.replace(old_main, open(os.path.join(HERE, "v4_large_main.py"), encoding="utf-8").read())
s = rep(s, '''res = pd.DataFrame(RESULTS)
blk = res[res.task == "blocked"]''', '''res = pd.DataFrame(RESULTS)
print(f"Results for {res.subject.nunique()} people (groups run here: {GROUPS_RUN}, plus any resumed people).")
blk = res[res.task == "blocked"]''')
s = add_settings(s)
open("eeg_jepa_4_large.py", "w", encoding="utf-8", newline="\n").write(s)
print("eeg_jepa_4_large.py", s.count("\n"), "lines")

# ---------------------------------------------------------------- v5 large
v5 = open("eeg_jepa_5.py", encoding="utf-8").read()
v6 = open("eeg_jepa_6.py", encoding="utf-8").read()
head = open(os.path.join(HERE, "v5_large_header.py"), encoding="utf-8").read()
head = head.replace("#PLATFORM#", parts.PLATFORM).replace(
    "#SETUP#", open(os.path.join(HERE, "run_setup.py"), encoding="utf-8").read().replace("{TAGNAME}", "v5-large"))
loader = cut(GPU_V4, "def bandpass_resample", "def fake_subject")
order = cut(v5, "def lag1(z, K):", "T_LOAD = time.time()")
model = cut(GPU_V4, "_IU = {}", "# %% [markdown]\n# ## 3. Training helpers")
train = cut(GPU_V4, "def random_windows", "def ts_lr(")
v5f = cut(v5, "def band_masks(L):", "def bp_feats(Cv):") + cut(v5, "def span(Ftr, Fte):", "def lda(")
for name in ("band_masks", "band_covs", "isqrtm", "ts_feats"):
    v5f = re.sub(rf"\b{name}\b", f"v5_{name}", v5f)
splits = cut(v5, "def shuffled_splits(y):", "RESULTS, SELECT = [], []")
v5vals = cut(v6, "V5 = {", "\n\nres = pd.DataFrame(RESULTS)")
main = open(os.path.join(HERE, "v5_large_main.py"), encoding="utf-8").read().replace("#V5VALUES#", v5vals)
src = (head + loader + open(os.path.join(HERE, "v5_large_load.py"), encoding="utf-8").read().replace("#ORDER#", order)
       + model + "\n" + v5f + "\n" + splits + train + main)
src = add_settings(src)
open("eeg_jepa_5_large.py", "w", encoding="utf-8", newline="\n").write(src)
print("eeg_jepa_5_large.py", src.count("\n"), "lines")
