"""Code blocks shared by the GPU builds of v4 large and v5 large (used by tools/make_large_gpu.py)."""

PLATFORM = '''PLATFORM = "kaggle" if os.path.isdir("/kaggle/working") else "colab" if os.path.isdir("/content") else "local"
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
'''

RELEASE = '''RELEASE_URL = "https://github.com/Xenomorph27/weight_space_programming-EEG-/releases/download/karaone-cache"
RELEASE_SHA256 = {
    "MM05": "SHA_MM05", "MM08": "SHA_MM08", "MM09": "SHA_MM09", "MM10": "SHA_MM10", "MM11": "SHA_MM11",
    "MM12": "SHA_MM12", "MM14": "SHA_MM14", "MM15": "SHA_MM15", "MM16": "SHA_MM16", "MM18": "SHA_MM18",
    "MM19": "SHA_MM19", "MM20": "SHA_MM20", "MM21": "SHA_MM21", "P02": "SHA_P02"}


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
'''

LOAD_ALL = '''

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

'''

PRETRAIN_SAMPLE = '''    conts = [torch.as_tensor(np.asarray(d["cont"]), device=DEV) for d in corpus]   # recordings live on the GPU
    ar = torch.arange(WIN, device=DEV)

    def sample():   # same random draws as the CPU version: identical crops
        i = int(rng.integers(len(corpus)))
        c = conts[i]
        st = torch.as_tensor(rng.integers(0, c.shape[1] - WIN + 1, CFG["pretrain_bs"]), device=DEV)
        return c[:, st[:, None] + ar].permute(1, 0, 2), ch_index(corpus[i])
'''

PREDICT = '''@torch.no_grad()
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
'''
