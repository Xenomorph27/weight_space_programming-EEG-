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
      f"| run {'{TAGNAME}'}: groups {RUN_GROUPS}, data {DATA_SOURCE}, budget {BUDGET_H} h", flush=True)
