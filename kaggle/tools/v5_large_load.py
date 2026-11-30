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


#ORDER#T_LOAD = time.time()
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
