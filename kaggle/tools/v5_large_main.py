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
#V5VALUES#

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
