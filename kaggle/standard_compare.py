"""Run the standard Kara One comparison locally. Use --verify to benchmark without fitting.

Each fold is atomically committed to its own NPZ. Re-running resumes the same design.
"""
import argparse
import ast
import hashlib
import io
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import ModuleType
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INPUT = ROOT / "experiment_inputs" / "inputs"
DATA = INPUT / "karaone-cache" / "cache"
OUT = ROOT / "standard_results"
SIZES = {"phoneme": (0, 7), "word": (7, 11)}
SHARES = (0.5, 0.0, 0.25, 0.75, 1.0)


def notebook_library(version, names):
    """Use the actual notebook definitions without executing its download or training cells."""
    source = HERE / f"eeg_jepa_{version}.py"
    tree = ast.parse(source.read_text(encoding="utf8"))
    library = ModuleType(f"kara_v{version}")
    tree.body = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom,
                 ast.FunctionDef, ast.ClassDef)) or
                 (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names
                                                     for t in n.targets))]
    exec(compile(tree, str(source), "exec"), library.__dict__)
    return library


v4 = notebook_library(4, {"SMOKE", "FS", "WIN", "PATCH", "COV_BANDS", "CFG", "_IU"})
v5 = notebook_library(5, {"SMOKE", "FS", "CFG", "FINE", "V4B", "BANDSETS", "BI", "ALL_BANDS",
                          "ENS", "KO_SUBJ"})


def atomic_csv(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def timed(fn, device):
    fn()
    values = []
    for _ in range(3):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        if device == "cuda":
            torch.cuda.synchronize()
        values.append(time.perf_counter() - start)
    return float(np.median(values)), result


def gpu_span(train, test):
    # Keep v5's fp64 SVD and rank tolerance. Transfer the small projected arrays back to sklearn.
    a = torch.as_tensor(train, device="cuda", dtype=torch.float64)
    b = torch.as_tensor(test, device="cuda", dtype=torch.float64)
    mu = a.mean(0)
    a = a - mu
    _, s, vt = torch.linalg.svd(a, full_matrices=False, driver="gesvd")
    v = vt[s > s[0]*1e-9].T
    return (a @ v).cpu().numpy(), ((b-mu) @ v).cpu().numpy()


def benchmark():
    with np.load(DATA / "karaone3_MM05.npz") as z:
        x = z["X"][:64, :, 128:640]
    times, results = {}, {}
    for dev in ("cpu", "cuda"):
        v5.DEV = dev
        sec, c = timed(lambda: v5.band_covs(x), dev)
        eig, feat = timed(lambda: v5.ts_feats(c, np.arange(48), v5.FINE), dev)
        times[dev] = dict(cov=sec, tangent=eig)
        results[dev] = feat
    np.testing.assert_allclose(results["cuda"], results["cpu"], atol=1e-4, rtol=1e-3)
    features = results["cpu"]
    basis = {}
    for dev, fn in (("cpu", v5.span), ("cuda", gpu_span)):
        times[dev]["svd"], basis[dev] = timed(lambda: fn(features[:48],features[48:]), dev)
    ac, bc = basis["cpu"]
    ag, bg = basis["cuda"]
    np.testing.assert_allclose(ac @ bc.T, ag @ bg.T, atol=1e-6, rtol=1e-6)
    if times["cuda"]["svd"] < times["cpu"]["svd"]:
        v5.span = gpu_span
    return times


def load_backbones():
    states = {}
    with ZipFile(INPUT / "v4-std" / "results.zip") as z:
        logs = pd.read_csv(z.open("results.csv"))
        groups = logs.query("model == 'jepa-cov' and window == 'imagined'").set_index("subject").group
        expected = np.array_split(np.random.default_rng(0).permutation(v5.KO_SUBJ), 3)
        for g, people in enumerate(expected):
            assert set(people) == set(groups.index[groups == g])
            states[g] = torch.load(io.BytesIO(z.read(f"jepa_backbone_g{g}.pt")),
                                   map_location="cpu", weights_only=True)
    return groups, states


def neural_model(state, channels, classes, x_train):
    v4.CH_VOCAB = sorted(channels)
    v4.N_CLS = classes
    model = v4.new_classifier(state, cov=True, C=len(channels))
    model.refs = v4.person_ref(x_train)[None]
    return model


def channel_ids(channels):
    vocab = sorted(channels)
    return torch.tensor([vocab.index(c) for c in channels], device="cuda")


def verify_neural(state):
    with np.load(DATA / "karaone3_MM05.npz") as z:
        x, channels = z["X"][:4, :, 128:640], z["ch"].tolist()
    model = neural_model(state, channels, 7, x)
    batch = torch.as_tensor(x[:, :, :384], dtype=torch.float32, device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        scores = model(batch, channel_ids(channels), torch.zeros(len(batch), device="cuda", dtype=torch.long))
    scores.float().square().mean().backward()
    for layer in (model.fc, model.cov.fc, model.bb.tok.stem[0]):
        assert torch.isfinite(layer.weight.grad).all()
    torch.cuda.synchronize()


def manifest():
    rows = []
    for subject in v5.KO_SUBJ:
        with np.load(DATA / f"karaone3_{subject}.npz") as z:
            ordered = np.argsort(z["think"], kind="stable")
            for task, (lo, hi) in SIZES.items():
                mask = z["rest_ok"] & (z["y"] >= lo) & (z["y"] < hi)
                ids = ordered[mask[ordered]]
                y = z["y"][ids] - lo
                for protocol, splits in (("shuffled", v5.shuffled_splits(y)),
                                         ("blocked", v5.blocked_splits(len(ids)))):
                    for rep, fold, a, b in splits:
                        for role, ix in (("train", a), ("test", b)):
                            rows.extend((subject, task, protocol, rep, fold, role, i)
                                        for i in ids[ix])
    return pd.DataFrame(rows, columns="subject task protocol repeat fold role trial".split())


def select_classical(feats, y, a, b, k, seed):
    """v5's inner grid, sharing each fold's SVD across the three C values."""
    splits = list(StratifiedKFold(4, shuffle=True, random_state=seed).split(a, y[a]))
    best, choice = -1., None
    for name, features in feats.items():
        pred = np.empty((len(v5.CFG["Cs"]), len(a)), dtype=int)
        for ia, ib in splits:
            train, valid = v5.span(features[a[ia]], features[a[ib]])
            for i, strength in enumerate(v5.CFG["Cs"]):
                clf = v5.LogisticRegression(C=strength, max_iter=5000).fit(train, y[a[ia]])
                pred[i, ib] = v5.probs(clf, valid, k).argmax(1)
        for strength, labels in zip(v5.CFG["Cs"], pred):
            score = balanced_accuracy_score(y[a], labels)
            if score > best + 1e-9:
                best, choice = score, (name, strength)
    name, strength = choice
    return v5.lr(feats[name][a], y[a], feats[name][b], strength, k)


def member_probs(c, y, a, b, k, seed):
    feats = {key: v5.ts_feats(c, a, bands) for key, bands in v5.BANDSETS.items()}
    fine = feats["fine"]
    bp = v5.bp_feats(c)
    return np.stack([v5.lr(feats["v4"][a], y[a], feats["v4"][b], .1, k),
                     v5.lr(fine[a], y[a], fine[b], .1, k),
                     select_classical(feats, y, a, b, k, seed),
                     v5.lda(fine[a], y[a], fine[b], k), v5.bp_lr(bp[a], y[a], bp[b], k)])


def class_fold(c, y, a, b, k, rep, fold):
    seed = 1000 * rep + fold
    oof = np.empty((5, len(a), k))
    for ia, ib in StratifiedKFold(4, shuffle=True, random_state=seed).split(a, y[a]):
        oof[:, ib] = member_probs(c, y, a[ia], a[ib], k, seed)
    mean = oof.mean(0)
    best = balanced_accuracy_score(y[a], mean.argmax(1))
    winner, strength = 0, 0.
    for i, member in enumerate(oof):
        for weight in (.25, .5, .75):
            score = balanced_accuracy_score(y[a], ((1-weight)*mean + weight*member).argmax(1))
            if score > best + 1e-12:
                best, winner, strength = score, i, weight
    outer = member_probs(c, y, a, b, k, seed)
    base = outer.mean(0)
    return dict(base=base, edited=(1-strength)*base + strength*outer[winner],
                members=outer, member_names=v5.ENS, inner=oof, inner_trial=a,
                selected=winner, strength=strength)


@torch.inference_mode()
def branches(model, x, channels):
    """Record each head's logits before crop softmax, including both biases."""
    model.eval()
    by_crop = []
    for start in (0, 64, 128):
        parts = []
        for i in range(0, len(x), 8):
            batch = torch.tensor(x[i:i+8, :, start:start+384], device="cuda", dtype=torch.float32)
            heads = {}
            def capture(name):
                def hook(layer, inputs, out):
                    heads[name] = out.float()
                return hook
            hooks = [model.fc.register_forward_hook(capture("jepa")),
                     model.cov.fc.register_forward_hook(capture("cov"))]
            try:
                with torch.autocast("cuda", dtype=torch.float16):
                    model(batch, channels, torch.zeros(len(batch), device="cuda", dtype=torch.long))
            finally:
                for h in hooks:
                    h.remove()
            parts.append(torch.stack([heads["jepa"], heads["cov"]]).cpu().numpy())
        by_crop.append(np.concatenate(parts, axis=1))
    return np.stack(by_crop)


def neural_fold(state, channels, x, y, a, b, k, rep, fold):
    seed = int(1000 * rep + fold)
    # Labels in this stratified calibration split are available to the v4 early-stop and edit.
    fit_idx, val_idx = next(StratifiedKFold(4, shuffle=True, random_state=seed).split(a, y[a]))
    tr, va = a[fit_idx], a[val_idx]
    v4.seed_all(seed)
    ch = channel_ids(channels)
    model = neural_model(state, channels, k, x[tr])
    model, _ = v4.fit(model, x[tr], y[tr], x[va], y[va], ch, seed)
    val = branches(model, x[va], ch)
    def mix(scores, share):
        return softmax(2*share*scores[:, 0] + 2*(1-share)*scores[:, 1], axis=-1).mean(0)
    share = max(SHARES, key=lambda w: balanced_accuracy_score(y[va], mix(val,w).argmax(1)))
    outer = branches(model, x[b], ch)
    base = v4.predict(model, x[b], ch)
    with torch.no_grad():
        for head, factor in ((model.fc, 2*share), (model.cov.fc, 2*(1-share))):
            head.weight.mul_(factor)
            head.bias.mul_(factor)
    edited = v4.predict(model, x[b], ch) if share != .5 else base.copy()
    return dict(base=base, edited=edited, branch_logits=outer, inner_logits=val,
                inner_trial=va, strength=share)


def evaluate(family, folds, times, groups, states, conditions, first_only=False):
    cov_dev = min(times, key=lambda d: times[d]["cov"])
    tangent_dev = min(times, key=lambda d: times[d]["tangent"])
    for protocol, band, window in conditions:
        for (person, task), mf in folds[folds.protocol == protocol].groupby(["subject", "task"]):
            lo, hi = SIZES[task]
            folder = OUT / family / protocol / band / window / person / task
            folder.mkdir(parents=True, exist_ok=True)
            pending = [(r, f, df, folder / f"{r}-{f}.npz")
                       for (r, f), df in mf.groupby(["repeat", "fold"])
                       if not (folder / f"{r}-{f}.npz").exists()]
            if not pending:
                continue
            with np.load(DATA / f"karaone3_{person}.npz") as z:
                y, channels = z["y"] - lo, z["ch"].tolist()
                x = z["X"][:, :, 128:640] if window == "imagined" else z["rest"][:, :, -512:]
            if band == "low":
                spectrum = np.fft.rfft(x.astype(np.float32), axis=-1)
                spectrum[..., np.fft.rfftfreq(512, 1/128) >= 30] = 0
                x = np.fft.irfft(spectrum, n=512, axis=-1).astype(np.float32)
            if family == "v5":
                v5.DEV = cov_dev
                c = v5.band_covs(x).to(tangent_dev)
                v5.DEV = tangent_dev
            for r, f, df, path in pending:
                a = df[df.role == "train"].trial.to_numpy()
                b = df[df.role == "test"].trial.to_numpy()
                start = time.perf_counter()
                if family == "v5":
                    result = class_fold(c, y, a, b, hi-lo, r, f)
                else:
                    result = neural_fold(states[int(groups[person])], channels, x, y, a, b, hi-lo, r, f)
                for key in ("base", "edited"):
                    p = result[key]
                    assert p.shape == (len(b), hi-lo) and np.isfinite(p).all()
                    np.testing.assert_allclose(p.sum(1), 1., atol=1e-5)
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.savez_compressed(stream, trial=b, label=y[b], **result)
                tmp.replace(path)
                print(f"{family} {protocol} {band} {window} {person} {task} {r}/{f} "
                      f"{time.perf_counter()-start:.1f}s", flush=True)
                if first_only:
                    return


def report():
    records = []
    for path in OUT.glob("v[45]/*/*/*/*/*/*.npz"):
        family, proto, band, window, person, task, stem = path.relative_to(OUT).parts
        rep = int(stem.split("-")[0])
        with np.load(path) as z:
            for name in ("base", "edited"):
                records.extend((family, proto, band, window, person, task, rep, name, int(i),
                                int(t), int(p)) for i,t,p in zip(z["trial"], z["label"],
                                                                 z[name].argmax(1)))
    if not records:
        return
    cols = "family protocol band window subject task repeat variant trial truth predicted".split()
    rows = pd.DataFrame(records, columns=cols)
    means = []
    for idx, trials in rows.groupby(cols[:8]):
        family, proto, band, window, subject, task, rep, name = idx
        if len(list((OUT/family/proto/band/window/subject/task).glob(f"{rep}-*.npz"))) == 5:
            means.append((*idx, 100*balanced_accuracy_score(trials.truth, trials.predicted)))
    if not means:
        return
    people = pd.DataFrame(means, columns=cols[:8]+["bacc"]).groupby(
        cols[:6]+["variant"]).bacc.agg(["mean", "count"]).reset_index()
    people = people[people["count"] == np.where(people.protocol=="shuffled", 3, 1)]
    atomic_csv(people, OUT/"participant_scores.csv")
    measured = people.query("family=='v5' and variant=='base' and band=='full'")
    if len(measured):
        with ZipFile(INPUT/"v5-std"/"results.zip") as archive:
            original = pd.read_csv(archive.open("results.csv")).query("model == 'ens'")
        pairs = measured.merge(original, on=["subject","protocol","window","task"],
                               validate="one_to_one")
        pairs["historical_pct"] = pairs.bacc*100
        pairs["difference_points"] = pairs["mean"] - pairs.historical_pct
        atomic_csv(pairs[["subject","protocol","window","task","mean","historical_pct",
                          "difference_points"]], OUT/"baseline_reproduction.csv")
    summary = []
    for key, g in people.groupby(["protocol","band","window","task"]):
        wide = g.pivot(index="subject",columns=["family","variant"],values="mean")
        for fam in ("v4","v5"):
            if (fam,"edited") not in wide:
                continue
            for ref in ("v4","v5"):
                if (ref,"base") not in wide:
                    continue
                pair = pd.concat([wide[fam,"edited"], wide[ref,"base"]],axis=1).dropna()
                gain = (pair.iloc[:,0] - pair.iloc[:,1]).to_numpy()
                if not len(gain):
                    continue
                draws = np.random.default_rng(0).choice(gain,(10000,len(gain))).mean(1)
                summary.append((*key,fam,ref,len(gain),*pair.mean(),gain.mean(),
                                *np.quantile(draws,[.025,.975]),len(gain)==14 and gain.mean()>=10))
    atomic_csv(pd.DataFrame(summary, columns="protocol band window task edited_family baseline_family people edited_accuracy baseline_accuracy gain ci_low ci_high meets_target".split()), OUT/"comparison.csv")
    table = pd.DataFrame(summary, columns="protocol band window task family reference n edited baseline gain low high pass".split())
    decision = []
    for (task, family), group in table.query("protocol=='shuffled' and band=='full' and window=='imagined' and n==14").groupby(["task","family"]):
        if set(group.reference) == {"v4","v5"}:
            minimum = max({"phoneme":28.2,"word":40.2}[task], group.baseline.max()+10)
            actual = group.edited.iloc[0]
            decision.append((task,family,minimum,actual,actual>=minimum))
    atomic_csv(pd.DataFrame(decision, columns=["task","family","required","actual","passed"]),OUT/"targets.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--family", choices=["v4","v5","both"], default="both")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--overlap", action="store_true",
                        help="Overlap v4 CUDA training with the independent v5 fold evaluations.")
    args = parser.parse_args()
    if args.report:
        report()
        return
    if os.environ.get("EEG_SMOKE") == "1":
        raise ValueError("Unset EEG_SMOKE for real-data comparison")
    if not torch.cuda.is_available():
        raise RuntimeError("Use the EEG .venv-gpu interpreter")
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    v4.DEV, v4.AMP = "cuda", True
    v4.predict = partial(v4.predict, bs=8)
    groups, states = load_backbones()
    times = benchmark()
    verify_neural(states[int(groups["MM05"])])
    print(json.dumps(dict(device=torch.cuda.get_device_name(),torch=torch.__version__,
                          seconds=times, neural_backward="passed")), flush=True)
    if args.verify:
        return
    folds = manifest()
    manifest_path = OUT/"fold_manifest.csv"
    if manifest_path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(manifest_path), folds.reset_index(drop=True))
    else:
        atomic_csv(folds, manifest_path)
    meta = dict(torch=torch.__version__, code={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (Path(__file__), HERE/"eeg_jepa_4.py", HERE/"eeg_jepa_5.py")})
    spec = OUT/"run_spec.json"
    if spec.exists() and json.loads(spec.read_text()) != meta:
        raise RuntimeError("Run specification changed. Use a fresh output directory.")
    spec.write_text(json.dumps(meta,indent=2))
    families = ["v5","v4"] if args.family == "both" else [args.family]
    for family in families:
        if not any((OUT / family).glob("*/*/*/*/*/*.npz")):
            evaluate(family, folds, times, groups, states, [("shuffled","full","imagined")], first_only=True)
    # Only one worker per family: the original v4 and v5 modules have separate device globals.
    # A single process shares the CUDA context and the immutable manifest on 16 GB hosts.
    workers = len(families) if args.overlap else 1
    print(f"Evaluation started with {workers} worker(s): {', '.join(families)}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for condition in (("shuffled","full","imagined"), ("shuffled","full","rest"),
                          ("blocked","full","imagined"), ("blocked","full","rest"),
                          ("shuffled","low","imagined"), ("shuffled","low","rest")):
            jobs = [executor.submit(evaluate, family, folds, times, groups, states, [condition])
                    for family in families]
            for job in jobs:
                job.result()
            report()


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
