"""Nested tuning of the personal ridge readout on the saved, full-band v4 features."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "experiment_inputs/inputs"
FROZEN = ROOT / "frozen_v4_results"
KEYS = ["subject", "task", "repeat", "fold", "trial"]
ARMS = ["tuned", "fixed", "eeg_only", "cov_only", "transfer"]
SIZES = {"phoneme": (0, 7), "word": (7, 11)}
DEFAULT = (.5, .01)
# Break ties by Manhattan distance in grid steps. Within a distance, retain
# the baseline feature weight first, then the lower weight and lower penalty.
GRID = sorted(((w, a) for w in (.1, .5, .9) for a in (.001, .01, .1)),
              key=lambda p: (int(p[0] != .5) + int(p[1] != .01), p[0] != .5, p))


def normalized_blocks(raw, train, rows):
    """Center on training trials and normalize each block to unit mean squared norm."""
    blocks = []
    for gram in raw:
        row_mean = gram[:, train].mean(axis=1)
        mean_norm = row_mean[train].mean()
        scale_sq = max(gram[train, train].mean() - mean_norm, 5e-17)
        centered = gram[np.ix_(rows, train)] - row_mean[rows, None] - row_mean[None, train] + mean_norm
        blocks.append(centered / scale_sq)
    return blocks


def predict_grid(raw, train, test, y, k, configs):
    # The training-training and test-training kernel blocks share train-only statistics.
    eeg, cov = normalized_blocks(raw, train, np.r_[train, test])
    n = len(train)
    counts = np.bincount(y, minlength=k)
    if (counts == 0).any():
        raise ValueError("Missing class in training fold")
    sw = 1 / np.sqrt(k * counts[y])
    targets = sw[:, None] * (np.eye(k)[y] - 1 / k)
    output = []
    for weight, alpha in configs:
        gram = weight * eeg + (1 - weight) * cov
        system = gram[:n] * np.outer(sw, sw)
        system.flat[::n+1] += alpha
        coeff = solve(system, targets, assume_a="pos", check_finite=False)
        scores = gram[n:] @ (sw[:, None] * coeff)
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite ridge score")
        output.append(scores.argmax(axis=1))
    return np.asarray(output)


def score_fold(raw, labels, train, test, lo, hi, repeat, fold):
    y = labels[train] - lo
    k = hi - lo
    if np.bincount(y, minlength=k).min() < 4:
        raise ValueError("Need all classes in every stratified inner validation fold")
    seed = int(np.random.SeedSequence([2026, repeat, fold]).generate_state(1)[0])
    split = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    oof = np.full((len(GRID), len(train)), -1, dtype=int)
    for inner_train, inner_test in split.split(train, y):
        oof[:, inner_test] = predict_grid(raw, train[inner_train], train[inner_test],
                                           y[inner_train], k, GRID)
    if np.any(oof == -1):
        raise ValueError("Incomplete inner coverage")
    recalls = np.column_stack([(oof[:, y == c] == c).mean(axis=1) for c in range(k)])
    bacc = recalls.mean(axis=1)
    choice = np.flatnonzero(np.isclose(bacc, bacc.max(), rtol=0, atol=1e-12))[0]
    selected = GRID[choice]
    pred = predict_grid(raw, train, test, y, k, [selected, DEFAULT, (1., .01), (0., .01)])
    return pred, (seed, *selected, bacc[choice], bacc[0])


def summarize(predictions):
    group = ["protocol", "window", "task", "subject", "repeat"]
    hits = predictions[ARMS].eq(predictions.truth, axis=0).mul(100)
    recalls = pd.concat([predictions[group + ["truth"]], hits], axis=1).groupby(group + ["truth"])[ARMS].mean()
    subjects = recalls.groupby(level=group).mean().groupby(level=group[:-1]).mean()
    rows = []
    for condition, g in subjects.groupby(level=group[:-2]):
        delta = (g.tuned - g.fixed).to_numpy()
        boot = np.random.default_rng(2026).choice(delta, (50000, len(delta))).mean(axis=1)
        rows.append((*condition, len(g), *g.mean(), delta.mean(), *np.quantile(boot,[.025,.975])))
    return subjects, pd.DataFrame(rows, columns=group[:3] + ["subjects"] + ARMS +
                                  ["delta_tuned_fixed_points", "ci_low", "ci_high"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = pd.read_csv(ROOT / "standard_results/fold_manifest.csv")
    prior_script = Path(__file__).with_name("v4_frozen_compare.py")
    feature_hash = hashlib.sha256(prior_script.read_bytes()).hexdigest()[:12]
    with ZipFile(INPUTS / "v4-std/results.zip") as z:
        logs = pd.read_csv(z.open("results.csv"))
        groups = logs.query("model=='jepa-cov' and window=='imagined'").set_index("subject").group
        checksums = {i: z.getinfo(f"jepa_backbone_g{i}.pt").CRC for i in range(3)}
    if len(groups) != 14 or set(groups.index) != set(manifest.subject):
        raise ValueError("Participant/group mismatch")
    predictions, configs = [], []
    for window in ["imagined", "rest"]:
        for person, group in groups.items():
            cache = INPUTS / "karaone-cache/cache" / f"karaone3_{person}.npz"
            meta = cache.stat()
            sig = f"{feature_hash}-{meta.st_size}-{meta.st_mtime_ns}-{checksums[group]:x}"
            path = FROZEN / "features" / window / f"g{group}" / f"{person}-{sig}.npz"
            with np.load(path, allow_pickle=False) as d:
                labels, valid = d["labels"], d["valid"]
                raw = []
                for block in ["eeg", "cov"]:
                    x = np.asarray(d[block], dtype=np.float64)
                    raw.append(x @ x.T)
                del x
            with np.load(cache, allow_pickle=False) as d:
                np.testing.assert_array_equal(labels, d["y"])
                np.testing.assert_array_equal(valid, d["rest_ok"])
            for (protocol, task), spec in manifest[manifest.subject.eq(person)].groupby(["protocol", "task"]):
                lo, hi = SIZES[task]
                rows = []
                for (repeat, fold), subset in spec.groupby(["repeat", "fold"]):
                    train = subset.loc[subset.role.eq("train"), "trial"].to_numpy()
                    test = subset.loc[subset.role.eq("test"), "trial"].to_numpy()
                    combined = np.r_[train, test]
                    if len(np.unique(combined)) != len(combined) or not np.all(valid[combined]):
                        raise ValueError("Overlapping or invalid trials")
                    pred, cfg = score_fold(raw, labels, train, test, lo, hi, repeat, fold)
                    rows.extend((person, task, repeat, fold, trial, labels[trial]-lo, *row)
                                for trial, row in zip(test, pred.T))
                    configs.append((window, protocol, person, task, repeat, fold, *cfg))
                part = pd.DataFrame(rows, columns=KEYS + ["truth"] + ARMS[:-1])
                source = pd.read_csv(FROZEN / protocol / window / f"{person}_{task}.csv")
                checked = part.merge(source, on=KEYS, how="outer", validate="one_to_one",
                                     indicator=True, suffixes=("", "_saved"))
                if not checked["_merge"].eq("both").all():
                    raise ValueError("Mismatch in trial coverage with original frozen model")
                np.testing.assert_array_equal(checked.truth, checked.truth_saved)
                np.testing.assert_array_equal(checked.fixed, checked.personal)
                predictions.append(checked[KEYS + ["truth"] + ARMS].assign(window=window, protocol=protocol))
    data = pd.concat(predictions, ignore_index=True)
    choices = pd.DataFrame(configs, columns=["window", "protocol", *KEYS[:-1], "inner_seed",
                                             "eeg_weight", "alpha", "inner_bacc", "fixed_inner_bacc"])
    subjects, summary = summarize(data)
    args.out.mkdir(exist_ok=True, parents=True)
    data.to_csv(args.out / "predictions.csv", index=False)
    choices.to_csv(args.out / "choices.csv", index=False)
    subjects.to_csv(args.out / "participants.csv")
    summary.to_csv(args.out / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
