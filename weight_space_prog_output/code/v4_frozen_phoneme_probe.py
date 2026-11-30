"""Frozen JEPA phoneme probe with a six-band, training-referenced covariance readout.

The 20:80 probability mixture, class priors, and both readouts are fixed. The
target participant's train IDs alone fit each head, independently in every fold.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from threadpoolctl import threadpool_limits

from standard_compare import DATA, OUT, ROOT, atomic_csv, load_backbones, v5
from v4_frozen_compare import cache_signature


CLASSES = 7
EEG_SHARE = 0.20
CONDITIONS = {("shuffled", "imagined"): "primary", ("shuffled", "rest"): "rest",
              ("blocked", "imagined"): "blocked-imagined", ("blocked", "rest"): "blocked-rest"}


def neural_readout(gram, train, test, labels):
    """Shrinkage LDA in the non-singular principal component span of training only."""
    ktr = gram[np.ix_(train, train)]
    kte = gram[np.ix_(test, train)]
    mean = ktr.mean(axis=0)
    ktr = ktr - mean - mean[:, None] + mean.mean()
    kte = kte - mean - kte.mean(axis=1, keepdims=True) + mean.mean()
    eigenvalues, basis = np.linalg.eigh(ktr)
    keep = eigenvalues > eigenvalues[-1] * 1e-11
    scales = np.sqrt(eigenvalues[keep])
    basis = basis[:, keep]
    ztr = basis * scales
    zte = (kte @ basis) / scales
    model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto",
                                       priors=np.full(CLASSES, 1 / CLASSES))
    model.fit(ztr, labels[train])
    np.testing.assert_array_equal(model.classes_, np.arange(CLASSES))
    return model.predict_proba(zte)


def raw_covariance(subject, window, train, test, labels):
    """Independently reproduce the cached v5 ts-lda component from source EEG."""
    with np.load(DATA / f"karaone3_{subject}.npz") as cache:
        x = cache["X"][:, :, 128:640] if window == "imagined" else cache["rest"][:, :, -512:]
    v5.DEV = "cuda" if torch.cuda.is_available() else "cpu"
    cov = v5.band_covs(x).cpu()
    v5.DEV = "cpu"
    features = v5.ts_feats(cov, train, v5.FINE)
    return v5.lda(features[train], labels[train], features[test], CLASSES)


def evaluate(manifest, groups, device, verify_component):
    results = []
    verified = False
    for window in ("imagined", "rest"):
        for subject, person in manifest.groupby("subject"):
            group = int(groups[subject])
            path = (ROOT / "frozen_v4_results" / "features" / window / f"g{group}"
                    / f"{subject}-{cache_signature(subject, group)}.npz")
            with np.load(path) as data:
                tokens = torch.as_tensor(data["eeg"], device=device, dtype=torch.float64)
                gram = (tokens @ tokens.T).cpu().numpy()
                labels, valid = data["labels"], data["valid"]
                del tokens
            for (protocol, repeat, fold), split in person.groupby(["protocol", "repeat", "fold"]):
                train = split.loc[split.role == "train", "trial"].to_numpy()
                test = split.loc[split.role == "test", "trial"].to_numpy()
                ids = np.r_[train, test]
                assert np.unique(ids).size == ids.size and valid[ids].all()
                assert np.all((labels[ids] >= 0) & (labels[ids] < CLASSES))
                neural = neural_readout(gram, train, test, labels)
                component = (OUT / "v5" / protocol / "full" / window / subject / "phoneme"
                             / f"{repeat}-{fold}.npz")
                with np.load(component) as cached:
                    np.testing.assert_array_equal(cached["inner_trial"], train)
                    np.testing.assert_array_equal(cached["trial"], test)
                    np.testing.assert_array_equal(cached["label"], labels[test])
                    names = list(cached["member_names"])
                    cov = cached["members"][names.index("ts-lda")]
                if verify_component and not verified:
                    check = raw_covariance(subject, window, train, test, labels)
                    np.testing.assert_allclose(cov, check, atol=1e-4, rtol=1e-3)
                    print(f"Recomputed raw covariance posterior for {subject} {protocol} "
                          f"{repeat}-{fold}, max absolute difference {np.max(abs(cov-check)):.2g}",
                          flush=True)
                    verified = True
                posterior = EEG_SHARE * neural + (1 - EEG_SHARE) * cov
                np.testing.assert_allclose(posterior.sum(axis=1), 1, atol=1e-7)
                assert np.isfinite(posterior).all()
                rows = pd.DataFrame(posterior, columns=[f"p{k}" for k in range(CLASSES)])
                results.append(rows.assign(protocol=protocol, window=window, subject=subject,
                                           repeat=repeat, fold=fold, trial=test, truth=labels[test],
                                           hybrid=posterior.argmax(1), neural=neural.argmax(1),
                                           covariance=cov.argmax(1)))
        print(f"Evaluated {window} for {len(groups)} participants", flush=True)
    return pd.concat(results, ignore_index=True)


def summarize(predictions, archives):
    methods = ["hybrid", "neural", "covariance"]
    repeat_rows = []
    keys = ["protocol", "window", "subject", "repeat"]
    for ids, rows in predictions.groupby(keys):
        assert rows.trial.is_unique and rows.fold.nunique() == 5 and rows.truth.nunique() == CLASSES
        scores = [100 * rows[m].eq(rows.truth).groupby(rows.truth).mean().mean() for m in methods]
        repeat_rows.append((*ids, *scores))
    repeat = pd.DataFrame(repeat_rows, columns=[*keys, *methods])
    people = repeat.groupby(keys[:-1], as_index=False)[methods].mean()
    participants, summaries = [], []
    for (protocol, window), tag in CONDITIONS.items():
        scores = people.query("protocol == @protocol and window == @window").copy()
        original = pd.read_csv(archives / tag / "participants.csv").query("task == 'phoneme'")
        frozen = pd.read_csv(ROOT / "frozen_v4_results" / protocol / window / "participants.csv")
        scores = scores.merge(original[["subject", "original", "bias_edit"]], validate="one_to_one")
        scores = scores.merge(frozen.query("task == 'phoneme'")[["subject", "personal", "transfer"]],
                              validate="one_to_one")
        assert len(scores) == 14
        participants.append(scores)
        s = scores.drop(columns=["protocol", "window", "subject"]).mean().to_dict()
        samples = np.random.default_rng(42).integers(0, len(scores), (20000, len(scores)))
        for other in ("original", "bias_edit", "personal", "transfer", "covariance"):
            diff = (scores.hybrid - scores[other]).to_numpy()
            s[f"delta_{other}"] = diff.mean()
            s[f"lo_{other}"], s[f"hi_{other}"] = np.percentile(diff[samples].mean(axis=1), [2.5, 97.5])
        trials = predictions.query("protocol == @protocol and window == @window")
        summaries.append(dict(protocol=protocol, window=window, **s, n=len(trials),
                              changed_from_covariance=int(trials.hybrid.ne(trials.covariance).sum())))
    return pd.concat(participants, ignore_index=True), pd.DataFrame(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, required=True,
                        help="Directory containing prior v4 edit results by condition")
    parser.add_argument("--verify-component", action="store_true",
                        help="Recompute the first cached covariance posterior from raw trials")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Frozen-token Gram matrix device = {device}; JEPA probability share = {EEG_SHARE}",
          flush=True)
    manifest = pd.read_csv(OUT / "fold_manifest.csv").query("task == 'phoneme'")
    groups, _ = load_backbones()
    assert len(groups) == 14 and set(groups.index) == set(manifest.subject)
    with threadpool_limits(limits=2):
        torch.set_num_threads(2)
        predictions = evaluate(manifest, groups, device, args.verify_component)
    participants, summary = summarize(predictions, args.baselines)
    for name, frame in (("predictions", predictions), ("participants", participants),
                        ("summary", summary)):
        atomic_csv(frame, args.out / f"{name}.csv")
    print(summary[["protocol", "window", "hybrid", "covariance", "neural", "personal",
                   "bias_edit", "changed_from_covariance"]].to_string(index=False))


if __name__ == "__main__":
    main()
