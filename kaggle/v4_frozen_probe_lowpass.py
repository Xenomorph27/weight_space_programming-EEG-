"""Evaluate the fixed v4 frozen phoneme probe after removing frequencies >=30 Hz."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from standard_compare import DATA, OUT, atomic_csv, load_backbones, v4, v5
from v4_frozen_phoneme_probe import CLASSES, EEG_SHARE, neural_readout


def low_pass(x):
    spectrum = np.fft.rfft(x.astype(np.float32), axis=-1)
    spectrum[..., np.fft.rfftfreq(512, 1/128) >= 30] = 0
    return np.fft.irfft(spectrum, n=512, axis=-1).astype(np.float32)


@torch.inference_mode()
def neural_gram(model, x, names):
    channels = torch.as_tensor([sorted(names).index(c) for c in names], device="cuda")
    features = []
    for i in range(0, len(x), 4):
        batch = torch.as_tensor(x[i:i+4], dtype=torch.float32, device="cuda")
        crops = []
        for offset in (0, 64, 128):
            with torch.autocast("cuda", dtype=torch.float16):
                tokens, (channels_n, patches) = model(batch[:, :, offset:offset+384], channels)
            vector = tokens.float().reshape(len(batch), channels_n, patches, -1).mean(2)
            crops.append(vector.cpu().numpy())
        features.append(np.mean(crops, axis=0).reshape(len(batch), -1))
    vectors = torch.as_tensor(np.concatenate(features), device="cuda", dtype=torch.float64)
    gram = (vectors @ vectors.T).cpu().numpy()
    if not np.isfinite(gram).all():
        raise ValueError("Nonfinite neural gram")
    return gram


def evaluate(person, window, spec, model, verify):
    with np.load(DATA / f"karaone3_{person}.npz", allow_pickle=False) as z:
        trials = np.flatnonzero(z["rest_ok"] & (z["y"] >= 0) & (z["y"] < CLASSES))
        labels, names = z["y"][trials], list(z["ch"])
        x = z["X"][:, :, 128:640] if window == "imagined" else z["rest"][:, :, -512:]
    np.testing.assert_array_equal(trials, np.unique(spec.trial))
    filtered = low_pass(x)
    gram = neural_gram(model, filtered[trials], names)
    covs, results = None, []
    for (repeat, fold), split in spec.groupby(["repeat", "fold"]):
        src_train = split.loc[split.role.eq("train"), "trial"].to_numpy()
        src_test = split.loc[split.role.eq("test"), "trial"].to_numpy()
        train, test = np.searchsorted(trials, src_train), np.searchsorted(trials, src_test)
        if np.intersect1d(train, test).size or len(test)+len(train) != len(trials):
            raise ValueError("Invalid shuffled split")
        neural = neural_readout(gram, train, test, labels)
        path = OUT / "v5/shuffled/low" / window / person / "phoneme" / f"{repeat}-{fold}.npz"
        cached = None
        if path.exists():
            with np.load(path) as data:
                np.testing.assert_array_equal(data["inner_trial"], src_train)
                np.testing.assert_array_equal(data["trial"], src_test)
                np.testing.assert_array_equal(data["label"], labels[test])
                cached = data["members"][list(data["member_names"]).index("ts-lda")]
        if cached is None or verify:
            # Match the original batched CUDA band covariance, then keep only
            # phoneme rows for CPU tangent projection with a train-only reference.
            if covs is None:
                v5.DEV = "cuda"
                covs = v5.band_covs(filtered)[trials].cpu()
                v5.DEV = "cpu"
            feat = v5.ts_feats(covs, train, v5.FINE)
            cov = v5.lda(feat[train], labels[train], feat[test], CLASSES)
            if cached is not None:
                np.testing.assert_allclose(cached, cov, atol=1e-4, rtol=1e-3)
                print(f"Verified raw lowpass vs cached covariance for {person} {repeat}-{fold}, "
                      f"maximum difference {abs(cached-cov).max():.2g}", flush=True)
            verify = False
        else:
            cov = cached
        if cached is not None:
            cov = cached
        posterior = EEG_SHARE * neural + (1 - EEG_SHARE) * cov
        for prob in (neural, cov, posterior):
            if prob.shape != (len(test), CLASSES) or not np.isfinite(prob).all() or (prob < 0).any():
                raise ValueError("Invalid class probabilities")
            np.testing.assert_allclose(prob.sum(1), 1., atol=1e-7)
        rows = pd.DataFrame(posterior, columns=[f"p{i}" for i in range(CLASSES)])
        results.append(rows.assign(subject=person, task="phoneme", protocol="shuffled", window=window,
                                   repeat=repeat, fold=fold, trial=src_test, truth=labels[test],
                                   hybrid=posterior.argmax(1), neural=neural.argmax(1), covariance=cov.argmax(1)))
    return pd.concat(results, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--full", type=Path, required=True, help="Full-band v4 probe predictions.csv")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    groups, states = load_backbones()
    manifest = pd.read_csv(OUT / "fold_manifest.csv").query("task == 'phoneme' and protocol == 'shuffled'")
    assert len(groups) == 14 and set(groups.index) == set(manifest.subject)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(2)
    results = []
    for group, state in states.items():
        people = list(groups.index[groups == group])
        with np.load(DATA / f"karaone3_{people[0]}.npz") as z:
            model = v4.Backbone(128, 4, 4, len(z["ch"]))
        model.load_state_dict(state, strict=True)
        model.eval().requires_grad_(False).to("cuda")
        for person in people:
            spec = manifest.loc[manifest.subject.eq(person)]
            for window in ("imagined", "rest"):
                file = args.out / window / f"{person}.csv"
                file.parent.mkdir(exist_ok=True)
                if not file.exists():
                    result = evaluate(person, window, spec, model, person == groups.index[0] and window == "imagined")
                    atomic_csv(result, file)
                    print(f"Evaluated {person} {window}", flush=True)
                results.append(pd.read_csv(file))
        del model
    data = pd.concat(results, ignore_index=True)
    full = pd.read_csv(args.full).query("protocol=='shuffled'").rename(columns={"hybrid":"full_hybrid"})
    key = ["window", "subject", "repeat", "fold", "trial", "truth"]
    joined = data.merge(full[key + ["full_hybrid"]], how="outer", on=key, validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Mismatched full-band coverage")
    arms = ["hybrid", "neural", "covariance", "full_hybrid"]
    strata = ["window", "subject", "repeat"]
    for _, g in joined.groupby(strata):
        assert g.trial.is_unique and g.fold.nunique() == 5 and g.truth.nunique() == CLASSES
    correct = joined[arms].eq(joined.truth, axis=0).mul(100)
    scores = pd.concat([joined[strata+["truth"]], correct], axis=1).groupby(strata+["truth"])[arms].mean()
    subjects = scores.groupby(level=strata).mean().groupby(level=strata[:-1]).mean().reset_index()
    samples = np.random.default_rng(42).integers(0, 14, size=(20000, 14))
    summaries = []
    for window, people in subjects.groupby("window"):
        assert len(people) == 14
        diff = (people.hybrid - people.full_hybrid).to_numpy()
        summaries.append((window, int(data.window.eq(window).sum()), *people[arms].mean(), diff.mean(),
                          *np.percentile(diff[samples].mean(axis=1), [2.5, 97.5])))
    summary = pd.DataFrame(summaries, columns=["window", "n", *arms, "delta_low_full", "ci_low", "ci_high"])
    atomic_csv(joined.drop(columns="_merge"), args.out / "predictions.csv")
    atomic_csv(subjects, args.out / "participants.csv")
    atomic_csv(summary, args.out / "summary.csv")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
