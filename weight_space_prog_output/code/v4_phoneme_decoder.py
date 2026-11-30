"""Fit and run the fixed frozen JEPA / tangent-LDA phoneme decoder on Kara One EEG."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from threadpoolctl import threadpool_limits

from standard_compare import DATA, INPUT, OUT, ROOT, atomic_csv, load_backbones, v4, v5
from v4_frozen_compare import cache_signature
from v4_frozen_phoneme_probe import EEG_SHARE


PHONEMES = np.array(["/diy/", "/iy/", "/m/", "/n/", "/piy/", "/tiy/", "/uw/"])
MODELS = ROOT / "results" / "v4_frozen_phoneme_decoder"


def save_readout(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def ensure_checkpoint(models, group):
    name = f"jepa_backbone_g{group}.pt"
    with ZipFile(INPUT / "v4-std" / "results.zip") as archive:
        data = archive.read(name)
    target = models / "backbones" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file() or target.read_bytes() != data:
        tmp = target.with_suffix(".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, target)
    return target, hashlib.sha256(data).hexdigest()


def encoder(checkpoint, expected_hash, channels, device):
    data = checkpoint.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"Incorrect backbone checkpoint: {checkpoint}")
    model = v4.Backbone(128, 4, 4, len(channels))
    model.load_state_dict(torch.load(io.BytesIO(data), map_location="cpu", weights_only=True))
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def encode(x, channels, model, device):
    ids = torch.tensor([sorted(channels).index(c) for c in channels], device=device)
    batches = []
    for start in range(0, len(x), 4):
        batch = torch.as_tensor(x[start:start+4], dtype=torch.float32, device=device)
        crops = []
        for offset in (0, 64, 128):
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                z, (nch, ntime) = model(batch[:, :, offset:offset+384], ids)
            crops.append(z.float().reshape(len(batch), nch, ntime, -1).mean(2).cpu().numpy())
        batches.append(np.mean(crops, axis=0).reshape(len(batch), -1))
    return np.concatenate(batches)


def band_covariances(x, device):
    v5.DEV = device
    return v5.band_covs(x, bs=4)[:, [v5.BI[b] for b in v5.FINE]].cpu()


def tangent_vectors(covariances, inverse_root):
    # Reuse the notebook's symmetric-matrix representation with the fitted training reference.
    eigenvalues, eigenvectors = torch.linalg.eigh(inverse_root @ covariances @ inverse_root)
    logarithm = (eigenvectors * torch.log(eigenvalues.clamp_min(1e-12)).unsqueeze(-2)
                 ) @ eigenvectors.transpose(-1, -2)
    n = logarithm.shape[-1]
    i, j = torch.triu_indices(n, n)
    weights = torch.where(i == j, 1., np.sqrt(2.0)).to(logarithm.dtype)
    return (logarithm[..., i, j] * weights).reshape(len(covariances), -1).numpy()


def compact_lda(features, y, neural=False):
    """Fold the training-only principal-component projection and mean into seven affine scores."""
    features = np.asarray(features, dtype=np.float64)
    mean = features.mean(axis=0)
    centered = features - mean
    if neural:
        gram = centered @ centered.T
        e, basis = np.linalg.eigh(gram)
        keep = e > e[-1] * 1e-11
        u, scales = basis[:, keep], np.sqrt(e[keep])
        projected = u * scales
        directions = (centered.T @ u) / scales
    else:
        _, scales, vt = np.linalg.svd(centered, full_matrices=False)
        directions = vt[scales > scales[0] * 1e-9].T
        projected = centered @ directions
    priors = np.full(len(PHONEMES), 1 / len(PHONEMES)) if neural else None
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=priors)
    lda.fit(projected, y)
    np.testing.assert_array_equal(lda.classes_, np.arange(len(PHONEMES)))
    weights = directions @ lda.coef_.T
    intercept = lda.intercept_ - mean @ weights
    np.testing.assert_allclose(softmax(features @ weights + intercept, axis=1),
                               lda.predict_proba(projected), atol=1e-8)
    return weights, intercept


def source(subject):
    with np.load(DATA / f"karaone3_{subject}.npz") as data:
        return data["X"][:, :, 128:640], data["ch"].tolist(), data["y"], data["rest_ok"]


def fit(models, group, subject, x, channels, labels, train, destination, device, use_cache):
    train = np.asarray(train)
    if np.unique(train).size != train.size:
        raise ValueError("Duplicate training trial ID")
    np.testing.assert_array_equal(np.unique(labels[train]), np.arange(len(PHONEMES)))
    checkpoint, digest = ensure_checkpoint(models, group)
    train_x = np.ascontiguousarray(x[train])
    cache = (ROOT / "frozen_v4_results" / "features" / "imagined" / f"g{group}"
             / f"{subject}-{cache_signature(subject, group)}.npz")
    if use_cache and cache.is_file():
        with np.load(cache) as input_cache:
            np.testing.assert_array_equal(input_cache["channels"], channels)
            np.testing.assert_array_equal(input_cache["labels"][train], labels[train])
            tokens = input_cache["eeg"][train]
    else:
        tokens = encode(train_x, channels, encoder(checkpoint, digest, channels, device), device)
    neural_w, neural_b = compact_lda(tokens, labels[train], neural=True)
    cov = band_covariances(train_x, device)
    inverse_root = v5.isqrtm(cov.mean(0))
    cov_w, cov_b = compact_lda(tangent_vectors(cov, inverse_root), labels[train])
    save_readout(destination, version=1, subject=subject, group=group, classes=PHONEMES,
                 channels=channels, train_trials=train, checkpoint_hash=digest, eeg_share=EEG_SHARE,
                 reference=inverse_root.numpy(), neural_w=neural_w, neural_b=neural_b,
                 cov_w=cov_w, cov_b=cov_b)


def reorder(x, names, expected, fs):
    if np.asarray(fs).ndim != 0 or float(fs) != 128:
        raise ValueError("Expected scalar fs=128 Hz")
    if x.ndim != 3 or x.shape[1:] != (len(expected), 512) or not len(x):
        raise ValueError(f"Expected a nonempty array shaped trials x {len(expected)} x 512")
    names = [str(n).strip().upper() for n in names]
    if len(names) != len(expected) or set(names) != set(expected):
        raise ValueError("Channel names differ from the participant montage or contain duplicates")
    if not np.issubdtype(x.dtype, np.floating) or not np.isfinite(x).all():
        raise ValueError("Expected finite floating-point cache-scaled EEG")
    return np.ascontiguousarray(x[:, [names.index(n) for n in expected]])


def predict(models, readout, x, names, fs, device):
    with np.load(readout, allow_pickle=False) as model:
        if int(model["version"]) != 1:
            raise ValueError("Unsupported readout version")
        channels = model["channels"].tolist()
        x = reorder(x, names, channels, fs)
        checkpoint = models / "backbones" / f"jepa_backbone_g{int(model['group'])}.pt"
        network = encoder(checkpoint, str(model["checkpoint_hash"]), channels, device)
        output = []
        for start in range(0, len(x), 32):
            batch = x[start:start+32]
            neural = encode(batch, channels, network, device)
            pn = softmax(neural @ model["neural_w"] + model["neural_b"], axis=1)
            cov = band_covariances(batch, device)
            features = tangent_vectors(cov, torch.from_numpy(model["reference"]))
            pc = softmax(features @ model["cov_w"] + model["cov_b"], axis=1)
            share = float(model["eeg_share"])
            output.append(share * pn + (1 - share) * pc)
        prob = np.concatenate(output)
        np.testing.assert_allclose(prob.sum(1), 1., atol=1e-8)
        return prob, model["classes"]


def verify(args, device, groups):
    subject = args.subject
    manifest = pd.read_csv(OUT / "fold_manifest.csv")
    fold = manifest.query("subject == @subject and task == 'phoneme' and protocol == 'shuffled'"
                          " and repeat == 0 and fold == 0")
    train = fold.query("role == 'train'").trial.to_numpy()
    test = fold.query("role == 'test'").trial.to_numpy()
    assert train.size and test.size and not np.intersect1d(train, test).size
    x, channels, y, valid = source(subject)
    assert valid[np.r_[train, test]].all()
    folder = args.models / "verification"
    readout = folder / f"{subject}_shuffled_0_0.npz"
    fit(args.models, int(groups[subject]), subject, x, channels, y, train, readout, device, False)
    # Feed label-free, channel-permuted trial data through exactly the public prediction path.
    order = np.random.default_rng(43).permutation(len(channels))
    p, _ = predict(args.models, readout, x[test][:, order], np.asarray(channels)[order], 128, device)
    cached = pd.read_csv(args.benchmark)
    cached = cached.query("subject == @subject and protocol == 'shuffled' and window == 'imagined'"
                          " and repeat == 0 and fold == 0").set_index("trial").loc[test]
    expected = cached[[f"p{i}" for i in range(len(PHONEMES))]].to_numpy()
    np.testing.assert_array_equal(cached.truth, y[test])
    np.testing.assert_array_equal(p.argmax(1), expected.argmax(1))
    np.testing.assert_allclose(p, expected, rtol=0, atol=2e-3)
    report = dict(subject=subject, protocol="shuffled", repeat=0, fold=0,
                  train=len(train), test=len(test), max_abs_probability_error=float(abs(p-expected).max()),
                  mean_abs_probability_error=float(abs(p-expected).mean()),
                  argmax_matches=int((p.argmax(1) == expected.argmax(1)).sum()),
                  permuted_channel_order=True, device=device)
    (folder / "parity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--device", choices=("cuda", "cpu"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--subject", default="all")
    train.add_argument("--reencode", action="store_true", help="Recompute cached JEPA training features")
    verify_parser = commands.add_parser("verify")
    verify_parser.add_argument("--subject", default="MM05")
    verify_parser.add_argument("--benchmark", type=Path, required=True)
    pred = commands.add_parser("predict")
    pred.add_argument("--subject", required=True)
    pred.add_argument("--input", type=Path, required=True, help="NPZ with x, ch and fs arrays")
    pred.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.subject != "all" and args.subject not in v5.KO_SUBJ:
        parser.error("Unknown Kara One participant")
    with threadpool_limits(limits=2):
        torch.set_num_threads(2)
        if args.command == "predict":
            with np.load(args.input, allow_pickle=False) as data:
                prob, classes = predict(args.models, args.models / "participants" / f"{args.subject}.npz",
                                        data["x"], data["ch"], data["fs"], device)
            frame = pd.DataFrame(prob, columns=classes)
            frame.insert(0, "phoneme", classes[prob.argmax(1)])
            args.output.parent.mkdir(parents=True, exist_ok=True)
            atomic_csv(frame, args.output)
            return
        groups, _ = load_backbones()
        if args.command == "verify":
            verify(args, device, groups)
            return
        subjects = sorted(groups.index) if args.subject == "all" else [args.subject]
        for subject in subjects:
            x, channels, y, valid = source(subject)
            train = np.flatnonzero(valid & (y >= 0) & (y < len(PHONEMES)))
            path = args.models / "participants" / f"{subject}.npz"
            fit(args.models, int(groups[subject]), subject, x, channels, y, train, path,
                device, not args.reencode)
            print(f"Fitted {subject} on {len(train)} trials -> {path}", flush=True)


if __name__ == "__main__":
    main()
