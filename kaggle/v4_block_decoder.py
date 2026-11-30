"""Fit frozen transfer readouts, or decode a known Kara One phoneme or word block."""
import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from standard_compare import DATA, OUT, ROOT, SIZES, atomic_csv, load_backbones, v4
from v4_frozen_compare import cache_signature, project, response, ridge
from v4_phoneme_decoder import (MODELS, PHONEMES, encode, encoder, ensure_checkpoint,
                               predict as predict_geometry, reorder, save_readout)


LABELS = {'phoneme': PHONEMES, 'word': np.asarray(['gnaw', 'knew', 'pat', 'pot'])}
ALPHA = .01


def task_rows(features, task):
    lo, hi = SIZES[task]
    return np.flatnonzero(features['valid'] & (features['labels'] >= lo) & (features['labels'] < hi))


def source_prior(data, subject, task):
    lo, hi = SIZES[task]
    features, responses, weights = [], [], []
    for person, sample in data.items():
        if person == subject:
            continue
        train = task_rows(sample, task)
        targets, weight = response(sample['labels'][train] - lo, hi-lo)
        features.append(project(sample, train, train))
        responses.append(targets)
        weights.append(weight)
    return ridge(np.concatenate(features), np.concatenate(responses),
                 np.concatenate(weights) / len(weights), ALPHA)


def fit_target(path, subject, group, digest, d, task, train, prior):
    lo, hi = SIZES[task]
    x = project(d, train, train)
    y, weight = response(d['labels'][train] - lo, hi-lo)
    coef = prior + ridge(x, y - x @ prior, weight, ALPHA)
    center, scale = [], []
    for key in ['eeg', 'cov']:
        raw = d[key][train]
        mean = raw.mean(axis=0, dtype=np.float64).astype(np.float32)
        centered = raw-mean
        squared = np.einsum('ij,ij->', centered, centered, dtype=np.float64)
        center.append(mean)
        scale.append(max(np.sqrt(2 * squared / len(train)), 1.e-8))
    save_readout(path, version=1, subject=subject, task=task, group=group,
                 checkpoint_hash=digest, channels=d['channels'], classes=LABELS[task],
                 train_trials=train, token_center=center[0], cov_center=center[1],
                 scale=scale, coef=coef)


def predict_transfer(models, path, x, names, fs, device):
    with np.load(path, allow_pickle=False) as head:
        if int(head['version']) != 1:
            raise ValueError('Unsupported transfer readout version')
        channels = head['channels'].tolist()
        x = reorder(x, names, channels, fs)
        checkpoint = models / 'backbones' / f"jepa_backbone_g{int(head['group'])}.pt"
        net = encoder(checkpoint, str(head['checkpoint_hash']), channels, device)
        v4.DEV = 'cpu'
        eye = torch.eye(len(channels), dtype=torch.float64)
        rows = []
        for start in range(0, len(x), 4):
            batch = x[start:start+4]
            eeg = encode(batch, channels, net, device)
            cov = v4.covs_of(torch.as_tensor(batch, dtype=torch.float32))
            tangent = v4.tangent(cov.double(), eye).float().numpy().reshape(len(batch), -1)
            token_x = (eeg - head['token_center']) / float(head['scale'][0])
            cov_x = (tangent - head['cov_center']) / float(head['scale'][1])
            rows.append(np.column_stack((token_x, cov_x)) @ head['coef'])
        scores = np.concatenate(rows)
        if not np.isfinite(scores).all():
            raise ValueError('Invalid transfer scores')
        return scores, head['classes']


def train_and_check(models, device):
    groups, _ = load_backbones()
    people = sorted(groups.index)
    manifest = pd.read_csv(OUT / 'fold_manifest.csv').query("protocol == 'blocked' and repeat == 0 and fold == 0")
    records = []
    for group in sorted(groups.unique()):
        data = {}
        _, digest = ensure_checkpoint(models, group)
        for person in people:
            path = ROOT / 'frozen_v4_results/features/imagined' / f'g{group}' / f'{person}-{cache_signature(person, group)}.npz'
            with np.load(path, allow_pickle=False) as d:
                data[person] = {k: d[k] for k in ('eeg', 'cov', 'labels', 'valid', 'channels')}
        for person in sorted(groups[groups == group].index):
            with np.load(DATA / f'karaone3_{person}.npz', allow_pickle=False) as cache:
                raw, names = cache['X'][:, :, 128:640], cache['ch']
            for task in LABELS:
                d = data[person]
                np.testing.assert_array_equal(names, d['channels'])
                prior = source_prior(data, person, task)
                split = manifest[(manifest.subject == person) & (manifest.task == task)]
                tr, te = [split.loc[split.role == role, 'trial'].to_numpy() for role in ('train', 'test')]
                assert len(te) and len(tr) and not np.intersect1d(tr, te).size
                with tempfile.TemporaryDirectory() as scratch:
                    check = Path(scratch) / 'check.npz'
                    fit_target(check, person, group, digest, d, task, tr, prior)
                    scores, _ = predict_transfer(models, check, raw[te], names, 128, device)
                archived = pd.read_csv(ROOT / 'frozen_v4_results/blocked/imagined' / f'{person}_{task}.csv')
                reference = archived.query('repeat == 0 and fold == 0').set_index('trial').loc[te]
                np.testing.assert_array_equal(reference.truth, d['labels'][te] - SIZES[task][0])
                np.testing.assert_array_equal(scores.argmax(1), reference.transfer)
                train = task_rows(d, task)
                path = models / 'transfer' / f'{person}_{task}.npz'
                fit_target(path, person, group, digest, d, task, train, prior)
                records.append([person, group, task, len(train), len(tr), len(te), len(te)])
                print(f'Fitted {person} {task}. Raw held-out matches {len(te)}/{len(te)}.', flush=True)
    audit = pd.DataFrame(records, columns=['subject','group','task','final_fit_trials','fold_train','fold_test','raw_matches'])
    assert len(audit) == 28
    atomic_csv(audit, models / 'transfer/parity.csv')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', type=Path, default=MODELS)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda' if torch.cuda.is_available() else 'cpu')
    commands = p.add_subparsers(dest='command', required=True)
    commands.add_parser('train-transfer')
    pred = commands.add_parser('predict')
    pred.add_argument('--subject', required=True)
    pred.add_argument('--task', choices=LABELS, required=True)
    pred.add_argument('--readout', choices=['primary','transfer'], default='primary',
                      help='Primary uses multiband LDA for phonemes. Transfer uses the older frozen ridge for phonemes. Both use transfer for words.')
    pred.add_argument('--input', type=Path, required=True)
    pred.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if args.command == 'train-transfer':
            return train_and_check(args.models, args.device)
        if args.subject not in {f.stem for f in (args.models / 'participants').glob('*.npz')}:
            p.error('No fitted readout for the requested participant')
        geometry = args.task == 'phoneme' and args.readout == 'primary'
        with np.load(args.input, allow_pickle=False) as source:
            if geometry:
                out, labels = predict_geometry(args.models, args.models / 'participants' / f'{args.subject}.npz',
                                               source['x'], source['ch'], source['fs'], args.device)
            else:
                out, labels = predict_transfer(args.models, args.models / 'transfer' / f'{args.subject}_{args.task}.npz',
                                               source['x'], source['ch'], source['fs'], args.device)
        result = pd.DataFrame(out, columns=[('prob_' if geometry else 'score_') + s for s in labels])
        result.insert(0, 'prediction', labels[out.argmax(axis=1)])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_csv(result, args.output)


if __name__ == '__main__':
    main()
