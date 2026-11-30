"""Predict a known Kara One block using either packaged model family."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
from v4_block_decoder import predict_geometry, predict_transfer
from v5_ensemble import predict as predict_v5


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['v4','v5'], required=True)
    p.add_argument('--task', choices=['phoneme','word'], required=True)
    p.add_argument('--subject', required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    folder = ROOT / a.model
    if a.subject not in {f.stem for f in (ROOT/'v4/participants').glob('*.npz')}:
        p.error('Unknown participant ID')
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    prefix = 'prob_'
    with np.load(a.input, allow_pickle=False) as data, threadpool_limits(limits=2):
        inputs = data['x'], data['ch'], data['fs'], a.device
        if a.model == 'v5':
            scores, labels = predict_v5(folder/f'{a.subject}_{a.task}.npz', *inputs)
        elif a.task == 'phoneme':
            scores, labels = predict_geometry(folder, folder/'participants'/f'{a.subject}.npz', *inputs)
        else:
            scores, labels = predict_transfer(folder, folder/'transfer'/f'{a.subject}_word.npz', *inputs)
            prefix = 'score_'
    frame = pd.DataFrame(scores, columns=[prefix + s for s in labels])
    frame.insert(0, 'prediction', labels[scores.argmax(1)])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(a.output, index=False)


if __name__ == '__main__':
    main()
