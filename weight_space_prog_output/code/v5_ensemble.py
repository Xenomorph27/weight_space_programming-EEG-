"""Five equal-weight Kara One classifiers stored as affine maps with train-fitted references."""
import numpy as np
import torch
from scipy.special import softmax
from standard_compare import v5
from v4_phoneme_decoder import reorder


def covariances(x, device):
    v5.DEV = device
    return v5.band_covs(x, bs=64).cpu()


def features(c, reference):
    eigenvalues, basis = torch.linalg.eigh(reference @ c @ reference)
    logarithm = basis @ torch.diag_embed(torch.log(eigenvalues.clamp_min(1e-12))) @ basis.transpose(-1,-2)
    i, j = torch.triu_indices(c.shape[-1], c.shape[-1])
    weight = torch.where(i == j, 1.0, np.sqrt(2.0)).to(logarithm.dtype)
    vectors = (logarithm[..., i, j] * weight).numpy()
    out = {name: vectors[:, [v5.BI[b] for b in bands]].reshape(len(c), -1)
           for name, bands in v5.BANDSETS.items()}
    out["bp"] = v5.bp_feats(c)
    return out


def member_probabilities(prob_inputs, model):
    members = []
    for name in model['members']:
        x = prob_inputs[str(model[f'{name}_features'])]
        logits = x @ model[f'{name}_coef'] + model[f'{name}_intercept']
        members.append(softmax(logits, axis=1))
    return np.stack(members)


def predict(path, x, ch, fs, device):
    with np.load(path, allow_pickle=False) as model:
        x = reorder(x, ch, model["channels"].tolist(), fs)
        posterior = []
        for start in range(0, len(x), 16):
            c = covariances(x[start:start+16], device)
            f = features(c, torch.from_numpy(model["reference"]))
            posterior.append(member_probabilities(f, model).mean(0))
        return np.concatenate(posterior), model["classes"]
