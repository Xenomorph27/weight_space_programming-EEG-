# Weight-space programming: packaged Kara One v4 and v5 models

This folder holds:
- the weight-space programming study: output-weight edits and frozen readouts for the v4 and v5 decoders
- its paper: [`weight_space_changes_ieee.pdf`](weight_space_changes_ieee.pdf), with its source in [`.tex`](weight_space_changes_ieee.tex)
- the methods report: [`weight_space_changes.pdf`](weight_space_changes.pdf)
- inference code for the packaged per-participant models.

**Get the models.** The model files are too large for git and are published as a release. Download `best_v4_frozen.zip` and `best_v5_ensemble.zip` from the [`best-models` release](https://github.com/Xenomorph27/weight_space_programming-EEG-/releases/tag/best-models) (the same files are `wsp_v4_models.zip` and `wsp_v5_models.zip` in [`wsp-v1`](https://github.com/Xenomorph27/weight_space_programming-EEG-/releases/tag/wsp-v1)) and unzip both here, so that `v4/` and `v5/` sit next to `predict.py`. The same release has the per-fold held-out predictions (`wsp_heldout_predictions.zip`) behind every number in the paper.

## Results

Held-out balanced accuracy (%), 14 participants, 3 × 5 within-participant shuffled folds, imagined window. Chance is 14.29 for phonemes and 25 for words.

| Configuration | Phonemes | Words |
|---|---|---|
| v4 original hybrid | 16.58 | 28.49 |
| v4 branch scaling (weight edit) | 16.25 | 28.31 |
| v4 class intercepts (weight edit) | 17.62 | 28.66 |
| **v4 final frozen readouts** (packaged) | **19.77** | **29.55** |
| **v5 equal-weight ensemble** (packaged) | **18.15** | **30.23** |
| v5 global mixture (weight edit) | 18.29 | 29.46 |
| v5 class-specific weights (weight edit) | 17.89 | 30.08 |

**Reading these results:**
- **Direct weight edits gave small gains.** The best was +1.04 points on phonemes, from v4 class intercepts. No v5 edit beat equal weighting on the two-task mean.
- **The v4 jump came from new readouts on frozen JEPA features.** Those readouts also changed pooling, features and classifiers, so the gain can't be credited to freezing alone.
- **Caveats:**
  - **High frequencies:** without 30–45 Hz, the final v4 phoneme readout falls to 14.52%, which is chance. It relies on the band where muscle activity also lives.
  - **Fold dependence:** on contiguous folds the v4 phoneme ranking reverses (15.46% against 17.86%).
  - **v4 words vs their null:** v4 word accuracy (29.55%) sits close to its shuffled rest-window null (28.51%).
  - **Selection bias:** every configuration was selected on the same 14 participants.

## The packaged models

The `v4` folder contains the frozen JEPA checkpoints and fitted participant readouts. Phoneme predictions combine 20% frozen JEPA probabilities and 80% six-band covariance LDA probabilities. Word predictions use the frozen shared-and-personal ridge readout.

The `v5` folder contains a fitted ensemble per participant and task. It averages the probabilities of `ts-lr`, `ts-fine`, `ts-sel`, `ts-lda` and `bp-lr`, with 20% weight per member. Each NPZ stores the class order, channel order, covariance reference and fitted coefficients for all five members. The deployment fits use all eligible imagined trials for the participant and task. Selection of the `ts-sel` bands and regularization uses four inner folds with seed 0.

`accuracy.csv` reports the **held-out** balanced accuracy across 14 participants on the project's three repetitions of five shuffled folds. The last column gives phonemes and words equal weight. These are the two configurations selected for their two-task averages.

## Predict

Run this command from this folder using the EEG project's Python environment. Set the family to `v4` or `v5` and the known block type to `phoneme` or `word`.

```powershell
& ..\.venv-gpu\Scripts\python.exe .\predict.py --model v5 --task phoneme --subject MM05 --input .\trials.npz --output .\predictions.csv --device cuda
```

Supply an NPZ containing `x` (floating-point trials × 62 channels × 512 samples), `ch` (channel names) and `fs` (scalar 128). Use the project's preprocessed EEG and its four-second imagined window, corresponding to `X[:, :, 128:640]` in the Kara One caches. Channel order is matched by name. The output contains a predicted label for each trial and per-class probabilities, or per-class ridge scores for v4 words.
