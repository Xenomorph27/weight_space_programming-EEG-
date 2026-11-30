# Imagined-speech decoding from EEG (Kara One)

A leak-controlled research pipeline for decoding **imagined speech** (7 phonemes and 4 words, thought but not spoken) from scalp EEG. It is built on the public [Kara One](http://www.cs.toronto.edu/~complingweb/data/karaOne/karaOne.html) dataset: 14 people, 62 channels.

The project started as an EEG-JEPA (self-supervised transformer) study. Along the way it found a **confound in the Kara One benchmark**, and it now treats evaluation as the core of the architecture:
- matched rest-window nulls
- within-block cross-validation
- pre-declared comparisons
- synthetic tests of every protocol.

It is also the base for **weight-space programming** experiments on the trained networks.

> **Full write-up:** [ARCHITECTURE.md](ARCHITECTURE.md). It covers the data, every version, the confound, the evaluation protocol, the math behind the features and the v6 model, tests, results and the roadmap.

---

## Key findings

1. **Kara One sessions are two blocks:** all phoneme trials first, then all word trials.
   - A decoder that only tells the two halves apart scores 2/11 = **18.2%** on the 11-way task (chance 9.1%), with no speech information at all.
   - This explains why a classifier given only the rest period *before* each prompt scored 17.7% in v3.
   - Kara One results evaluated 11-way with shuffled folds are inflated by this.
2. **Inside each block, a real but small signal remains.** v5's pre-declared tangent-space ensemble reaches the following (pooled task, chance 18.2%, 14 people):

   | | Imagined | Rest null | Imagined − rest | People above | p (Wilcoxon) |
   |---|---|---|---|---|---|
   | `ts-lr` (baseline) | 20.5% | 17.6% | +2.9 | 9/14 | 0.084 |
   | **`ens` (pre-declared)** | **22.5%** | **16.8%** | **+5.8** | **11/14** | **0.005** |

   The null check passes, and blocked folds agree (+5.4).
3. **Muscle caution.** Words decode as well below 30 Hz. Phonemes drop to chance without 30–45 Hz, so part of the phoneme signal may be muscle (EMG).
4. **Deep models did not beat a covariance baseline.** Under fair evaluation (v4), JEPA, EEGNet and multi-subject transformers added nothing over tangent-space logistic regression.
5. **Weight-space programming** (edits to trained output weights, and new readouts on frozen JEPA features) is covered in its own [section below](#weight-space-programming).
   - Direct edits gave at most +1.04 points.
   - The best packaged models reach **19.77% on phonemes** (v4 frozen readouts) and **30.23% on words** (v5 ensemble). These are within-block, held-out scores; chance is 14.3% and 25%.
   - The phoneme gain depends on 30–45 Hz.

## Weight-space programming

**The question:** can a decoder improve by changing a small set of its trained weights, instead of retraining it? We tested this on the v4 hybrid (JEPA transformer + covariance head) and the v5 ensemble, on identical folds for all 14 participants.

**Paper:** [`weight_space_prog_output/weight_space_changes_ieee.pdf`](weight_space_prog_output/weight_space_changes_ieee.pdf). **Models and held-out predictions:** release [`wsp-v1`](../../releases/tag/wsp-v1).

| Configuration | Phonemes (chance 14.29) | Words (chance 25) |
|---|---|---|
| v4 original hybrid | 16.58 | 28.49 |
| v4 branch scaling (edit) | 16.25 | 28.31 |
| v4 class intercepts (edit) | 17.62 | 28.66 |
| **v4 final frozen readouts** | **19.77** | 29.55 |
| **v5 equal-weight ensemble** | 18.15 | **30.23** |
| v5 global mixture (edit) | 18.29 | 29.46 |
| v5 class-specific weights (edit) | 17.89 | 30.08 |

These are held-out balanced accuracies (%) over 3 × 5 within-participant shuffled folds, imagined window.

**The edits:**
- **Branch scaling:** one scalar sets the share of the JEPA and covariance logits.
- **Class intercepts:** a regularised offset per class, fitted on a calibration split inside each training fold.
- **v5 mixtures:** one member's weight increased globally, or per-class weights on the simplex.

**What held up and what didn't:**
- **Small edit gains:** weight edits gave small gains (best +1.04, from v4 intercepts) and never beat v5's equal weighting overall.
- **Readouts, not edits, made the big gain:** the large v4 gain came from refitting readouts (shrinkage LDA) on frozen JEPA features, mixed 20/80 with a six-band covariance LDA.
- **Caveats:**
  - **High frequencies:** that readout falls to chance (14.52%) without 30–45 Hz.
  - **Fold dependence:** its ranking reverses on contiguous folds.
  - **v4 words vs their null:** v4 words sit close to their rest null (29.55% against 28.51%).
  - **Selection bias:** all configurations were selected on the same 14 people.
- **Inference:** `weight_space_prog_output/predict.py` runs the packaged models on new trials. See its [README](weight_space_prog_output/README.md).

## Status

| Version | What | Status |
|---|---|---|
| v1–v3 | JEPA transformer, covariance stream, multi-subject training | run (results include the block confound) |
| v4 | leak-controlled: blocked folds, rest nulls, trial-order forensics | run |
| v5 | decode inside each block, classic models, ensemble, muscle check | run, headline above |
| **v6** | **shared + personal weights across all 14 people** (multi-task kernel logistic regression), zero-shot and few-shot | built, solver-checked and synthetic-tested; **not yet run on Kara One** |
| **Weight-space programming** | output-weight edits and frozen readouts on v4 and v5; packaged per-participant models | **done**: paper, models and predictions in release `wsp-v1` |
| v4 large / v5 large | large JEPA transformer (about 6.9M parameters), GPU-server editions for A100-class GPUs, end to end; v5 large runs the full 3 × 5 protocol with pretraining, covariance and < 30 Hz controls; every network saved | built, smoke-tested; ready to run |

## Models

Two model families are finished and packaged. The best of each is in the latest release, [`best-models`](../../releases/tag/best-models). Every model file is in [`wsp-v1`](../../releases/tag/wsp-v1). Scores are held-out balanced accuracy over 3 × 5 within-participant shuffled folds, 14 people, imagined window. Chance is 14.3% for phonemes and 25% for words.

### v4 frozen: best for phonemes (19.77%; words 29.55%)

The v4 JEPA transformer is **frozen**, and new per-person classifiers are fitted on its features.

| Part | What it is | Count |
|---|---|---|
| Encoder | v4's pretrained JEPA backbone (941,504 parameters), unchanged; one per person group, so nobody is tested with an encoder that saw them | 3 |
| Phoneme head | 20% shrinkage LDA on frozen JEPA features (7,936 per trial) + 80% LDA on six-band covariance features (11,718 per trial) | 14 people |
| Word head | shared-and-personal ridge on frozen JEPA + four-band covariance features (15,748 → 4 words) | 14 people |

- **Same encoders as v4:** they are byte-identical to the [`v4-base-backbones`](../../releases/tag/v4-base-backbones) release.
- **A new readout, not an edit:** this is a new readout on frozen features. The directly edited v4, with class intercepts, scored 17.62% on phonemes and was evaluated but not packaged.

### v5 ensemble: best for words (30.23%; phonemes 18.15%)

| Part | What it is | Count |
|---|---|---|
| Per person and task | 5 classic models averaged at 20% each: ts-lr, ts-fine, ts-sel, ts-lda, bp-lr, with the covariance reference and channel order | 14 people × 2 tasks = 28 |

**Not edited:** both weight edits tried on v5 (shifting weight to one member, and per-class weights) scored below equal weighting, so the packaged v5 is the original.

### Everything else

| Item | Status |
|---|---|
| v4 frozen with ridge phoneme heads (alternative, 15.14% phonemes) | packaged in `wsp-v1` (`v4_frozen_alt_ridge_phoneme_heads.zip`) |
| v4 weight edits (branch scaling, class intercepts) and v5 edits | evaluated; per-fold predictions in `wsp-v1` (`wsp_heldout_predictions.zip`); no model files, because the original fine-tuned v4 hybrids they edit were never saved |
| Frozen v4 features | release [`frozen-v4-features`](../../releases/tag/frozen-v4-features); inputs for rebuilding the v4 frozen heads, not a model |
| v1–v4 fine-tuned networks (EEGNet, JEPA, jepa-cov, multi-subject) | never saved; only their scores exist |
| v6 (shared weights across people) | code built and tested; not run on Kara One |
| v4 large / v5 large | GPU-server notebooks built and smoke-tested; not run yet ([how to run](#large-runs-on-a-gpu-server)) |

**Which to use:** v4 frozen for phonemes, and v5 for words (`weight_space_prog_output/predict.py --model v4|v5`). Both carry the caveats above: the phoneme gains depend on 30–45 Hz, and every configuration was selected on the same 14 people.

## Repository layout

```
ARCHITECTURE.md            full technical write-up (start here)
kaggle/
  eeg_jepa_1.py … _6.py    one script per version; "# %%" cells, built into notebooks
  eeg_jepa_4_large.py      v4 at large size: GPU-server edition, all groups in one run, resumable
  eeg_jepa_4_large_results.py   merges v4 large outputs when groups ran on separate GPUs
  eeg_jepa_5_large.py      v5 protocol in full with the large JEPA and controls: GPU-server edition, resumable
  tools/                   builder for the two large scripts (make_large_gpu.py) and its parts
  standard_compare.py      weight-space experiment: base vs edited models on identical folds (writes standard_results/)
  v4_*.py, v5_*.py         weight-space edits, frozen-feature readouts, low-pass control, task router
  build_notebook.py        .py → .ipynb
  tests/                   synthetic leak tests (v4, v5), v6 solver checks and synthetic test
  pull.py, push_all.sh     Kaggle notebooks that fetch datasets
trained scripts/           the built notebooks, ready to import into Kaggle
results/v4_std, v5_std     result CSVs of the v4 and v5 Kaggle runs
standard_results/          weight-space comparison summaries (per-fold predictions are in release wsp-v1)
weight_space_prog_output/  weight-space paper, methods report, inference code (models are in release wsp-v1)
docs/                      earlier research notes (historical; see the banner in each)
datasets/README.md         datasets, licences, citations
scripts/, logs/            dataset download scripts and logs
```

## Quick start

### On Kaggle (how every result here was produced)

1. Import a notebook from [`trained scripts/`](trained%20scripts), for example `eeg_jepa_6.ipynb`.
2. Add the preprocessed data as an input. Either:
   - attach an earlier run's output that has a `cache/` folder, or
   - upload the [Kara One cache release](../../releases/tag/karaone-cache) as a Kaggle dataset, with the files inside a `cache/` folder.

   Without a cache, turn Internet on and the notebook downloads Kara One itself (45–80 minutes).
3. Run all.
   - On Kaggle, set `EEG_BUDGET_H` to 11 in the large notebooks' Settings cell. Then run them again with their own output attached to continue.
   - See [ARCHITECTURE.md §13](ARCHITECTURE.md#13-repository-layout-and-how-to-run) for the order and the checks to read.

### Large runs on a GPU server

`eeg_jepa_4_large.ipynb` and `eeg_jepa_5_large.ipynb` are built for A100 / H100-class GPUs and run on Kaggle, Colab or any Linux server.

1. Open the notebook and review the **Settings** cell:
   - `EEG_DATA`: `raw` downloads Kara One from Toronto and preprocesses it; `release` uses the checksum-verified GitHub cache, which is faster.
   - `EEG_GROUPS`, `EEG_BUDGET_H` and the save options.
2. Run all. Download, preprocessing, JEPA pretraining, training and results all happen in one go. Rerunning resumes.
3. Run v5 large after v4 large, with the same `EEG_OUT`, or with v4 large's output under `EEG_INPUT`. It reuses the pretrained JEPAs.

Details, controls and rough timings: [ARCHITECTURE.md](ARCHITECTURE.md#large-runs-v4-large-v5-large-gpu-server-editions).

### Locally

```bash
pip install -r requirements.txt
cd kaggle
EEG_SMOKE=1 python eeg_jepa_6.py                    # end-to-end on synthetic data, ~30 s
python tests/solver_check6.py eeg_jepa_6.py          # v6 solver against scikit-learn
python tests/shared_test6.py eeg_jepa_6.py 6 AOSP    # v6 synthetic test, 4 cases
python tests/leak_test5.py eeg_jepa_5.py 3 AD        # v5 synthetic leak test
python build_notebook.py eeg_jepa_6.py "../trained scripts/eeg_jepa_6.ipynb"
```

Full runs on real data expect the cache in `./work/cache/` (or under `/kaggle/input/**/cache/`).

## Releases

| Release | Contents |
|---|---|
| [`best-models`](../../releases/tag/best-models) **(latest)** | only the best model of each family: `best_v4_frozen.zip` (19.77% phonemes) and `best_v5_ensemble.zip` (30.23% words), with `accuracy.csv` and checksums |
| [`wsp-v1`](../../releases/tag/wsp-v1) | the full weight-space study: every model (the best v4 and v5, plus the alternative v4 frozen ridge phoneme heads), per-fold held-out predictions, the paper (PDF), `accuracy.csv`, checksums |
| [`frozen-v4-features`](../../releases/tag/frozen-v4-features) | the weight-space study's frozen v4 features (JEPA and tangent-space features, per trial, imagined and rest windows) and per-trial held-out predictions under shuffled and blocked folds |
| [`karaone-cache`](../../releases/tag/karaone-cache) | preprocessed Kara One for all 14 people (`karaone3_<ID>.npz`, about 750 MB total, with SHA256 checksums) |
| [`v4-base-backbones`](../../releases/tag/v4-base-backbones) | v4's three pretrained JEPA backbones (base size, one per person group) |
| *(later)* | fine-tuned networks from v4 large and v5 large |

Unzip the `best-models` archives (or the `wsp-v1` model archives) into `weight_space_prog_output/` to use `predict.py`.

## How results are evaluated

- **Matched null:** every model also runs on the rest window before each prompt, which cannot contain the word. The headline is imagined − rest, per person, with a Wilcoxon test over the 14 people.
- **No block shortcut:** phonemes (7-way) and words (4-way) are decoded separately. The pooled score is (7 × phoneme + 4 × word) / 11.
- **Pre-declared comparisons;** everything else is reported as secondary.
- **Synthetic tests first:** each protocol is run on synthetic people with known truth, with no signal, clustered order, shared drift, and weak or person-specific signals, before any real-data run.

## Citing

If you use the data, cite Kara One:

> Zhao, S. & Rudzicz, F. (2015). Classifying phonological categories in imagined and articulated speech. *Proc. IEEE ICASSP*, 992–996.

## Licence

- **Code:** [MIT](LICENSE).
- **Kara One data and the derived cache:** free for academic use with citation, under the terms of the original authors and the University of Toronto. The cache is a preprocessed derivative and keeps those terms.
- Other datasets listed in [datasets/README.md](datasets/README.md) keep their own licences.
