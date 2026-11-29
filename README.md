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

## Status

| Version | What | Status |
|---|---|---|
| v1–v3 | JEPA transformer, covariance stream, multi-subject training | run (results include the block confound) |
| v4 | leak-controlled: blocked folds, rest nulls, trial-order forensics | run |
| v5 | decode inside each block, classic models, ensemble, muscle check | run, headline above |
| **v6** | **shared + personal weights across all 14 people** (multi-task kernel logistic regression), zero-shot and few-shot | built, solver-checked and synthetic-tested; **not yet run on Kara One** |
| v4 large / v5 large | large JEPA transformer (about 6.9M parameters); every trained network saved for weight-space experiments | built, smoke-tested; to run on Kaggle |

## Repository layout

```
ARCHITECTURE.md            full technical write-up (start here)
kaggle/
  eeg_jepa_1.py … _6.py    one script per version; "# %%" cells, built into notebooks
  eeg_jepa_4_large.py      v4 at large size, one person group per run, resumable
  eeg_jepa_4_large_results.py   merges the v4 large group outputs
  eeg_jepa_5_large.py      v5 protocol with the large JEPA, resumable
  standard_compare.py      work in progress: local comparison of base and weight-edited models
  build_notebook.py        .py → .ipynb
  tests/                   synthetic leak tests (v4, v5), v6 solver checks and synthetic test
  pull.py, push_all.sh     Kaggle notebooks that fetch datasets
trained scripts/           the built notebooks, ready to import into Kaggle
results/v4_std, v5_std     result CSVs of the v4 and v5 Kaggle runs
standard_results/          output of standard_compare.py (partial)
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
   - The large notebooks stop before the 12-hour limit. Run them again with their own output attached to continue.
   - See [ARCHITECTURE.md §13](ARCHITECTURE.md#13-repository-layout-and-how-to-run) for the order and the checks to read.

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
| [`karaone-cache`](../../releases/tag/karaone-cache) | preprocessed Kara One for all 14 people (`karaone3_<ID>.npz`, about 750 MB total, with SHA256 checksums) |
| [`v4-base-backbones`](../../releases/tag/v4-base-backbones) | v4's three pretrained JEPA backbones (base size, one per person group) |
| *(later)* | fine-tuned networks from v4 large and v5 large |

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
