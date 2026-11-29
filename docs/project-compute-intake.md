> **Out of date.** This compute request was written during v3. Several of its claims were overturned by the leak-controlled v4 and v5 runs ("+71% over EEGNet", "JEPA beats EEGNet, p = 0.007", "more than double chance"); they were inflated by the Kara One block structure. See [ARCHITECTURE.md](../ARCHITECTURE.md) for current results. Kept for the record.

# OpenAI Student Collective — Build My App

## 1. What are we building?

- **Project name + team/contact:** **EEG-JEPA: decoding imagined speech from brain signals.** [Your name, members, one contact]

- **The idea:** We are building AI that reads the words a person *imagines saying*, straight from their brain signals, with no surgery and no spoken sound. This is a step toward giving a voice back to people who have lost theirs.

  **Who it's for.** Millions of people live with conditions that take away speech while leaving the mind intact, including ALS, brainstem stroke, locked-in syndrome, and severe cerebral palsy. Many can only spell one letter at a time with an eye-tracker; some cannot communicate at all. Today's best speech neuroprostheses work, but they need neurosurgery to implant electrodes in the brain. We are going after the non-invasive route: **EEG**, a cap of scalp sensors that is cheap, portable, and safe. The vision is simple. A person *thinks* a word, and the system recognises it.

  **What we built.** A complete, end-to-end research pipeline for **imagined-speech decoding** on Kara One, the standard public benchmark: 14 people, 62 EEG channels, 11 words and phonemes. It brings recent ideas from AI foundation-model research to brain signals:
  - **Self-supervised JEPA pretraining** (Joint-Embedding Predictive Architecture, the approach Meta AI championed for vision, adapted to EEG). The transformer learns the structure of brain activity from unlabelled recordings by predicting masked parts of the signal, so it doesn't depend only on the handful of labelled trials each person can give.
  - **A Riemannian-geometry covariance stream** that models how brain regions co-activate, fused with the transformer and trained jointly.
  - **Multi-subject training** with learned per-person spatial layers, plus **heterogeneous ensembles**.
  - **Strict person-held-out pretraining**: the foundation model never sees the person it is tested on.

  **What makes us stand out: results.**

  | Result | Detail |
  |---|---|
  | **More than double chance, on the first try** | Our first version scored **20.1%** on an 11-way task where guessing gives **9.1%**. |
  | **Holds across all 14 people** | Best **20.9%** balanced accuracy, **2.3× chance**. |
  | **+71% over the standard deep-learning baseline** | Our JEPA + covariance model reaches **19.7%** against **11.5%** for EEGNet, the most widely used EEG network, and the current standard. |
  | **Each design choice is proven, not guessed** | JEPA pretraining beats EEGNet for 12 of 14 people (p = 0.007). The covariance stream adds **+4.9 points**, better for 11 of 14 people (p = 0.004). Ensembling adds up to **+2.0** (p = 0.016). |
  | **Up to 4× chance for individual people** | **36.1%** on our strongest participant. |
  | **Fast, steady progress** | Four major versions built and run in a short time. On the same people, the best JEPA model rose from 20.0% to 23.8% between versions 2 and 3. |

  **And results you can trust.** Imagined-speech EEG is notorious for accuracies that don't hold up, because tiny datasets make it easy to fool yourself. We built forensic leakage checks into the pipeline itself, and they surfaced a subtle confound in the benchmark: part of the decodable signal appears *before* the word is even prompted. Most work would never notice this. Our next version, v4, is built to separate it cleanly. It uses:
  - matched rest-window nulls
  - time-blocked cross-validation with purge gaps
  - trial-order forensics
  - a drift-cancelling Riemannian re-centring method, validated on synthetic 62-channel data

  Even under that scrutiny, the imagined-speech signal comes out on top (p = 0.04). That is the standard we hold ourselves to.

  **Why we need compute.** Each full experiment trains about 9 models on 14 people, with 3 independent rounds of foundation-model pretraining. Need more codex compute to run the next crucial step Weight Space Programming, that is using GPT Codex to directly edit on the weights of the transformer architecture without gradient descent, expecting some serious gains there, but that part is extremely compute heavy.
  1. and then further run the decisive leak-controlled v4 experiment
  2. add a pretrained EEG foundation model (CBraMod) as a second stream
  3. scale to sequence-model (Mamba) ensembles and larger pretraining

  The goal is a **rigorous, reproducible state of the art** for non-invasive imagined-speech decoding.

- **What should we build/fix in this run?**
  1. **Run the v4 flagship experiment** (`kaggle/eeg_jepa_4.py`) on a GPU and report the headline result: each model's imagined-speech accuracy against its matched rest-window null, with significance over people.
  2. **Pin down the benchmark confound.** Use v4's trial-order forensics (word clustering in time, previous-word structure, post-speech carry-over) to find what causes it, then make the evaluation immune to it.
  3. **Push accuracy beyond the strongest baseline** under that protocol. The next-generation candidates are already researched in `docs/architecture_improvements.md`: a pretrained CBraMod foundation-model stream, and stacked ensembles with a Mamba (state-space) member.
  4. **Implement Weight Space Programming to eliminate foundational bugs** By far this is where i am expecting my highest improvement to come from, and since everything rests on expectations and real time performance, no promises here!

- **What works already? What's missing/broken?**
  - **Working end to end:**
    - automated dataset download and caching
    - self-supervised JEPA pretraining
    - fine-tuning with augmentation and test-time averaging
    - six baselines and ablations
    - multi-subject training
    - ensembles
    - automatic confound checks
    - per-person statistics with Wilcoxon tests
  - **v3 results** (14 people, 5-fold cross-validation, balanced accuracy, chance 9.1%):

    | Model | Accuracy | vs chance |
    |---|---|---|
    | Tangent-space LR | 20.9% | 2.3× |
    | Ensemble (all models) | 20.6% | 2.3× |
    | **JEPA + covariance stream** | **19.7%** | 2.2× |
    | Multi-subject JEPA | 19.1% | 2.1× |
    | JEPA | 14.8% | 1.6× |
    | EEGNet (standard baseline) | 11.5% | 1.3× |

  - **Next frontier:**
    - v4 (leak-controlled evaluation) is written, unit-tested on synthetic data, and smoke-tested end to end. It is waiting for GPU time.
    - Decoding for new, unseen people (zero-shot) is still at chance. That is the long-term goal: a decoder that works for someone it has never met.

## 2. Where's the project?

- **Repo link or attached folder:** Attached folder `EEG/`. Key files:
  - `kaggle/eeg_jepa_4.py`: current flagship pipeline
  - `kaggle/eeg_jepa_3.py`: previous version, with full results
  - `kaggle/build_notebook.py`: converts a script into a Kaggle notebook
  - `kaggle/tests/leak_test.py`: synthetic validation of the evaluation
  - `trained scripts/`: every notebook that has been run
  - `docs/architecture_improvements.md`: research document reviewing 62 candidate architectural ideas, narrowed to a top 5
- **Other files:** None needed. Kara One downloads automatically from the University of Toronto (about 45 min, needs Internet). Full run logs are available on request.

## 3. How should it work and look?

- **It's ready when:**
  1. v4 completes on all 14 participants and produces its full result set: `headline.csv`, `imagined_table.csv`, `rest_table.csv`, `order_report.csv`.
  2. The benchmark confound is identified and controlled, so the final protocol's rest-window null sits at chance (about 9.1%).
  3. Our best model is reported with its accuracy, its margin over the null, and its significance over people, compared head-to-head with the strongest baseline under the same folds.
- **Design references:** Not applicable. This is research code, and results are printed as tables and CSV files.
- **Keep / skip:**
  - **Keep:**
    - the full ablation chain (EEGNet → tangent-space LR → transformer → JEPA → JEPA + covariance → multi-subject)
    - person-held-out pretraining
    - every confound check
  - **Skip:** other datasets (FEIS, BCI 2020) for now, so effort stays on Kara One. Reinforcement-learning layers and subject-adaptive pretraining were evaluated in our research and set aside.
  - **Limits:** one run has to fit a 12-hour GPU session; v4 is estimated at about 8 h.

## 4. Technical details — fill what you know

- **Stack + environment:**
  - Python 3, PyTorch (CUDA, mixed precision), NumPy, SciPy, scikit-learn, pandas
  - Runs as a Kaggle notebook on one GPU (T4/P100). The smoke tests run on CPU.
  - No database.
- **Services/access needed:**
  - Internet, to download Kara One from cs.toronto.edu.
  - A Kaggle account if run there. The organizer uses their own; no keys are shared.
  - Environment variable: `EEG_SMOKE=1` (fast synthetic run).
- **Tool/model preference (optional):** Organizer to choose.
- **Commands + folder:**

```text
Folder: EEG/kaggle
Install: pip install torch numpy scipy scikit-learn pandas   (preinstalled on Kaggle)
Run:     python eeg_jepa_4.py      (GPU, ~8 h; writes to /kaggle/working or ./work)
Test:    EEG_SMOKE=1 python eeg_jepa_4.py      (synthetic data, ~2 min on CPU, must exit 0)
         python tests/leak_test.py eeg_jepa_4.py 3,0.5 62 ABCD 2
           (synthetic leak test: with no signal, imagined-minus-rest must be ~0)
Build:   python build_notebook.py eeg_jepa_4.py "../trained scripts/eeg_jepa_4.ipynb"
```

## 5. What should we hand back?

Default: working code, setup/demo steps, test results, and known limitations.

**Anything extra?**
- the full run log and all output CSVs
- a short summary of the headline result in plain language, suitable for a mentor
- a recommendation for the next architectural step, based on the v4 results

---

## For the organizer and coding agent — leave this in

**Organizer:** Open the repo in a coding environment and paste this completed file as the task. Attach any inaccessible files.

**Agent:** Inspect repo instructions, README, code, dependencies, and existing edits first. Briefly plan, then implement the requested scope using existing conventions. Record assumptions; ask about genuine blockers. Validate the listed outcomes and relevant run/test/build commands using local/test data. Report changes, demo steps, actual results, and anything untested or incomplete.

Preserve existing work and secrets. Do not delete unrelated files, discard edits, reset history, force-push, or change production data. Get explicit organizer approval before destructive actions, paid resources, pushing, publishing, or deployment.
