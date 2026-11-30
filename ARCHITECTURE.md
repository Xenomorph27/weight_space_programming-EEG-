# EEG Imagined-Speech Decoding: Architecture

**Status (30 November 2026).**

- **v5** has run on all 14 Kara One people. It found a small, real signal.
- **Weight-space programming** on v4 and v5 is done: a paper, packaged per-participant models and held-out predictions are in release `wsp-v1` (section 14a).
- **v6** (shared weights across people) is built and passes its solver checks and synthetic tests. It has **not yet run on Kara One**.
- Section 14 holds the results so far and an empty slot for v6.

This document explains:
- what the project is trying to do
- what the data look like
- how every version of the pipeline worked
- what each one taught us
- exactly how v6 works and how it is tested.

Every number comes from a run log or a saved document. The protocol behind each number is stated next to it, because **numbers from v1 to v4 and from v5 onwards are not comparable** (section 7).

> `docs/project-compute-intake.md` is **out of date**. Its headline claims come from v3, and later versions overturned them:
> - "+71% over EEGNet"
> - "JEPA beats EEGNet, p = 0.007"
> - "more than double chance"
>
> Use this file instead.

---

## Contents

1. [Introduction](#1-introduction)
2. [What we are building](#2-what-we-are-building)
3. [The data: Kara One](#3-the-data-kara-one)
4. [The pipeline at a glance](#4-the-pipeline-at-a-glance)
5. [Loading and preprocessing](#5-loading-and-preprocessing)
6. [Version history, v1 to v6](#6-version-history-v1-to-v6)
7. [The confound: how we found it and what it means](#7-the-confound-how-we-found-it-and-what-it-means)
8. [Evaluation protocol (v5 and v6)](#8-evaluation-protocol-v5-and-v6)
9. [Features: band covariances and tangent space](#9-features-band-covariances-and-tangent-space)
10. [The v5 models](#10-the-v5-models)
11. [v6 in depth: shared weights across people](#11-v6-in-depth-shared-weights-across-people)
12. [Testing and validation](#12-testing-and-validation)
13. [Repository layout and how to run](#13-repository-layout-and-how-to-run)
14. [Results so far](#14-results-so-far)
    - [14a. Weight-space programming (v4 and v5 edits)](#14a-weight-space-programming-v4-and-v5-edits)
15. [Limitations and risks](#15-limitations-and-risks)
16. [Roadmap](#16-roadmap)
17. [Glossary](#17-glossary)
18. [References](#18-references)

---

## 1. Introduction

### The problem

Many people lose the ability to speak while their minds stay intact, through ALS, brainstem stroke, locked-in syndrome or severe cerebral palsy. The best speech neuroprostheses today decode attempted speech from electrodes **implanted** in the brain, which needs neurosurgery.

This project studies the **non-invasive** route: **EEG**, a cap of scalp electrodes that is cheap, portable and safe. The long-term question is whether a person can *think* a word and have a machine recognise it from EEG.

### Why it is hard

1. **The signal is weak.** EEG measures brain activity through skull and scalp, so each electrode sees a blurred mix of many sources plus noise.
2. **The data are tiny.** Imagined-speech datasets have a few hundred trials per person. Kara One has about **12 trials per class per person**.
3. **Results are easy to fake by accident.** With tiny data, a model can pick up anything that happens to correlate with the label, such as slow drift, trial order, or which part of the session a trial came from. Published imagined-speech results have a history of failing to replicate for exactly these reasons. This project found one such shortcut in Kara One itself (section 7).
4. **Muscle activity looks like signal.** Even silent "imagined" speech can involve small movements of the tongue, jaw or face. Their electrical activity (EMG) is strongest above about 30 Hz and can be decoded instead of brain activity.

### The approach

Because of points 3 and 4, this project treats **evaluation as the core of the architecture**:
- every model is scored against a matched null
- every protocol is first tested on synthetic data where the true answer is known
- headline comparisons are declared before a run.

Since v5, models are chosen by what holds up under that protocol, not by what is fashionable.

---

## 2. What we are building

### Now

The near-term goal is a **rigorous, reproducible decoder** of the 11 Kara One prompts:
- 7 phonemes: `/diy/ /iy/ /m/ /n/ /piy/ /tiy/ /uw/`
- 4 words: `gnaw knew pat pot`

The pipeline should report:
- how far above chance each model really is
- how far above the matched rest-window null
- how consistent the effect is across the 14 people
- whether the effect could be muscle.

### v6 specifically

Each person contributes about 12 trials per class, which is the main limit on accuracy. **v6 lets each person's classifier borrow from the other 13 people** through a shared-plus-personal weight model. It also measures:
- how few labelled trials a **new person** needs (the few-shot curve)
- how well a model works on someone it has never seen (zero-shot).

### Next

1. **Attempted speech.** Decoding attempted speech has a stronger signal and matters more clinically. Where a dataset has it, it would be the next target, and shared weights carry over directly.
2. **More people.** Pooling other public imagined-speech datasets would help shared models and could bring deep learning back (section 16).
3. **No real-time testing yet.** There is no headset, so everything runs on public recordings.

### What we are not building

- **Open-vocabulary EEG-to-text.** Published audits found such models scoring almost as well on noise input.
- **Weight-space programming in the sense of arXiv 2611.22055** (a language model writing all of a network's weights by hand). It works only when each input unit has a meaning a writer can name, and it fails on raw signals such as image pixels (section 16). What we *did* run is a targeted version: explicit edits to trained output weights, and new readouts on frozen features (section 14a).

---

## 3. The data: Kara One

**Source:** Zhao & Rudzicz, ICASSP 2015, University of Toronto. It is free for academic use with a citation, and it downloads automatically from `cs.toronto.edu/~complingweb/data/karaOne`.

| Property | Value |
|---|---|
| People | 14 (MM05, MM08, MM09, MM10, MM11, MM12, MM14, MM15, MM16, MM18, MM19, MM20, MM21, P02) |
| EEG | 62 channels used, recorded at 1 kHz |
| Prompts | 11 (7 phonemes, 4 words) |
| Trials | 132 per person; 165 for MM05 and P02 |
| Trials per class | about 12 (15 for MM05 and P02) |

### One trial

From the dataset's `epoch_inds.mat`:

```
 ... previous word spoken | REST ("clearing", 4.5 s) | prompt heard/shown | IMAGINE ("thinking", 5 s) | speak aloud | ...
                          ^ rest window (our null)                        ^ imagined window
```

- **Imagined window:** the 5 s "thinking" epoch. We use **seconds 1 to 5**. Second 0 is skipped because it starts about 15 ms after the prompt ends and still holds the brain's response to hearing it.
- **Rest window:** the 4.5 s "clearing" epoch **before** the prompt. We use **its last 4 s**. It is recorded before the person knows the next word, so **it cannot contain the imagined word**. That is why it serves as the null (section 8).

### Session structure

This is the most important fact about Kara One. Each session is **two contiguous blocks**: all phoneme trials first, then all word trials. Inside each block the order is random. This was checked for all 14 people (lag-1 permutation test and class-by-thirds χ², all p > 0.05; section 14).

### Other datasets on hand

These are reachable from Kaggle; see `datasets/README.md` and `kaggle/README.md`. None is used since v3.

| Dataset | Content |
|---|---|
| BCI Competition 2020 Track 3 | 15 people, 5 phrases |
| FEIS | 21 people, 16 phonemes; 14-channel consumer headset |
| ASU (Nguyen 2017) | 15 people; vowels and short and long words |
| ds004196 | 4 people, 8 words |
| ZuCo 1.0 and 2.0 | natural reading, not imagined speech |

---

## 4. The pipeline at a glance

```mermaid
flowchart TD
    A[Kara One raw EEG<br/>1 kHz, 62 ch] --> B[Band-pass 0.5-45 Hz<br/>resample 128 Hz<br/>robust z-score per channel]
    B --> C[Cut trials: imagined window<br/>and rest window before it]
    C --> D[(Cache karaone3_ID.npz<br/>float16)]
    D --> E[Split by block:<br/>phoneme 7-way / word 4-way]
    E --> F[Band covariances<br/>7 bands, 62 x 62, shrunk]
    F --> G1[v5: tangent space at the<br/>training-trial mean of ONE person]
    F --> G2[v6: tangent space at EACH person's<br/>own mean, centred and scaled]
    G1 --> H1[per-person classifiers<br/>LR, LDA, ensemble]
    G2 --> H2[shared + personal logistic regression<br/>over all 14 people, kernel form]
    H1 --> I[Same pipeline on the rest window = null]
    H2 --> I
    I --> J[Balanced accuracy per person<br/>imagined - rest, Wilcoxon over people]
```

Every step after the cache runs inside one Kaggle notebook. The notebooks are built from plain `.py` files (section 13).

---

## 5. Loading and preprocessing

This step is unchanged since v3. In v6 it is copied byte for byte from v5 (`load_karaone_subject` and its helpers).

1. **Download:** `curl` with retries and resume, then extract only `.set`, `.fdt`, `epoch_inds.mat` and `labels.txt`.
2. **Read** the EEGLAB `.set`/`.fdt` (channel names, sampling rate, data).
3. **Filter:** 4th-order Butterworth band-pass 0.5–45 Hz, zero-phase (`sosfiltfilt`), in chunks of 8 channels.
4. **Resample** to 128 Hz (`resample_poly`).
5. **Normalise** each channel over the whole recording: subtract the median, divide by IQR/1.349 (a robust standard deviation), and clip to ±20. Store as float16.
6. **Cut epochs** at `thinking_inds` (5 s) and `clearing_inds` (4.5 s), converted to 128 Hz sample positions. A trial whose rest window is missing or cut short is marked `rest_ok = False` and dropped from evaluation. In practice all trials are kept.
7. **Cache** to `cache/karaone3_<ID>.npz`, holding `ch`, `cont` (the continuous recording), `X`, `y`, `rest`, `rest_ok` and `think` (the trial start times).
   - If an earlier notebook's output is attached in Kaggle, the cache is found under `/kaggle/input/**/cache/` and the 50-minute download is skipped.
8. **Sort** each person's trials by time, and **assert** the two-block structure: every phoneme trial comes before every word trial.
9. **v6 only:** check that every person has the same channel names in the same order. If not, keep the channels shared by everyone and print what was dropped. Pooling people needs this.

---

## 6. Version history, v1 to v6

| Version | Main idea | Protocol | Key result | What we learned |
|---|---|---|---|---|
| v1 | JEPA pretraining + transformer; Kara One, FEIS, BCI 2020; cross- and within-subject | shuffled 5-fold, 11-way | about 20% on Kara One within-subject (chance 9.1%), as recorded in the compute document | the pipeline works end to end; cross-subject is at chance |
| v2 | Same, base and large JEPA | as v1 | Kara One (4 people): EEGNet 12.4, transformer from scratch 16.1, **JEPA base 20.0**, JEPA large 18.8. FEIS at chance for every model. BCI 2020 pooled 22.3 (chance 20) | pretraining seemed to help, but only 4 people; pooling people in one plain model fails |
| v3 | Kara One only, all 14 people; covariance stream; multi-subject training; subject-adaptive JEPA; confound checks | shuffled 5-fold, 11-way | ts-lr 20.9, ensemble 20.6, JEPA + covariance 19.7, multi-subject 19.1, JEPA 14.8, EEGNet 11.5. **Rest window before the prompt: 17.7%** | the simple covariance model is as good as anything; something non-speech predicts the label |
| v4 | Leak-controlled: blocked folds with purge gap, rest null for every key model, trial-order report, local re-centring arm | blocked 5-fold, 11-way | Imagined − rest: **ts-lr +3.1 (p = 0.025)**; JEPA + covariance +1.5 (p = 0.27); ensemble +1.8 (p = 0.27). Re-centring −3.4. Zero-shot 10.3% | only ts-lr beats its null; deep models add nothing; trials cluster by session part |
| v5 | **Decode each block on its own**; richer classic models; ensemble; muscle check | shuffled 3×5-fold **inside each block** | Pooled (chance 18.2): ts-lr 20.5 vs rest 17.6 (+2.9, p = 0.084); **ens 22.5 vs 16.8 (+5.8, p = 0.005, 11/14 people)**; null check passed | a small, real signal; the phoneme part may include muscle |
| v6 | **Shared + personal weights across all 14 people**; zero-shot and few-shot | identical to v5 | not run yet | — |

### v1 and v2: the JEPA era

**JEPA** (Joint-Embedding Predictive Architecture) is a self-supervised method: a transformer learns to predict the *representations* of masked parts of the signal from the visible parts. The hope was that pretraining on unlabelled EEG would make up for having so few labels.

- **Architecture:** a convolutional stem turned each channel's signal into tokens, and a transformer encoder processed them. A predictor network was trained to predict a slowly updated target encoder's embeddings of masked tokens. After pretraining, a classification head (attentive pooling, GRU or mean-pool) was fine-tuned on labelled trials.
- **Controls:** EEGNet (the standard small CNN), the same transformer from random initialisation, and JEPA trained on shuffled labels.
- **Outcome:** on 4 Kara One people JEPA looked best (20.0%), but the sample was too small to be sure. FEIS carried no decodable signal for any model, and cross-subject decoding was at chance everywhere.
- **Research document:** `docs/architecture_improvements.md` reviewed 62 candidate ideas and chose 5. These were a covariance stream, subject-conditioned multi-subject training, CBraMod, subject-adaptive self-supervision, and a Mamba stacking ensemble.

### v3: the covariance stream and the first warning

- **Covariance stream:** band covariances (4–8, 8–13, 13–30, 30–45 Hz), re-centred on the person's mean and mapped to tangent space, fed through a linear layer whose scores were added to the transformer's. In effect, a tangent-space logistic regression inside the network.
- **Multi-subject training:** a 62 × 62 spatial layer per person (starting at identity) plus a subject token, trained on the other people's labelled trials, then calibrated on the test person.
- **Subject-adaptive JEPA:** before calibration, JEPA kept training on the test person's own unlabelled recording, with all imagined-speech windows excluded.
- **Person-held-out pretraining:** the 14 people were split into 3 groups and JEPA was pretrained 3 times, so no person was ever tested with a JEPA that had seen them.
- **The warning:** a cheap classifier given only the **rest window before each trial** scored **17.7%** against 9.1% chance. Brain activity before the prompt cannot contain the imagined word, so a shortcut was present.

### v4: measuring the shortcut

- **Blocked folds became the main protocol:** contiguous blocks of trials, with 2 trials removed on each side of the test block.
- **Every key model also ran on the rest window,** and the headline became imagined minus rest.
- **A trial-order report** showed strong order structure over the whole session for every person (class × session-fifth χ² p ≈ 0; lag-1 p ≤ 0.01).
- **A local re-centring arm (`-rc`)** used a drift-cancelling reference built from preceding rest windows. It *hurt* (−3.4 points, 12 of 14 people worse).
- **Only `ts-lr` was clearly above its null** (+3.1, p = 0.025). JEPA, JEPA + covariance, multi-subject training and the ensemble were not separable from the null, and EEGNet was at 7.7%.
- **The structure behind the order effect** was then found to be the two blocks (section 7).

### v5: decoding inside each block

- **Phonemes and words are decoded separately,** which removes the block shortcut by construction.
- **Classic models only** (section 10). They train in milliseconds, so v5 could afford repeated cross-validation, inner-CV model selection, a muscle check and an ensemble.
- **The deep models were dropped** because, under fair evaluation in v4, they never beat `ts-lr` while using most of the GPU time.

### v6: borrowing across people

See section 11.

---

## 7. The confound: how we found it and what it means

1. **v3:** the rest window before each trial predicted the label at 17.7% (chance 9.1%).
2. **v4:** the trial-order report showed that classes cluster in time across the session for every person.
3. **The cause:** each session is **all phonemes, then all words**. A model that only answers "which half of the session is this trial from?" scores:

   ```
   balanced accuracy = (1 + 1) / 11 = 18.2%    on the 11-way task
   ```

   That shortcut needs no speech information at all. EEG drifts slowly over a session (electrode impedance, fatigue, alertness), so both the imagined window and the rest window carry a "time-in-session" fingerprint that separates the two halves. That explains the rest null at 16–18%.
4. **Consequences:**
   - **Every 11-way result from v1 to v4 mixes real decoding with this shortcut.** Under shuffled folds the shortcut adds up to about 9 points over chance; under blocked folds it distorts the class priors, which can push scores *below* chance.
   - **v5 removes it** by decoding inside each block. Inside a block the order is random (checked), so stratified shuffled folds are fair there.
   - **The pooled v5/v6 number** is defined as (7 × phoneme accuracy + 4 × word accuracy) / 11. That is 11-way balanced accuracy *when the block is known*, chance 2/11 = 18.2%.

This finding matters on its own: any Kara One result evaluated on the 11-way task with shuffled folds is inflated by the block structure.

---

## 8. Evaluation protocol (v5 and v6)

| Element | Rule | Why |
|---|---|---|
| Tasks | phoneme 7-way (chance 14.3%), word 4-way (25%), pooled (18.2%) | removes the block shortcut |
| Main folds | 3 repeats × 5-fold **stratified shuffled** CV inside each block of each person (seeds 0, 1, 2) | order inside blocks is random (checked every run) |
| Score | **balanced accuracy**, from predictions pooled over the 5 folds of a repeat, averaged over repeats | robust to class imbalance; pooling avoids noisy per-fold scores |
| Null | the identical pipeline and folds on the **rest window** | the rest window cannot contain the word; anything it decodes is a shortcut |
| Headline | **imagined − rest** per person, Wilcoxon signed-rank over the 14 people | the null absorbs below-chance bias (next row) and any leftover shortcut |
| Below-chance effect | with no signal, shuffled-fold CV scores sit a few points *below* chance | known small-sample effect: removing a test trial from training shifts the training class balance against it. Seen in every synthetic no-signal test. **Compare with rest, not only with chance** |
| Null check | warn if any model's rest score is significantly **above** chance | a positive null means a leak |
| Sensitivity | **blocked** (contiguous) 5-fold inside each block, with a 2-trial purge gap | catches effects of neighbouring trials looking alike |
| Muscle check | the same model with bands **below 30 Hz only** | EMG lives mostly above 30 Hz |
| Selection | anything tuned is tuned by inner CV on training folds only; the rest null goes through the same tuning | no test-fold information reaches the model |
| Pre-declaration | one primary comparison is fixed before the run; everything else is secondary | limits the multiple-comparisons problem |
| Regression check (v6) | v6 recomputes `ts-lr` exactly as v5 and compares it with v5's printed table | proves the two runs use the same folds and features |

---

## 9. Features: band covariances and tangent space

### Band covariances

For each trial *x* (62 channels × 512 samples, 4 s at 128 Hz) and each frequency band:

1. **Band-limit** with an FFT mask: `x_b = irfft(rfft(x) · 1[lo ≤ f < hi])`.
2. **Covariance:** `C = x_b x_bᵀ / L`, a 62 × 62 symmetric positive-definite matrix describing how strongly each channel varies and how each pair co-varies in that band.
3. **Shrink** towards a scaled identity for stability: `C ← 0.9·C + 0.1·(tr(C)/62)·I`.

There are 7 bands in total, and each feature set uses some of them:

| Set | Bands (Hz) |
|---|---|
| `v4` | 4–8, 8–13, 13–30, 30–45 |
| `fine` | 1–4, 4–8, 8–13, 13–20, 20–30, 30–45 |
| `low` (v5) | the fine bands below 30 Hz |
| `low` (v6) | the v4 bands below 30 Hz |

Everything is computed in float64 with PyTorch, on GPU or CPU.

### Tangent space

Covariance matrices live on a curved space (the SPD manifold), where ordinary averaging and linear classifiers are not natural. The standard fix (Barachant et al.) is:

1. **Pick a reference** `R`: the arithmetic mean of a set of reference covariances.
2. **Whiten and take the matrix log:** `S = log(R^{-1/2} C R^{-1/2})`. This maps C to a flat (Euclidean) space where the reference sits at 0.
3. **Vectorise** the upper triangle, with off-diagonal entries multiplied by √2 so that Euclidean distances match the manifold metric. That gives 62·63/2 = **1,953 numbers per band**: 7,812 for the 4 `v4` bands, 11,718 for the 6 `fine` bands.

In v5 the reference is the mean of **that person's training-fold trials**, which uses no labels and no test trials. In v6 each person has their own reference (section 11).

### The span trick

With about 70–130 training trials and 7,812 features, an L2-penalised linear model's weights always lie in the span of the (centred) training trials. So v5 centres the features, takes an SVD, projects onto at most *n* directions, and fits there. The answer is the same as fitting on all 7,812 features, and the fit is much faster. v6 generalises this to a kernel (section 11.4).

---

## 10. The v5 models

| Model | What it is |
|---|---|
| `ts-lr` | v4 baseline: tangent space on the `v4` bands, multinomial logistic regression, C = 0.1 |
| `ts-fine` | the same on the 6 `fine` bands |
| `ts-low` | the same below 30 Hz (**muscle check**) |
| `ts-sel` | band set (v4 / fine / low) and C (0.01 / 0.1 / 1) picked by inner 4-fold CV on the training trials |
| `ts-lda` | fine bands, tangent space, shrinkage LDA (`lsqr`, Ledoit–Wolf-style automatic shrinkage) on the span |
| `bp-lr` | log band power per channel (fine bands), standardised, logistic regression C = 0.1 |
| `ens` | mean predicted probability of ts-lr, ts-fine, ts-sel, ts-lda and bp-lr (**pre-declared best-effort model**) |

The pre-declared headline was `ts-lr`, pooled, imagined − rest. `ens` was the pre-declared best-effort model.

---

## 11. v6 in depth: shared weights across people

### 11.1 The idea

v5 fits each person's classifier on that person's ~12 trials per class. If some of the imagined-speech pattern is **common across people**, a model can learn that common part from all 14 people's data (about 1,170 phoneme trials) and keep only a small personal correction per person. This is classic **multi-task learning** with a hierarchical prior:

```
w_s = w_shared + v_s          for each person s
loss = Σ_people Σ_trials  CE( softmax(w_s · x + b_s), y )   +   (1/(2C)) · ( ||w_shared||²/a²  +  Σ_s ||v_s||²/b² )
```

| Setting | Meaning |
|---|---|
| `a² = 0` | no sharing: exactly the per-person model (`own`) |
| `b² = 0` | no personal part: one model for everyone (`pool`) |
| `a² = b² = 1` | the **pre-declared** v6 model (`mtl`) |
| `a² = 4` | stronger sharing (`mtl-hi`, secondary) |

`C = 0.1`, as in v5's `ts-lr`. With `a² = 0` the personal part is therefore regularised exactly like `ts-lr`.

### 11.2 Lining people up: re-centring and stretching

Different heads, caps and impedances make each person's covariances sit in a different part of the manifold. A shared weight vector only makes sense if the features are comparable, so v6 uses **Riemannian re-centring with stretching** (in the spirit of Zanini et al. 2018 and Rodrigues et al. 2019):

1. **Re-centre:** map each person's covariances to tangent space at **that person's own** mean covariance, so every person's cloud is centred at 0.
2. **Centre exactly:** subtract the mean tangent vector of the reference trials.
3. **Stretch:** divide by the person's RMS tangent-vector norm, so every person's cloud has the same size.
4. **Common scale:** multiply everyone by the **median RMS norm of the training people**, so the regularisation strength C means roughly what it meant for v5's `ts-lr`.

**Which trials define the reference** (this is where leaks could enter, so it is strict):

| Person | Reference, centring and scale come from |
|---|---|
| a training person (one of the other 13) | all of their trials (their labels are training data anyway) |
| the **test person** | **their training-fold trials only**, used without labels. Test-fold trials never enter. |
| the common scale | the training people only |

### 11.3 Intercepts

Each person gets **their own unpenalised class intercepts** (a one-hot person indicator, unpenalised). Without them, the `a² → 0` limit does not reproduce the per-person model exactly: one shared intercept couples the people, which the solver check caught (section 12). For `zero` (a new person with no labels) the **average** of the training people's intercepts is used. `pool` uses one set of intercepts for everyone.

### 11.4 Fitting it exactly: the multi-person kernel

Writing `w_s = w_shared + v_s` on 7,812 features × 14 people directly would mean about 117,000 weights per class. Instead, note that the model is an ordinary L2 logistic regression on **augmented features**:

```
φ(x of person s) = [ a·x ,  0, …, 0, b·x (in slot s), 0, …, 0 ]
```

So its kernel is

```
K(i, j) = a²·(xᵢ · xⱼ) + b²·[person(i) = person(j)]·(xᵢ · xⱼ)
```

By the representer theorem, the optimal weights lie in the span of the training φ's. With the eigendecomposition `K_train = U Λ Uᵀ`, the coordinates `Z = U Λ^{1/2}` reproduce the problem exactly in at most *n* ≈ 1,170 dimensions:

```
train coordinates:   Z_train = K_train · U Λ^{-1/2}      ( = U Λ^{1/2} )
test coordinates:    z_test  = k(x_test, train) · U Λ^{-1/2}
```

A multinomial L2 logistic regression is fitted on `Z_train`, with the same objective as scikit-learn: `C·Σ log-loss + ½·||W||²`, intercepts unpenalised. Eigenvalues below 10⁻¹⁰ × the largest are dropped.

- **Solver:** PyTorch L-BFGS in float64 with strong-Wolfe line search and a gradient tolerance of 1e-6. The largest gradient left at exit is printed at the end of every run.
  - Against a 1e-10 tolerance this is 9 times faster: 0.73 s against 6.8 s per full-size fit.
  - Probabilities change by at most 6e-5, and every predicted class stays the same (measured on 14 synthetic people).
- **Devices:** at start-up, v6 times float64 `eigh` on CPU and GPU, separately for the many small 62 × 62 tangent-space matrices and for the large ~1,200 × 1,200 kernel. Each kind of work goes to the faster device; GPU float64 is not always faster.
- **Efficiency:** for each test person the 13 training people's Gram matrix `G = U Uᵀ` is computed once. Only the test person's blocks (`G_tt`, `G_ts`) are recomputed per fold, because their reference changes with the fold.

### 11.5 The models

| Model | Training data | Weights | Stage |
|---|---|---|---|
| `ts-lr` | test person's training fold | v5, unchanged | main |
| `own` | test person's training fold | v6 features, personal only (`a² = 0`) | main |
| **`mtl`** | 13 people (all trials) + test person's training fold | shared + personal, `a² = b² = 1` | main |
| `zero` | 13 people only; **no labels from the test person** | shared part + average intercepts | main |
| `mtl-low` | as `mtl` | bands below 30 Hz (4–8, 8–13, 13–30) | check |
| `mtl-hi` | as `mtl` | `a² = 4` | more |
| `pool` | as `mtl` | one model, `b² = 0` | more |
| `ts-lda` | test person only | v5's best single model, **chosen after seeing v5**, so secondary | more |
| `ens6` | — | mean of `mtl` and `ts-lda` (secondary, same caveat) | more |

### 11.6 The few-shot curve

For the first repeat's 5 folds, the test person's labelled training trials are cut to **k = 1, 2, 4, 6 per class**, and `own` and `mtl` are fitted on them.
- The tangent reference still uses the whole training fold, **without labels**. This models a new user who records unlabelled data first and then labels a few trials.
- `zero` gives the k = 0 point.

The curve answers: *how many labelled trials does a new person need, and how much does sharing save?*

### 11.7 Stages and the time budget

v5 took 268 minutes on Kaggle against about 1 hour estimated, about 6 times slower than the local CPU. A Kaggle session ends at 12 hours and loses all output, so v6 runs in **stages** and **checks the time before each block of work**:

| Stage | Content | Always runs? |
|---|---|---|
| `main` | shuffled folds: ts-lr, own, mtl, zero, both windows, both tasks | yes |
| `check` | mtl-low (muscle check) and blocked folds (ts-lr, mtl) | while under budget |
| `curve` | few-shot curve | while under budget |
| `more` | mtl-hi, pool, ts-lda, ens6 | while under budget |

**Measured cost:** one test person, `main` stage, phoneme imagined, 14 synthetic people at full size: 19 s on the local 16-core CPU. That gives:

| | Local | Kaggle (about 6 × slower, as v5 was) |
|---|---|---|
| `main` stage | about 13 min | about 1.3 h |
| all stages, plus loading | — | about 8 h |

The default budget is 10.5 h, settable with `EEG_BUDGET_H`. Skipped work is printed as `SKIPPED (time budget …)`. Results are written to `results.csv` after every score, so a timeout still leaves data behind.

### 11.8 New leak paths from pooling people, and their controls

Training across people opens one path that within-person folds never had:

> If different people received the **same label order** inside a block, and EEG **drifts in a similar way** over a session, a shared model could learn "position in the block → label" from the other people and apply it to the test person.

Controls:
1. **A labels-only check** on the real data (`order_across_people.csv`): how often two people have the same label at the same position in the block, against random permutations.
2. **The rest null** goes through the identical pooled pipeline, with the training people's rest windows as sources. Rest windows carry the same drift, so any drift-based shortcut shows up there.
3. **Synthetic case O** (section 12): no signal, identical label order **and** identical drift for every person. The pooled model's imagined − rest gap must stay near 0.
4. **Blocked folds** in the `check` stage.

### 11.9 Pre-declared comparisons

1. **Primary:** pooled task, **net gain** of `mtl` over `ts-lr`, Wilcoxon over people:

   ```
   net gain = (mtl − ts-lr on the imagined window) − (mtl − ts-lr on the rest window)
   ```

   - The first draft used the imagined-window gain alone. Synthetic case O (section 12.3) showed why that is unsafe. With the same label order and the same drift for everyone and **no signal**, the shared model gained +2.5 points over the personal one on the imagined window, because it gained on the rest window too.
   - Subtracting the rest-window gain cancels that.
   - The primary was changed on synthetic evidence only, before any v6 number on real data existed.
2. `mtl` imagined − rest (pooled), Wilcoxon over people.
3. Best-effort: `mtl` against v5's `ens` (22.5%), per person.

v5's per-person values are built into v6, so this comparison and the regression check need no extra run. Everything else (mtl-hi, pool, ts-lda, ens6, the few-shot curve, blocked folds) is secondary.

---

## 12. Testing and validation

### 12.1 Smoke test

```
EEG_SMOKE=1 python eeg_jepa_6.py
```

This runs every stage on 3 synthetic people with 12 channels in about 30 s on CPU, and must exit 0. It last passed on 29 November 2026, with every stage completed and every result table printed.

### 12.2 Solver checks: `kaggle/tests/solver_check6.py`

| Check | Result |
|---|---|
Values are maximum probability differences, at the run tolerance (1e-6), with the strict tolerance (1e-10) in brackets.

| Check | Max probability difference |
|---|---|
| PyTorch L-BFGS logistic regression against scikit-learn's (tol 1e-12), C = 0.01, 0.1, 1 | 3.8e-6, 2.4e-5, 2.0e-5 (3.9e-8, 8.3e-8, 2.7e-7) |
| Kernel logistic regression against logistic regression on 3,000 explicit features (span trick, fully converged sklearn) | 1.7e-5 (7.8e-7) |
| Shared + personal model with a² → 0 against the per-person model | 1.6e-6 (4.8e-8) |

The last check failed at first, with a difference of 7.8e-2, because one intercept was shared across people. Adding per-person intercepts fixed it.

Note: v5's `lr` uses scikit-learn's default tolerance (1e-4), so it differs from a fully converged fit by up to about 2e-3 in probability. That is harmless, and v6 keeps it unchanged for the regression check.

### 12.3 Synthetic test of v6: `kaggle/tests/shared_test6.py`

These are 6 synthetic people at real size: 62 channels, 12 trials per class, the two-block order, slow drift over the session, and 3 × 5-fold CV. Pooled task, % balanced accuracy (chance 18.2):

Net gain = (mtl − ts-lr on imagined) − (mtl − ts-lr on rest).

| Case | Data | ts-lr imagined / rest | own imagined / rest | **mtl** imagined / rest | zero imagined / rest | mtl net gain over ts-lr | Verdict |
|---|---|---|---|---|---|---|---|
| A | no signal; own order and drift | 17.2 / 17.8 | 17.1 / 17.8 | 16.2 / 17.3 | 18.2 / 16.8 | −0.5 | pass: nothing found where nothing exists |
| O | no signal; **same order and same drift for everyone** | 15.2 / 14.7 | 15.2 / 14.7 | 17.7 / 18.4 | **27.0 / 27.0** | −1.2 | see below |
| S | weak signal (0.25) **shared** by everyone | 16.9 / 14.9 | 16.9 / 15.0 | **19.5 / 14.6** | 20.8 / 19.9 | **+2.9** (5/6 people) | pass: sharing recovers a signal the per-person model barely sees (imagined − rest: +5.0 against +2.0) |
| P | clear signal (0.6), **different per person** | 24.3 / 18.2 | 24.3 / 18.2 | 24.7 / 16.6 | 18.4 / 13.7 | +2.0 | pass: sharing costs nothing when people differ |

**What case O teaches:**
- This is the new leak path (section 11.8), made real on purpose. The zero-shot model learned "position in the block → label" from the other people's shared drift. It scores 27% on **both** windows, far above chance, with no signal.
- The rest null catches it: imagined − rest = 0.0, and the null check would flag a rest score that high.
- The shared model also gained +2.5 points on the imagined window **alone**. That is why the primary comparison was changed to the net gain, which is −1.2 here.
- On the real data, `order_across_people.csv` shows whether people share their label order. If they do not, this path is closed anyway.

Runtime: 3–17 min per case, 6 people, `main` stage only, local CPU.

### 12.4 Earlier synthetic tests

- **`kaggle/tests/leak_test5.py` (v5):** with no signal, imagined − rest stayed near 0 (−0.6 with random order; +2.4 with clustered order). A clear signal (0.6) was detected by `ens` at +14.8. A weak signal (0.25) was not detectable per person (ens +1.3, ts-lr −0.1). That last case is exactly the one shared weights are meant to fix.
- **`kaggle/tests/leak_test.py` (v4):** validated the blocked folds and the re-centring arm.

---

## 13. Repository layout and how to run

```
EEG/
├── ARCHITECTURE.md              ← this file
├── datasets/README.md           dataset contents, licences, citations
├── docs/
│   ├── architecture_improvements.md   v2-era review of 62 ideas (historical)
│   ├── project-compute-intake.md      compute request (OUT OF DATE, v3 claims)
│   └── research/                      notes on RL layers and time-frequency front ends
├── kaggle/
│   ├── eeg_jepa_1.py … eeg_jepa_6.py  one script per version (Jupytext-style # %% cells)
│   ├── eeg_jepa_4_large.py            v4 at large size, GPU-server edition, all groups, resumable
│   ├── eeg_jepa_4_large_results.py    merges the v4 large group outputs
│   ├── eeg_jepa_5_large.py            v5 protocol in full with the large JEPA and controls, GPU edition
│   ├── tools/make_large_gpu.py        builds both large scripts from v4/v5 (edit tools/*, then rebuild)
│   ├── build_notebook.py              .py → .ipynb
│   ├── tests/
│   │   ├── leak_test.py               v4 synthetic leak test
│   │   ├── leak_test5.py              v5 synthetic leak test
│   │   ├── solver_check6.py           v6 solver checks
│   │   └── shared_test6.py            v6 synthetic test (cases A, O, S, P)
│   ├── pull.py, push_all.sh           Kaggle dataset-pull notebooks
│   └── README.md                      getting the datasets on Kaggle
├── trained scripts/                   built notebooks, one per version (eeg_jepa_6.ipynb is next to run)
├── results/v4_std, v5_std/            result CSVs of the v4 and v5 Kaggle runs
├── standard_results/                  output of kaggle/standard_compare.py (work in progress)
├── requirements.txt, README.md, LICENSE (MIT, code only)
├── scripts/                           dataset download scripts
└── logs/                              download logs
```

### GitHub releases

- **`karaone-cache`:** the preprocessed Kara One files for all 14 people, with SHA256 checksums. Upload them as a Kaggle dataset, inside a `cache/` folder, to skip the download.
- **`v4-base-backbones`:** v4's three pretrained JEPA backbones.

### Running v6 on Kaggle

1. Import `trained scripts/eeg_jepa_6.ipynb` into a new Kaggle notebook.
2. **Add Input → Your Work → Notebooks → the eeg-jepa-5 output.** v5 wrote the cache there. This skips the 50-minute download (v5 spent about 200 s per person loading).
3. Turn Internet on (needed only if the cache is not found). A GPU is optional: v6 picks the faster device itself.
4. **Save & Run All.** Expect several hours; the `main` stage comes first.
5. Check, in this order:
   1. the order tables (both p > 0.05)
   2. `Regression check … PASSED`
   3. the `PRE-DECLARED` block
   4. `Null check passed`
   5. the gains table (including `mtl-low → mtl`)
   6. the few-shot curve
   7. the blocked folds.

### Large runs (v4 large, v5 large): GPU-server editions

These produce trained **large** JEPA transformers and evaluate them:
- dim 256, depth 8, 8 heads, about 6.9M parameters
- the v2 "large" setting: pretraining lr 2e-4, EMA 0.998.

Both are built for a big GPU (A100, H100, L40S) and also run on smaller ones. Each notebook does everything end to end: download, preprocessing, pretraining, training, evaluation and results.

| Notebook | What it runs |
|---|---|
| `eeg_jepa_4_large.ipynb` | v4 unchanged in method (every model, the 11-way blocked protocol, rest nulls, checks), large size, **all 3 person groups in one run** |
| `eeg_jepa_5_large.ipynb` | v5's protocol **in full** (3 × 5 shuffled folds plus blocked folds), with `ts-lr`, `scratch`, `jepa`, `jepa-cov`, `jepa-cov-low` (input and covariance bands below 30 Hz) and `ens-l`, on both windows |
| `eeg_jepa_4_large_results.ipynb` | merges v4 large outputs, only when groups were run separately |

The v5 large checks:
- **regression:** `ts-lr` must reproduce v5's table, since it uses the same code and the same 3 × 5 folds
- **pretraining:** `scratch` → `jepa`
- **covariance stream:** `jepa` → `jepa-cov`
- **muscle:** `jepa-cov-low` → `jepa-cov`.

**Pre-declared:** `jepa-cov` against `ts-lr`, pooled net gain (imagined gain − rest gain); and `ens-l` against v5's `ens`.

**What changed for big GPUs.** The method, folds and seeds are unchanged.
- **bf16 and TF32:** bf16 mixed precision with no loss scaling, and TF32 matrix multiplies, where the GPU supports them.
- **Data on the GPU:** each person's recordings and trials stay on the GPU, and training crops are cut there. The random draws are the same, so the crops are identical: the smoke-test scores match the earlier version exactly.
- **Faster inference and covariances:** inference batches of 256, and covariance batches of 256.
- **Parallel data preparation:** download and preprocessing of several people at once (`EEG_DL_WORKERS`). The raw preprocessing writes each cache file atomically.
- **Two data paths:** `EEG_DATA=raw` downloads from the University of Toronto and preprocesses; `EEG_DATA=release` downloads the GitHub cache release, SHA256-checked.
- **Any platform:** Kaggle, Colab or any Linux server. `EEG_OUT` and `EEG_INPUT` override the detected paths.
- **One run, resumable:**
  - Finished people, pretrained JEPAs and multi-subject models are reused from the output folder, or from earlier outputs under `INPUT`. v5 large also reuses v4 large's JEPAs.
  - `EEG_GROUPS` splits the groups over several GPUs.
  - `EEG_BUDGET_H` stops a run before a time limit.
- **A Settings cell at the top** of each notebook sets all of this.

**Saved:**
- every trained network: `weights/<person>/…pt`, float16 by default (`EEG_SAVE_FP32=1` for float32), with its trial indices. v5 large saves the networks of the repeats listed in `EEG_SAVE_REPEATS` (default `0`).
- the full pretrained JEPAs
- test-fold probabilities
- `results.csv` and the tables.

**Rough cost on one A100 (estimates, not measured):**

| Run | Time | Output |
|---|---|---|
| v4 large | about 8–12 h | about 7 GB |
| v5 large | about 15–25 h (5 deep models × 2 windows × 15 folds × 2 tasks per person, plus blocked folds) | about 30 GB with repeat-0 networks in float16 |

Several GPUs: run one group per GPU with `EEG_GROUPS`.

**Tested:**
- Both pass smoke tests on CPU (synthetic data), including a stop and an in-place resume. The resume reuses the JEPA without pretraining again.
- The GitHub-release data path was tested on one participant: downloaded and checksum-verified.

**Recommended order:**
1. v4 large (`EEG_DATA=release` is fastest).
2. v5 large, with v4 large's output folder as `EEG_INPUT` (or the same `EEG_OUT`). It reuses the pretrained JEPAs.

### Local commands

The Python used for development is `…\Python313\python.exe`, with numpy, scipy, scikit-learn, pandas and torch 2.10 CPU.

```
cd kaggle
EEG_SMOKE=1 python eeg_jepa_6.py                      # smoke test, ~30 s
python tests/solver_check6.py eeg_jepa_6.py            # solver checks
python tests/shared_test6.py eeg_jepa_6.py 6 AOSP      # synthetic test
python build_notebook.py eeg_jepa_6.py "../trained scripts/eeg_jepa_6.ipynb"
```

---

## 14. Results so far

### v5 (Kara One, 14 people, within-block, shuffled 3 × 5-fold)

**Trial order inside blocks:** random for all 14 people. Lag-1 p > 0.05 everywhere (MM18 phoneme is borderline at 0.050), and class-by-thirds χ² p > 0.05 everywhere.

**Headline, pooled task (chance 18.2%), mean over people:**

| Model | Imagined | Rest | Imagined − rest | People above rest | p (vs rest) | p (vs chance) |
|---|---|---|---|---|---|---|
| ts-lr (pre-declared headline) | 20.5 | 17.6 | +2.9 | 9/14 | 0.084 | 0.084 |
| ts-fine | 21.0 | 17.4 | +3.6 | 9/14 | 0.039 | 0.064 |
| ts-low | 19.7 | 17.0 | +2.7 | 10/14 | 0.058 | 0.196 |
| ts-sel | 21.5 | 18.1 | +3.4 | 10/14 | 0.079 | 0.025 |
| ts-lda | 23.6 | 17.2 | +6.4 | 12/14 | 0.009 | 0.012 |
| bp-lr | 19.7 | 16.9 | +2.7 | 10/14 | 0.030 | 0.272 |
| **ens (pre-declared best effort)** | **22.5** | **16.8** | **+5.8** | **11/14** | **0.005** | **0.013** |

**Per task (ens):**
- phonemes: 18.2 (chance 14.3), +5.9 over rest, p = 0.003
- words: 30.2 (chance 25.0), +5.6 over rest, p = 0.048

**Null check:** passed. No rest score is significantly above chance; phoneme rest scores sit *below* chance, as expected.

**Blocked folds (sensitivity):** pooled ens +5.4 over rest, ts-lr +3.5. These agree with the shuffled folds.

**Muscle check:**
- Words decode as well without 30–45 Hz (ts-low 29.1 vs ts-fine 29.8).
- Phonemes drop to chance without it (ts-low 14.4). Adding 30–45 Hz brings them back (+1.5, p = 0.055).
- So the phoneme signal may be partly muscle.

**Other observations:**
- ts-sel's picks are spread evenly across band sets and C values, which is typical of a weak per-person signal.
- People differ a lot: MM10 34%, MM09 29%, MM14 28%; MM05, MM11, MM12, MM16 and MM20 sit at 18–19% (pooled ens).

**Plain-language summary:** inside each block, a tangent-space ensemble decodes Kara One imagined speech at 22.5% (11 classes with the block known, chance 18.2%). That is 5.8 points above a matched rest-window null (p = 0.005, 11 of 14 people). The phoneme part may include muscle activity.

### v4 (blocked folds, 11-way, chance 9.1%): for the record

| | eegnet | ts-lr | ts-lr-rc | scratch | jepa | jepa-cov | jepa-cov-rc | msup | ensemble |
|---|---|---|---|---|---|---|---|---|---|
| Imagined | 7.7 | 15.9 | 12.4 | 6.5 | 8.7 | 14.2 | 12.6 | 13.1 | 14.1 |
| Rest | — | 12.8 | 10.4 | — | — | 12.7 | 10.6 | — | 12.3 |

These numbers include the block shortcut (section 7).

### v6

*To be filled in after the Kaggle run:*
- regression check
- pre-declared rows 1–3
- null check
- `mtl-low → mtl`
- few-shot curve
- zero-shot
- blocked folds.

---

## 14a. Weight-space programming (v4 and v5 edits)

**Question:** can a trained decoder improve by changing a small, explicit set of its output weights, without retraining the network?

| Where | Material |
|---|---|
| `weight_space_prog_output/` | paper and methods report |
| `kaggle/standard_compare.py`, `kaggle/v4_*.py`, `kaggle/v5_*.py` | code |
| `standard_results/` and release `wsp-v1` | per-fold predictions |

**Protocol:** v5's 3 × 5 within-participant shuffled folds, identical for every configuration. Calibration and selection use only data from the outer training fold. Matched rest, contiguous-fold and low-pass controls are also run.

| Configuration | Phonemes (chance 14.29) | Words (chance 25) |
|---|---|---|
| v4 original hybrid (JEPA + covariance logits) | 16.58 | 28.49 |
| v4 branch scaling: one scalar `a` rescales both heads, chosen per fold | 16.25 | 28.31 |
| v4 class intercepts: regularised per-class offsets `d` on the summed logits | 17.62 | 28.66 |
| v4 frozen JEPA features + shrinkage LDA (20%) and six-band covariance LDA (80%); words: shared-and-personal ridge | **19.77** | 29.55 |
| v5 equal-weight ensemble (unchanged) | 18.15 | **30.23** |
| v5 global mixture edit (one member up-weighted) | 18.29 | 29.46 |
| v5 class-specific simplex weights | 17.89 | 30.08 |

**Findings:**
1. **Direct edits change few parameters and gain little.** Intercepts are 7 or 4 numbers per model and gave +1.04 points on phonemes. Branch scaling lowered both tasks. No v5 edit beat equal weighting on the two-task mean.
2. **The packaged v4 phoneme decoder is a new readout on frozen features,** not an edit. It adds +3.19 points over the original hybrid, and +4.63 over the earlier frozen ridge head (bootstrap 95% CI +1.91 to +7.32; 10 of 14 people improve). It also changes pooling, features and classifiers, so freezing alone is not isolated.
3. **Controls weaken it:**
   - Without 30–45 Hz it falls to 14.52%, which is chance (paired drop 5.25, CI 2.91–7.96). That is the same high-frequency dependence v5's phonemes showed, and the band where muscle (EMG) lives.
   - On contiguous folds its ranking reverses: 15.46% against 17.86% for the earlier frozen head.
   - v4 word accuracy is close to its shuffled rest null (29.55% against 28.51%).
4. **Selection bias:** every configuration was compared on the same 14 people, so the best numbers carry selection bias. Confirmation needs independent sessions.

**Packaged models:** release `wsp-v1`.
- v4: 3 frozen JEPA checkpoints, per-participant phoneme heads, word ridge readouts.
- v5: 28 fitted ensembles.
- All are fitted on all eligible imagined trials. `weight_space_prog_output/predict.py` runs them on new trials.

## 15. Limitations and risks

1. **Small N.** 14 people means Wilcoxon p-values are coarse, and one or two people can move a mean by a point.
2. **Multiple comparisons.** v5 reports 7 models × 3 tasks. Only the pre-declared rows should be read as confirmatory. v6 keeps the same discipline.
3. **No untouched held-out data.** Kara One has now been looked at many times, so any model chosen *after* seeing results (such as ts-lda) carries selection bias. Leave-one-person-out results (v6's `zero`) and an independent dataset are the honest remedies.
4. **Muscle.** The phoneme signal depends on 30–45 Hz. Sharing across people could make a shared muscle pattern stronger, so `mtl-low` must be read alongside `mtl`.
5. **Weak effect.** Even the best result is about 4–6 points above chance: real, but far from usable communication.
6. **The 11-way literature.** Many published Kara One numbers use protocols that include the block shortcut, so direct comparisons are unsafe.
7. **Runtime.** Kaggle CPU time is about 6 times the local estimate; v6's time budget guards against losing a run.
8. **Out-of-date documents.** `docs/project-compute-intake.md` still carries the overturned v3 claims.

---

## 16. Roadmap

1. **Run v6 on Kaggle**, then fill in section 14 and decide:
   - **If `mtl` > `ts-lr`** (primary comparison) and the null and muscle checks are clean, shared weights become the base for everything after.
   - **If not,** the signal is mostly person-specific, and the few-shot curve shows how much calibration a new user would need.
2. **Attempted speech.** Move to a dataset or condition with attempted (overt or mimed) speech, which has a stronger signal, and carry the same evaluation over: matched null, within-block, pre-declared.
3. **More people.** Add other public imagined-speech datasets (ASU, BCI 2020, ds004196) as extra *training people* for the shared part, with an alignment step for different channel layouts. This is also the condition under which deep models (JEPA, CBraMod, Mamba) could pay off, because pretraining needs far more people than Kara One has.
4. **Independent confirmation.** Test the final pre-declared model on a dataset it has never touched.
5. **Language-model weight-space programming (considered, not pursued for accuracy).** The targeted edits we did run are in section 14a. arXiv 2611.22055 (POSTECH, building on Takehi et al.'s blog post) has a language model write weights by hand. It works when inputs have nameable meanings (words, or concepts from a pretrained encoder) but stays far below gradient training on raw pixels (CIFAR-10 21–28% against 71%). EEG covariances are like pixels in this sense, and nobody can write down what imagined "/iy/" looks like. The one transferable idea, written starting weights followed by brief training, could be tested later inside v6's leave-one-person-out setup.

---

## 17. Glossary

| Term | Meaning |
|---|---|
| Balanced accuracy | mean per-class recall; chance is 1/K for K classes regardless of class balance |
| Block | one of the two contiguous parts of a Kara One session: phonemes, then words |
| Blocked folds | CV folds made of contiguous trials, with a purge gap |
| Covariance (band) | 62 × 62 matrix of how channels vary together within one frequency band |
| EMG | electrical activity of muscles; contaminates EEG mostly above 30 Hz |
| Few-shot | the test person provides only k labelled trials per class |
| JEPA | Joint-Embedding Predictive Architecture, self-supervised pretraining that predicts embeddings of masked input |
| Kernel trick (here) | fitting a linear model through the matrix of trial-by-trial dot products, which is exact for L2-penalised models |
| Multi-task learning | fitting related models (one per person) jointly, sharing part of their parameters |
| Null (rest) | the same pipeline run on the rest window before each trial, which cannot contain the word |
| Pooled task | (7 × phoneme + 4 × word) / 11: 11-way balanced accuracy when the block is known |
| Re-centring | moving each person's covariances so their mean sits at the identity (0 in tangent space) |
| Stretching | rescaling each person's tangent vectors to a common spread |
| Tangent space | a flat approximation of the curved space of covariance matrices around a reference point |
| Wilcoxon signed-rank | a non-parametric paired test over people |
| Zero-shot | decoding a person without any of their labelled trials |

---

## 18. References

- Zhao, S. & Rudzicz, F. (2015). Classifying phonological categories in imagined and articulated speech. *ICASSP*. (Kara One)
- Barachant, A., Bonnet, S., Congedo, M. & Jutten, C. (2012/2013). Multiclass brain–computer interface classification by Riemannian geometry; Classification of covariance matrices using a Riemannian-based kernel for BCI applications.
- Zanini, P., Congedo, M., Jutten, C., Said, S. & Berthoumieu, Y. (2018). Transfer learning: a Riemannian geometry framework with applications to brain–computer interfaces. *IEEE TBME*. (re-centring)
- Rodrigues, P. L. C., Jutten, C. & Congedo, M. (2019). Riemannian Procrustes analysis: transfer learning for brain–computer interfaces. *IEEE TBME*. (stretching)
- Evgeniou, T. & Pontil, M. (2004). Regularized multi-task learning. *KDD*. (shared + personal weights)
- Daumé III, H. (2007). Frustratingly easy domain adaptation. *ACL*. (the feature-augmentation form of shared + personal models)
- Lawhern, V. et al. (2018). EEGNet: a compact convolutional neural network for EEG-based BCIs. *J. Neural Eng.*
- Assran, M. et al. (2023). Self-supervised learning from images with a joint-embedding predictive architecture. *CVPR*. (JEPA)
- Ok, H. & Lee, J. (2026). Weight-space programming doesn't need Transformers. arXiv 2611.22055.
- Takehi, R., Teoh, J., Zhang, A. & Khattab, O. (2026). Sparks of weight-space programming. Blog post.
