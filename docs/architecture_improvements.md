> **Historical (v2 era).** This review planned v3. Its results tables use the 11-way task, which includes the Kara One block shortcut found later; see [ARCHITECTURE.md](../ARCHITECTURE.md) section 7.

# EEG-JEPA: architectural improvements

**From a long list of 62 ideas down to five.** Written 17 Nov 2026, after the eeg-jepa-2 and eeg-jepa-2-large runs.

---

## The five, in one table

| # | Addition | What it fixes | Expected gain | Evidence |
|---|---|---|---|---|
| 1 | **Covariance (Riemannian) stream** fused into the transformer as extra tokens | The model never sees the channel-to-channel structure that classic BCI methods use | BCI 2020: large (+15–25 points over the current 22%); Kara One: +1–4 | Strong: a plain covariance classifier already scores **48%** on BCI subject 1 with our own preprocessed data |
| 2 | **Subject-conditioned multi-subject training** (subject layer + alignment, then calibration) | Pooling people fails (BCI at chance); 1,500 labelled Kara One trials from other people go unused | BCI: from chance to per-subject level; Kara One: +1–5 | Moderate: speech-decoding work at Meta (Défossez 2023, 723-participant study) |
| 3 | **Pretrained foundation encoder (CBraMod) as a second stream**, fused by gated cross-attention | Our JEPA learns from only ~1 day of EEG and stops improving early | BCI: +5–10; Kara One: 0–4 | Strong on BCI 2020 itself (CBraMod 53.7% vs EEGNet 44.1%); weak in general benchmarks |
| 4 | **Subject-adaptive self-supervision**: keep training JEPA on the target person's own unlabelled EEG, plus test-time training | Every person's brain signals differ; the model never adapts to the test person before using their labels | BCI: +3–10; Kara One: +1–4 | Strong on BCI 2020 itself (NeuroTTT: 47.3% → 58.9%) |
| 5 | **Mixed-architecture stacking ensemble** with a fine-resolution bidirectional Mamba member | Seed ensembles add nothing because the members are too alike | +1–3 over the best single model | Moderate, general; this is where the sub-quadratic model earns its place |

**Your two named ideas, the verdicts:**
- **Sub-quadratic models (Mamba and similar):** not as a replacement backbone. They make sense only as ensemble member #5, with much finer tokens. See [section 5](#5-verdicts-on-the-two-ideas-you-named).
- **A reinforcement-learning layer:** no. Every RL use in this setting has a plain-gradient substitute that is better suited to tiny data. See [section 5](#5-verdicts-on-the-two-ideas-you-named).

**Step 0, which must come first (not architecture):** fix how we score BCI 2020, and test Kara One on more people. Without this, none of the five can be measured. See [section 7](#7-run-plan).

---

## 1. What the results say (the diagnosis)

### Results from the two eeg-jepa-2 runs (balanced accuracy)

| Test | Chance | EEGNet | Transformer, no pretraining | JEPA base | JEPA large |
|---|---|---|---|---|---|
| Kara One, within-subject (4 people) | 9.1% | 12.4% | 16.1% | **20.0%** | 18.8% |
| FEIS, within-subject (5 people) | 6.3% | 6.6% | 5.6% | 5.1% | 4.8% |
| BCI 2020, all people pooled | 20% | 20.9% | 20.5% | 22.3% | 19.6% |
| Cross-subject, every dataset | — | chance | chance | chance | chance |

### Bottlenecks, with the evidence for each

| ID | Bottleneck | Evidence | How sure |
|---|---|---|---|
| **B1** | **Very few labels per person**: about 12 per class in Kara One, 10 in FEIS | Fixed by the datasets | Certain |
| **B2** | **Pooling people into one plain model fails** | BCI 2020 pooled: EEGNet 20.9%. Trained on subject 1 alone, a classic covariance classifier on the same preprocessed data scores **48%** (5-fold CV inside training 42.7%). Published per-subject results on this dataset: 44–59%. The NeuroTTT authors also report chance-level cross-subject results for CBraMod and LaBraM | High |
| **B3** | **Weak pretraining** | Corpus ≈ 10 Kara One + 16 FEIS + 15 BCI people. In both runs the loss bottoms out near step 500 and then rises to a plateau. The large model gave no gain | High |
| **B4** | **Supervision we throw away** | (a) Within-subject models never see the ~1,500 labelled Kara One trials from other people. (b) The heard, prepared and overt-speech stages of every Kara One and FEIS trial are discarded | Certain |
| **B5** | **Representation gaps** | No explicit channel-covariance features (the thing the 48% classifier uses); 45 Hz cutoff; coarse 0.25 s tokens; the moment of imagining inside the 5 s window is unknown | Medium |
| **B6** | **Measurement noise** | 4 Kara One test people (561 trials): pooled SE ≈ 1.7 points. One person moved 30% → 33%, others 5 points between runs | Certain |
| **B7** | **FEIS carries no decodable signal for any model**, EEGNet included | All models at or below chance | High for these models |

### What the evidence does and doesn't show

- **Pretraining helps on Kara One**: +3.9 points over the same transformer without pretraining (base run). JEPA won for 3 of 4 people in both runs. With 4 people this is suggestive, not proven.
- **The transformer design itself helps too**: +3.7 points over EEGNet without any pretraining.
- **BCI 2020's 22% is a protocol problem, not a model ceiling.** This is the single most useful finding.
- **Leakage caution for Kara One.** A University of Essex group warns that speech-imagery results can be inflated by slow drift and trial-order effects. They also question why classic covariance classifiers succeed in speech imagery, and they cite a failed replication of Kara One results (10–20 point gaps). I could not open their papers (the server refused), so this rests on search summaries. A cheap check is in step 0.

---

## 2. The long list: 62 ideas

Each idea is tagged with the bottleneck it targets and an evidence level:
- **S:** strong, measured on our own datasets or a close match.
- **M:** moderate, measured on small scalp-EEG data.
- **W:** weak, indirect, or from very different data.
- **–:** none found.

### A. Sequence backbone and token mixers

| ID | Idea | Targets | Evidence |
|---|---|---|---|
| A1 | Replace the transformer with bidirectional Mamba-2 | B5 | W: FEMBA wins on efficiency, at 21k-hour pretraining scale |
| A2 | Hybrid: interleave attention and Mamba blocks (Jamba-style) | B5 | W: FA-STTM reports gains on motor imagery (snippet only) |
| A3 | Criss-cross attention: separate spatial and temporal heads (CBraMod) | B5 | M |
| A4 | Perceiver latent bottleneck, montage-independent (LUNA) | B6-montage | W |
| A5 | xLSTM or RWKV recurrent mixers | B5 | – |
| A6 | Learned gate mixing several mixers in each block | B5 | – |
| A7 | Much finer tokens (8 samples), made affordable by sub-quadratic mixers | B5 | W |
| A8 | Multi-scale patching (0.125 / 0.25 / 0.5 s tokens) | B5 | W |

### B. Self-supervised objective

| ID | Idea | Targets | Evidence |
|---|---|---|---|
| B1 | LeJEPA / SIGReg: drop EMA and regularise embeddings toward a Gaussian | B3 | W: Laya, clinical EEG |
| B2 | VICReg variance and covariance terms on JEPA | B3 | W |
| B3 | data2vec-style multi-layer targets | B3 | W |
| B4 | Extra pretext tasks: predict band power, stopped band, amplitude scale | B3 | M: used in NeuroTTT |
| B5 | Hybrid JEPA + masked reconstruction (EEGPT-style) | B3 | M |
| B6 | Contrastive loss between two augmented views | B3 | W |
| B7 | Masking curriculum, easy to hard | B3 | – |
| B8 | Keep the JEPA loss running during fine-tuning (joint training) | B1, B3 | M |

### C. Pretrained foundation models and external data

| ID | Idea | Targets | Evidence |
|---|---|---|---|
| C1 | CBraMod as a second, frozen-then-tuned stream with fused tokens | B3 | S on BCI 2020 |
| C2 | Swap in LaBraM, EEGPT or REVE as the whole backbone | B3 | M |
| C3 | Distil a foundation model into our encoder | B3 | W |
| C4 | Pretrain our JEPA on large public corpora (TUEG is gated; HBN; PhysioNet MMIDB) | B3 | M |
| C5 | 3D electrode-coordinate position encoding instead of name embeddings | B3, montage | M |

### D. Spatial and geometric modelling

| ID | Idea | Targets | Evidence |
|---|---|---|---|
| D1 | Band-wise covariance → tangent-space tokens fused into the transformer | B5, B1 | S (local 48% test) |
| D2 | SPDNet stream: learnable BiMap / ReEig / LogEig layers | B5 | M |
| D3 | Graph neural net with connectivity edges, or attention bias | B5 | W |
| D4 | Learned CSP-like spatial filter layer before tokenising | B5 | M |
| D5 | Region tokens (left perisylvian, motor, frontal) | B5 | W |
| D6 | Surface Laplacian or average re-referencing | B5 | W |
| D7 | Euclidean / Riemannian alignment per person | B2 | M (He & Wu 2019) |

### E. Input representation

| ID | Idea | Targets | Evidence |
|---|---|---|---|
| E1 | High-gamma branch up to 100 Hz for Kara One and BCI | B5 | W: speech-muscle (EMG) contamination risk |
| E2 | Learnable SincNet filter bank front end | B5 | W |
| E3 | Time-frequency (STFT or wavelet) token stream | B5 | M |
| E4 | Vector-quantised neural tokeniser (LaBraM-style) | B3 | W |
| E5 | Multiple-instance learning over sub-windows to find when imagining happens | B5 | W |
| E6 | Artefact removal (ICA / ASR) as a fixed front end | B5 | W |

### F. Speech structure, unused trial stages, extra modalities

| ID | Idea | Targets | Evidence |
|---|---|---|---|
| F1 | Use the heard / prepared / overt stages as extra labelled data, with a stage embedding | B4, B1 | W–M: +3–5 points on word pairs, +1.3 (not significant) on 5 classes |
| F2 | Contrastive alignment of one trial's imagined, heard and spoken stages | B4 | W |
| F3 | Phonological feature heads (voicing, place, manner, nasality) | B1 | W |
| F4 | Align EEG with speech-model embeddings (wav2vec 2.0 / HuBERT), CLIP-style | B4 | W for EEG: Défossez EEG top-10 only 17.7–25.7% |
| F5 | Classifier built on label or phoneme embeddings | B1 | – |
| F6 | Learning with privileged information from Kara One audio and face tracking | B4 | – |
| F7 | CTC phoneme-sequence decoding | B4 | – |

### G. Subject shift and adaptation

| ID | Idea | Targets | Evidence |
|---|---|---|---|
| G1 | Subject layer + FiLM conditioning, train on everyone's labels, calibrate per person | B2, B4 | M |
| G2 | Per-subject LoRA adapters trained together | B2 | M |
| G3 | Adversarial subject invariance (DANN) | B2 | W: hurts when per-person signal matters |
| G4 | Domain-specific batch norm per person | B2 | M (TSMNet) |
| G5 | Meta-learning (MAML, prototypical networks) | B1 | W: TeleProNet's 93.8% LOSO is implausibly high |
| G6 | Continue JEPA on the target person's unlabelled EEG before fine-tuning | B2, B3 | M |
| G7 | Test-time training: self-supervised loss + Tent on test data | B2 | S on BCI 2020 |
| G8 | Hyperalignment / shared response model | B2 | W |

### H. Ensembles and mixtures

| ID | Idea | Targets | Evidence |
|---|---|---|---|
| H1 | Mixed-architecture stacking (transformer, Mamba, covariance, CNN, CBraMod) | B1 | M |
| H2 | Mixture-of-experts routed by band or person | B2 | W |
| H3 | SWA / model soups | B1 | M |
| H4 | Snapshot ensembles | B1 | W |
| H5 | Random-subspace ensembles over bands, channels, windows | B1 | M |
| H6 | Distil the ensemble into one model | – | W |

### I. Reinforcement learning and search

| ID | Idea | Targets | Evidence |
|---|---|---|---|
| I1 | RL channel selection | B5 | W |
| I2 | RL time-window selection | B5 | W: 74.4% full signal vs 73.4% random segments, no clear gain |
| I3 | RL augmentation-policy search | B1 | W |
| I4 | Neural architecture search | – | W |
| I5 | Bandit dynamic ensemble selection | B1 | – |
| I6 | Closed-loop error-potential rewards | – | Online only, not applicable |

### J. Label-efficient training

| ID | Idea | Targets | Evidence |
|---|---|---|---|
| J1 | Diffusion-based augmentation or representation (Diff-E) | B1 | W |
| J2 | Same-class mixup / cutmix for EEG | B1 | M |
| J3 | Pseudo-labels on unlabelled trials (FixMatch) | B1 | W |
| J4 | Supervised-contrastive or prototype head | B1 | M |
| J5 | Supervised pre-training on large motor-imagery sets | B3 | W |
| J6 | Transductive use of the unlabelled BCI 2020 test set | B1 | M |

### K. Unconventional

| ID | Idea | Targets | Evidence |
|---|---|---|---|
| K1 | Couple an LLM to EEG tokens (NeuroLM) | – | – for classification at this scale |
| K2 | In-context learning over a person's labelled trials | B1 | – |
| K3 | KAN layers | – | – |
| K4 | Spiking or capsule networks | – | W |
| K5 | Neural ODE / liquid networks | – | – |
| K6 | Retrieval: kNN on embeddings as a second classifier | B1 | W |

---

## 3. Round 1: the cut (62 → 14)

An idea had to pass all five rules:
1. **It targets a bottleneck we have actually measured.** The strongest are B2 (pooling fails), B4 (unused labels), B5 (representation), B1 (few labels) and B3 (weak pretraining).
2. **It has evidence on small scalp-EEG data,** or a direct local measurement.
3. **It is a structural change,** not a size or learning-rate tweak.
4. **It fits Kaggle's 12-hour sessions.**
5. **One ablation can isolate its effect.**

| Cut | Reason |
|---|---|
| A1, A5, A6 (replace the backbone) | Our sequences are at most 768 tokens, so attention cost is no issue. No head-to-head small-data evidence (rules 1 and 2). |
| A3, A4, A8 | Real but small expected gains; they rework the backbone without targeting a measured bottleneck. |
| A2 (hybrid blocks) | Folded into H1 as the Mamba member rather than replacing the backbone. |
| B2, B3, B6, B7 | No small-EEG evidence; B7 is close to a hyperparameter (rule 3). |
| C2 | Overlaps C1. Swapping the whole backbone throws away our pretraining gain on Kara One. |
| C3 | The weaker way to use a foundation model, since C1 keeps both. |
| C5 | Only matters together with C4. |
| D3, D5, D6 | Weak evidence; D1 captures the spatial structure more directly. |
| E2, E4, E6 | Weak evidence; E6 also risks removing signal. |
| F2, F5, F6, F7 | No evidence on EEG at our scale; F7 needs sequence labels we don't have. |
| F4 | On EEG, even the best published result is only 17.7–25.7% top-10. Too weak for 11 classes. |
| G3 | Adversarial invariance strips out the person-specific signal that within-subject decoding needs. |
| G5 | The flagship result is implausibly high; meta-learning gains don't hold up on noisy EEG. |
| G8 | Built for fMRI, little EEG evidence. |
| H2, H4, H6 | Weak evidence. H6 is an efficiency step, not an accuracy one. |
| I1–I6 (all RL) | See section 5. In short: noisy rewards from tiny validation sets, and a no-gain result in motor imagery. |
| J1, J3, J5 | Weak or mixed evidence. Pseudo-labels at 12–20% accuracy mostly reinforce errors. |
| J6 | Folded into G6/G7. |
| K1–K6 | No evidence for classification at this scale. |

**The 14 that passed:** D1, D2, D4, D7, G1, G2, G4, G6, G7, C1, C4, H1, F1+F3, E1, E3, E5, B1+B4+B8, J2, J4, H3, H5. Merging close variants gives the 14 entries scored below.

---

## 4. Round 2: scoring (14 → 5)

Each entry is scored 0–3 on six criteria, maximum 18:
- **Evidence:** how strong.
- **Severity:** how bad the bottleneck it targets is.
- **Gain:** the expected size of the effect.
- **Measurable:** whether 14 people can detect the effect.
- **Low risk:** 3 means few ways to fail.
- **Low effort:** 3 means easy to build.

| Entry | Evidence | Severity | Gain | Measurable | Low risk | Low effort | **Total** |
|---|---|---|---|---|---|---|---|
| D1+D2+D7 Covariance stream | 3 | 3 | 3 | 3 | 2 | 2 | **16** |
| G6+G7 Subject-adaptive SSL + TTT | 3 | 2 | 2 | 3 | 2 | 2 | **14** |
| C1 CBraMod second stream | 3 | 2 | 2 | 3 | 2 | 2 | **14** |
| G1+G2+G4 Subject-conditioned multi-subject training | 2 | 3 | 2 | 3 | 2 | 2 | **14** |
| H1 Mixed-architecture stacking + Mamba member | 2 | 2 | 1 | 3 | 3 | 1 | **12** |
| B1+B4+B8 SSL objective redesign | 1 | 2 | 1 | 3 | 2 | 2 | 11 |
| E5 Multiple-instance onset search | 1 | 2 | 1 | 3 | 2 | 2 | 11 |
| E1 High-gamma branch | 1 | 1 | 1 | 3 | 1 | 3 | 10 |
| C4 External corpus + 3D coordinates | 2 | 2 | 1 | 2 | 2 | 0 | 9 |
| E3 Time-frequency stream | 1 | 1 | 1 | 3 | 2 | 1 | 9 |
| J2+J4 Same-class mixup + prototype head | 1 | 1 | 1 | 3 | 2 | 2 | 10 |
| H3+H5 Soups / subspace ensembles | 1 | 1 | 1 | 3 | 3 | 2 | 11 |
| F1+F3 Extra stages + phonological heads | 1 | 2 | 1 | 2 | 1 | 1 | 8 |
| D4 Learned CSP layer | 1 | 2 | 1 | 3 | 2 | 3 | 12 |

**Ties at 12.** H1 was chosen over D4: D4 is a subset of what the covariance stream (#1) already provides, and H1 is the one entry that can test a sub-quadratic model fairly.

**Runners-up, if a top-five idea fails:**
1. **SSL objective redesign:** add the NeuroTTT pretext tasks (stopped-band and amplitude-scale prediction) to JEPA and keep the JEPA loss on during fine-tuning.
2. **Multiple-instance onset search** inside the 5 s window.
3. **Extra trial stages with a stage embedding.** This is the most speech-specific idea, but the only measured gain on a 5-class task was +1.3 points and not significant. Overt-speech stages also carry strong muscle signal that won't transfer to imagined speech.

---

## 5. Verdicts on the two ideas you named

### Sub-quadratic sequence models (Mamba, Mamba-2, xLSTM, RWKV, Hyena)

**Verdict: not as a replacement backbone. Yes, as a fine-resolution ensemble member (#5).**

**Why not as a replacement:**
- Their selling point is that cost grows linearly with sequence length instead of quadratically. Our longest input is 62 channels × 12 patches = 744 tokens, which a T4 handles easily. A plain swap buys speed we don't need.
- The best EEG Mamba evidence (FEMBA) is about efficiency, at a 21,000-hour pretraining scale with 78–386M parameters.
- I found no controlled small-dataset comparison against an attention model of the same size.

**Where they do pay off:** very long token sequences that attention cannot afford. For example:
- 8-sample tokens at 256 Hz across 64 channels: about 6,000 tokens per 3 s window.
- Raw 1 kHz Kara One input.

A model at that resolution sees something genuinely different from the current one (fast transients, fine timing). That difference is what an ensemble needs. So the sub-quadratic model enters as ensemble member #5 and stays only if leave-one-member-out shows it helps.

### A reinforcement-learning layer

**Verdict: no. Each RL idea has a better, plain-gradient substitute.**

| RL idea | Problem in our setting | Better substitute |
|---|---|---|
| RL picks channels | The reward is validation accuracy on 16–260 trials, whose noise (±8 points per fold) swamps the signal | Learnable soft channel gates (Gumbel-softmax / concrete selector), trained by backprop |
| RL picks time windows | Measured result in motor imagery: 74.4% with the full signal vs 73.4% with random segments, so no gain | Already covered: the attention-pooling head is soft window selection. Multiple-instance pooling (runner-up) is the stronger version |
| RL searches augmentation policies | Needs thousands of noisy evaluations | Fixed augmentation families, or differentiable augmentation search (CADDA) |
| RL or bandit picks ensemble members | Same reward-noise problem | Stacking with out-of-fold predictions (#5) |
| Error-potential rewards | Online, closed-loop use only; our data is offline | Not applicable |

RL beats supervised learning when there's no labelled target, or when the decision is sequential and interactive. Here every trial has a label, the decision is a single classification, and labels are scarce. Policy gradients estimate the same gradient backprop gives exactly, with far more noise.

---

## 6. The five improvements in detail

### Improvement 1: Covariance (Riemannian) stream

**Idea.** Classic BCI methods describe a trial by how its channels co-vary in each frequency band. This channel-to-channel structure is what scored 48% on BCI subject 1, and our token model only sees it indirectly. We add it as explicit tokens.

**Design.** For each trial crop `x` of shape `(C, T)`:
1. **Band-pass** into K = 4 bands: 4–8, 8–13, 13–30 and 30–45 Hz. Add 45–100 Hz later if improvement E1 is tested.
2. **Covariance** `Σ_k = x_k x_kᵀ / T + shrinkage`, giving `(K, C, C)`.
3. **Per-person recentring** (Riemannian alignment). `Σ̃ = R^{-1/2} Σ R^{-1/2}`, where `R` is the person's mean covariance over all their trials. This uses no labels.
4. **Tangent map** `log(Σ̃)`, keeping the upper triangle: `C(C+1)/2` numbers per band, which is 1,953 for 62 channels.
   - SPDNet variant: first shrink the matrix with a learnable `Wᵀ Σ W` (`C → 16`), then ReEig, then LogEig. This keeps 136 numbers and makes the step trainable.
5. **Tokens.** A `Linear → dim` per band gives K band tokens, plus a learned band embedding. These tokens join the transformer sequence: 744 signal tokens + 4 covariance tokens.
   - The attention head can then weigh them against the signal tokens.
   - In pretraining they act as context only and are never masked targets.

**Where it goes.** A new `CovTokens` module next to `Tokenizer`. `Backbone.forward` concatenates its output to the token sequence. Covariances are computed on the GPU per batch.

**Also run on its own.** Tangent space + logistic regression as a baseline. It is cheap, strong on BCI, and doubles as an ensemble member for #5.

**Ablation.** Fused model with vs without the covariance tokens; also tangent-space LR alone.

**Risks.**
- The Essex group questions why tangent-space classifiers succeed in speech imagery (possible drift or trial-order effects). The check in step 0 tests this.
- A 62×62 covariance from a 3 s crop is noisy, which is why the matrix is shrunk.

**Fetch:** nothing.

---

### Improvement 2: Subject-conditioned multi-subject training

**Idea.**
- **The problem:** a plain pooled model mixes everyone's very different signals and learns nothing (BCI 20.9%). Training on one person alone uses only about 90 trials.
- **The middle path:** one shared model with a small person-specific input layer. It learns from everyone's labels while still letting each person's signals map differently.

**Design.**
1. **Euclidean alignment per person:** `x ← R^{-1/2} x`, using the same `R` as improvement 1. This uses no labels.
2. **Subject layer:** a per-person linear map `C → C` applied before the tokenizer, initialised to the identity (Défossez-style).
3. **Subject conditioning:** a learned subject embedding drives FiLM scale and shift (`γ, β`) on every transformer block's output.
   - Optional alternative: per-person LoRA adapters of rank 4 on attention.
4. **Training.**
   - **Stage A:** supervised training on all labelled trials of the dataset. That means every non-test person, plus the test person's training folds.
   - **Stage B:** calibrate on the test person. Train only their subject layer, FiLM parameters and head, with the shared trunk frozen.

**Where it goes.** A `SubjectAdapter` module wrapping `Backbone`. `fit()` gains a subject-ID input. BCI 2020 uses the same machinery for its pooled model.

**Ablation.** Four runs:
1. Target person only.
2. Plain pooled.
3. Pooled + subject layer.
4. Pooled + subject layer + calibration.

**Risks.**
- A study with 24 people found that adding other people's (overt) trials gave no gain on a 5-class task.
- In a replication, the subject layer gave only a small gain (30.5% → 31.0%), while a subject-embedding variant reached 38.4%.
- Expect most of the benefit on BCI, less on Kara One.

**Fetch:** nothing.

---

### Improvement 3: Pretrained foundation encoder (CBraMod) as a second stream

**Idea.** CBraMod was pretrained on about 27,000 hours of clinical EEG. On BCI 2020 it beats EEGNet by about 10 points (53.7% vs 44.1%). We keep our JEPA encoder, which has its own measured gain on Kara One, and add CBraMod beside it.

**Design.**
1. **Input.** Resample a copy of each crop to 200 Hz and cut it into 1 s patches. That gives CBraMod tokens of shape `(B, C, 3, 200)` for a 3 s crop. Use 4–5 s crops to give it more patches.
2. **Gated cross-attention fusion.**
   - Our tokens are the queries; CBraMod tokens are the keys and values.
   - The block output is multiplied by `tanh(g)`, with `g` initialised to 0, so training starts as exactly our current model (Flamingo-style).
   - Place one such block after layers 2 and 4.
3. **Training.**
   - CBraMod starts frozen for the linear-probe epochs, then is unfrozen with layer-wise learning-rate decay.

**Where it goes.** A `FMBranch` module and a `GatedXAttn` block, inserted into `Backbone` between encoder layers.

**Ablation.** Three runs: ours alone; CBraMod alone, fine-tuned; the fused model.

**Risks.** Recent independent benchmarks show foundation models are only marginally better than task-specific models overall:
- NeuroAtlas (2026)
- NeuralBench-EEG
- a 12-model benchmark (arXiv 2601.17883), in which specialist models trained from scratch remained highly competitive

The gain on BCI 2020 is the best-supported case, and Kara One may gain nothing.

**Fetch:** CBraMod weights from Hugging Face `braindecode/cbramod-pretrained` (safetensors, BSD-3-Clause), loaded with the `braindecode` package. With Internet on, the notebook can download them; otherwise attach them as a Kaggle dataset. Confirm the file name before the run, because the model cards disagree on where the weights are.

---

### Improvement 4: Subject-adaptive self-supervision and test-time training

**Idea.** The test person's own unlabelled EEG is the best guide to how their signals look. Today it is deliberately left out of pretraining. Using it is fair because no labels are involved; it only adapts the model to that person's signal statistics.

**Design.**
1. **Subject-adaptive pretraining.**
   - Before fine-tuning on a test person, run about 1,000–2,000 extra JEPA steps on that person's continuous recording only.
   - Kara One has each person's whole session. BCI 2020 has their training and unlabelled test epochs.
   - Add the NeuroTTT pretext tasks as extra heads: predict which band was removed (4 bands) and which amplitude scale was applied (16 levels).
2. **Test-time training (TTT).**
   - At prediction time, take a few gradient steps on the self-supervised losses for each test batch.
   - Add Tent: minimise prediction entropy, updating only the normalisation layers.
   - Reset the weights after each person.
3. **Leak safety.** Report two variants:
   - **Strict:** adapt only on recording segments outside every test-fold trial window.
   - **Transductive:** also adapt on the unlabelled test trials. This is standard for TTT, but must be labelled as such.

**Where it goes.** A new `adapt_to_subject()` between `pretrain()` and `fit()`, and a `predict_ttt()` alongside `predict()`.

**Ablation.** Four runs: none; adaptive pretraining only; TTT only; both.

**Evidence.** NeuroTTT on BCI 2020 (5 classes, per person, CBraMod backbone):

| Setup | Balanced accuracy |
|---|---|
| Fine-tuned with an MLP head | 47.3% |
| Test-time training | 58.9% |

On LaBraM the gain was small (24.9% → 27.4%). The gain depends on the backbone already carrying good features.

**Risks.** With very weak features (FEIS-like), adaptation has nothing to sharpen. Entropy minimisation can also lock in wrong predictions, which is why the weights reset per person.

**Fetch:** nothing.

---

### Improvement 5: Mixed-architecture stacking ensemble with a fine-resolution Mamba member

**Idea.** Our 3-seed ensemble added nothing because the seeds make the same mistakes. Ensembles gain when the members fail differently, which means different architectures.

**Members.**
1. **JEPA transformer**, the current model, with whichever of #1–#4 help.
2. **Fine-resolution bidirectional Mamba-2.**
   - 8-sample tokens per channel: 48 per channel for a 3 s window at 128 Hz, or about 96 at 256 Hz.
   - A per-channel Mamba runs along time, then a light cross-channel mixer.
   - Total of roughly 3,000–6,000 tokens: affordable for Mamba, expensive for attention.
3. **Tangent-space logistic regression**, from #1.
4. **ShallowConvNet or EEGNet.**
5. **CBraMod fine-tuned**, from #3.

**Combining.** A logistic-regression meta-learner on out-of-fold probabilities, from an inner CV inside each training fold so the test fold is never touched. Fall back to a validation-weighted average if the inner folds are too small.

**Where it goes.** A `stack()` step after the per-member `fit()` calls. Mamba needs the `mamba-ssm` package, which needs CUDA kernels; a pure-PyTorch fallback exists but is slow. Test the install on Kaggle first.

**Ablation.**
- Best single member vs the stack.
- Leave-one-member-out: each member must earn its place, the Mamba member included.
- Pairwise disagreement on out-of-fold predictions, to confirm the members really fail differently.

**Expected:** +1–3 points over the best single member. That's modest but reliable, and it's the fair test of the sub-quadratic idea.

**Fetch:** the `mamba-ssm` pip package; check that it installs on Kaggle.

---

## 7. Run plan

### Step 0: fix the evaluation (eeg-jepa-3, before any architecture change)

1. **BCI 2020 per person.** Train each person on their 300 training trials and test on their 50 validation trials, as in the competition and in CBraMod and NeuroTTT. Average over the 15 people. Add tangent-space LR as a baseline.
2. **Kara One on all 14 people.**
   - Split the people into 3 groups and pretrain 3 times, each time leaving one group out.
   - Run within-subject 5-fold CV on every person, using the pretraining that excluded them.
   - That gives 14 test people instead of 4, which roughly halves the noise. Cost: 3 × ~40 min of pretraining.
3. **Leakage check for Kara One.**
   - Train the same classifier on the *rest* window before each trial, using that trial's label.
   - The rest window holds no information about the upcoming prompt, so this must score chance.
   - If it scores above chance, the 20% figure is partly an artefact of drift or trial order, and we switch to blocked (contiguous) folds.
4. **FEIS: keep it in pretraining but drop it from fine-tuning.** Nothing decodes it.

### Then add one improvement at a time

Order: cheapest and best-evidenced first.

| Run | Adds | Main ablation | Time (base model) |
|---|---|---|---|
| eeg-jepa-3 | Step 0 only | — | ~5 h |
| eeg-jepa-4 | #1 Covariance stream | with vs without covariance tokens | ~5 h |
| eeg-jepa-5 | #2 Subject-conditioned training | 4-way ablation | ~6 h |
| eeg-jepa-6 | #4 Subject-adaptive SSL + TTT | 4-way ablation | ~7 h |
| eeg-jepa-7 | #3 CBraMod stream | ours / CBraMod / fused | ~8 h |
| eeg-jepa-8 | #5 Stacking ensemble | leave-one-member-out | ~10 h, split over 2 sessions |

**Keep-or-drop rule for each addition.**
- **Keep it if:**
  - it raises the mean accuracy over all test people (14 Kara One + 15 BCI);
  - it helps more people than it hurts;
  - a paired Wilcoxon test gives p < 0.1.
- **Otherwise drop it,** even if the mean rose slightly.

**If the leakage check fails,** rerun step 0 with blocked folds before going further. Every number after that depends on it.

---

## 8. Sources

I opened and read the two sources marked **(read)**. The rest come from search-result summaries and should be checked before citing.

- CBraMod, ICLR 2025: [arXiv 2412.07236](https://arxiv.org/pdf/2412.07236). BCIC2020-3 table: CBraMod 53.73%, EEGNet 44.13%.
- CSBrain: [arXiv 2506.23075](https://arxiv.org/pdf/2506.23075). Reuses the BCIC2020-3 table; LaBraM 50.6%, CSBrain 60.0%.
- **(read)** NeuroTTT: [arXiv 2509.26301](https://arxiv.org/html/2509.26301v2). Per-person BCIC2020-3: CBraMod MLP head 47.3%, TTT 58.9%; cross-subject at chance.
- **(read)** Alonso-Vázquez et al. 2025, "From pronounced to imagined": [PMC12245923](https://pmc.ncbi.nlm.nih.gov/articles/PMC12245923/). Overt + imagined: +3–5 points on word pairs, +1.3 (not significant) on 5 classes.
- Défossez et al. 2023, Nature Machine Intelligence: [arXiv 2208.12266](https://arxiv.org/abs/2208.12266). EEG top-10 accuracy 17.7–25.7%.
- Word decoding across 723 participants: [arXiv 2412.17829](https://arxiv.org/pdf/2412.17829). Model with a subject layer beats EEGNet about 2×.
- EEG speech-decoding replication with ablations: [arXiv 2511.04691](https://arxiv.org/pdf/2511.04691).
- He & Wu 2019, Euclidean alignment: [arXiv 1808.05464](https://arxiv.org/abs/1808.05464).
- FEMBA (bidirectional Mamba EEG model): [arXiv 2502.06438](https://arxiv.org/abs/2502.06438).
- FA-STTM (hybrid Transformer-Mamba for motor imagery): [HKBU record](https://scholars.hkbu.edu.hk/en/publications/fa-sttm-a-hybrid-transformer-mamba-network-for-motor-imagery-eeg-/).
- S-JEPA: [arXiv 2403.11772](https://arxiv.org/abs/2403.11772). Laya (LeJEPA for EEG): [arXiv 2603.16281](https://arxiv.org/pdf/2603.16281).
- Foundation-model benchmarks: NeuroAtlas [arXiv 2605.14698](https://arxiv.deeppaper.ai/papers/2605.14698v1); NeuralBench-EEG [arXiv 2605.08495](https://arxiv.org/html/2605.08495v1); 12-model benchmark [arXiv 2601.17883](https://www.alphaxiv.org/abs/2601.17883v2).
- RL segment selection for motor imagery: [arXiv 2007.00162](https://arxiv.org/pdf/2007.00162v1.pdf).
- Essex speech-imagery leakage and tangent-space critiques (could not open): [43210](https://repository.essex.ac.uk/43210/), [43678](https://repository.essex.ac.uk/43678/).
- Kara One database: [Toronto](https://www.cs.toronto.edu/~complingweb/data/karaOne/karaOne.html).
- CBraMod weights: [braindecode on Hugging Face](https://huggingface.co/braindecode/CBraMod); code at [github.com/wjq-learning/CBraMod](https://github.com/wjq-learning/CBraMod).

**Local measurement in this document:** tangent-space + logistic regression on BCI 2020 subject 1, using our cached preprocessing (`bci_01.npz`). It scored 42.7% in 5-fold CV inside training and 48.0% on the official validation set (chance 20%). Band log-variance features scored 35.3% and 34.0%.
