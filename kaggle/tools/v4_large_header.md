# # EEG-JEPA v4 large: Kara One, leak-controlled evaluation, large transformer (GPU-server edition)
#
# **What this is.** v4, unchanged in method, with the large transformer: dim 256, depth 8, 8 heads, about 6.9M parameters per network (the v2 "large" setting, pretraining lr 2e-4, EMA 0.998). The same 14 people are split into the same 3 groups, with the same blocked folds, models, rest-window nulls and checks. Every trained network is saved for weight-space experiments.
#
# **Built for a big GPU** (A100, H100, L40S; it also runs on smaller ones):
# - one run covers all 3 groups end to end: download, preprocessing, JEPA pretraining, the multi-subject stage, every person, results
# - bf16 mixed precision and TF32 on GPUs that support them
# - each person's recordings and trials stay on the GPU; training crops are cut there, with the same random draws as before
# - people are downloaded and preprocessed in parallel (`EEG_DL_WORKERS`, default 4)
# - runs on Kaggle, Colab or any Linux GPU server; paths are detected (`EEG_OUT`, `EEG_INPUT` override them)
#
# **Settings** (environment variables, or edit the first code cell):
#
# | Variable | Default | Meaning |
# |---|---|---|
# | `EEG_DATA` | `raw` | `raw`: download Kara One from the University of Toronto (about 24 GB) and preprocess. `release`: download this project's preprocessed cache from GitHub (about 750 MB, SHA256-checked). |
# | `EEG_GROUPS` | `all` | `0`, `1`, `2` or e.g. `0,2`: run only those person groups. Use it to spread groups over several GPUs, then merge with `eeg_jepa_4_large_results`. |
# | `EEG_BUDGET_H` | `inf` | stop starting new people after this many hours (set 11 on Kaggle) |
# | `EEG_SAVE_FP32` | off | `1`: save networks in float32 instead of float16 |
#
# **Resumable.** Finished people, pretrained JEPAs and multi-subject models are reused from the output folder, or from an earlier run's output placed under `INPUT`. Rerunning continues where it stopped.
#
# **Saved:**
# - `weights/<person>/<window>_<model>_fold<k>.pt`: every trained network (eegnet, scratch, jepa, jepa-cov, jepa-cov-rc, msup, and the rest-window nulls), with its train, validation and test trial indices
# - `jepa_full_g<g>.pt`: the whole pretrained JEPA
# - `jepa_backbone_g<g>.pt`, `msup_g<g>.pt`
# - `probs_<person>.npz`: test-fold class probabilities
# - `results.csv` and the v4 tables
#
# **Caution.** v4's 11-way task includes the Kara One block shortcut (phoneme block, then word block). Treat this as a record of v4 at large size, and use v5 large for fair numbers.
#
# ---
# *v4 description, unchanged:*
#
