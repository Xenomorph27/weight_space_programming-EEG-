# %% [markdown]
# # EEG-JEPA v5 large: within-block decoding with the large JEPA transformer (GPU-server edition, full protocol)
#
# **What this is.** v5's fair evaluation, run in full, with the large JEPA transformer (dim 256, depth 8, 8 heads, about 6.9M parameters) and the controls needed to interpret it. Every trained network is saved for weight-space experiments.
#
# **Protocol (as v5, in full)**
# - **Tasks inside each block:**
#   - `phoneme`: 7-way, chance 14.3%
#   - `word`: 4-way, chance 25%
#   - `pooled` = (7 × phoneme + 4 × word) / 11, chance 18.2%
# - **Windows:**
#   - imagined seconds 1-5
#   - the last 4 s of the rest window before the prompt (the matched null)
#
#   The network sees 3 s crops: random crops in training, the mean of 3 crops at test time.
# - **Folds:**
#   - **all 3 repeats × 5 stratified shuffled folds of v5**, so `ts-lr` reproduces v5's table exactly (regression check)
#   - contiguous blocked folds with a 2-trial gap as a sensitivity check
#
#   15% of each training fold, stratified, is held out for early stopping.
# - **JEPA pretraining:** v4's person-held-out scheme. The 14 people are in 3 fixed groups, and each group is tested with a JEPA pretrained only on the other groups' unlabelled recordings.
#
# **Models:**
#
# | Model | What it is | Why |
# |---|---|---|
# | `ts-lr` | v5's baseline, same code | regression check against v5; comparator |
# | `scratch` | the large transformer, no pretraining | what pretraining adds (`scratch` → `jepa`) |
# | `jepa` | pretrained large transformer + attentive-pooling head | |
# | `jepa-cov` | `jepa` + v4's covariance stream | **pre-declared primary** |
# | `jepa-cov-low` | `jepa-cov` on input low-passed below 30 Hz, with covariance bands below 30 Hz | muscle check |
# | `ens-l` | mean probability of ts-lr, jepa, jepa-cov | best-effort |
#
# **Pre-declared:**
# 1. Primary: `jepa-cov` against `ts-lr`, pooled task, net gain = (imagined gain) − (rest gain), Wilcoxon over people.
# 2. Best-effort: `ens-l` against v5's `ens` (22.5%), per person.
#
# **Built for a big GPU** (A100, H100, L40S; it also runs on smaller ones): bf16 and TF32, data kept on the GPU, parallel download and preprocessing. It runs on Kaggle, Colab or any Linux GPU server.
#
# **Settings:**
#
# | Variable | Default | Meaning |
# |---|---|---|
# | `EEG_DATA` | `raw` | `raw` downloads from the University of Toronto and preprocesses; `release` uses the checksum-verified GitHub cache |
# | `EEG_GROUPS` | `all` | groups to run (`0`, `1,2`, …), to spread work over several GPUs |
# | `EEG_BUDGET_H` | `inf` | stop starting new people after this many hours |
# | `EEG_SAVE_REPEATS` | `0` | which repeats' networks to save (`0,1,2` for all) |
# | `EEG_SAVE_FP32` | off | `1`: save networks in float32 |
#
# **Resumable**, as v4 large. Attaching v4 large outputs (under `INPUT`) reuses their pretrained JEPAs, which have the same settings, groups and seeds.
#
# **Saved:**
# - `weights/<person>/<task>_<window>_<protocol>_<model>_r<repeat>f<fold>.pt`
# - `probs_<person>.npz`
# - `jepa_full_g<g>.pt`
# - `results.csv` and the tables

# %%
import contextlib, copy, glob, hashlib, math, os, random, shutil, subprocess, tarfile, time, traceback, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd, scipy.io as sio
from scipy.signal import butter, sosfiltfilt, resample_poly
from scipy.stats import wilcoxon, chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
import torch, torch.nn as nn, torch.nn.functional as F

warnings.filterwarnings("ignore")
SMOKE = os.environ.get("EEG_SMOKE") == "1"   # tiny synthetic run to test the code paths on CPU
FS = 128
WIN = 3 * FS             # network input: 3 s crops
PATCH = 32               # 0.25 s per token
BAND = (0.5, 45.0)
TRIAL = 5 * FS           # imagined-speech window, as cached
REST = int(4.5 * FS)     # rest window before each trial, as cached
EVAL = 4 * FS
IMAG = (FS, FS + EVAL)          # imagined seconds 1-5 (v5)
RESTW = (REST - EVAL, REST)     # last 4 s of rest (v5)
COV_BANDS = [(4, 8), (8, 13), (13, 30), (30, 45)]
LOW_BANDS = COV_BANDS[:3]       # muscle check: below 30 Hz
#PLATFORM#
CFG = dict(   # the JEPA settings equal v4 large's, so its pretrained models can be reused
    dim=256, depth=8, heads=8, pred_dim=128, pred_depth=3, pretrain_lr=2e-4, ema=0.998,
    pretrain_steps=20 if SMOKE else 4000, pretrain_bs=8 if SMOKE else 64,
    ft_epochs=2 if SMOKE else 40, lp_epochs=1 if SMOKE else 5, ft_bs=8 if SMOKE else 32,
    ft_lr_scratch=5e-4, ft_lr_pre=2e-4,
    folds=2 if SMOKE else 5, repeats=1 if SMOKE else 3, gap=2, groups=2 if SMOKE else 3,
)
MODELS = ["ts-lr", "scratch", "jepa", "jepa-cov", "jepa-cov-low"]
BLOCKED_MODELS = ["ts-lr", "jepa-cov"]
ENS_L = ["ts-lr", "jepa", "jepa-cov"]
TASKS = {"phoneme": (0, 7), "word": (7, 11)}
FINE = [(1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]
V4B = [(4, 8), (8, 13), (13, 30), (30, 45)]
ALL_BANDS = sorted(set(FINE + V4B))
BI = {b: i for i, b in enumerate(ALL_BANDS)}
SAVE_REPEATS = {int(r) for r in os.environ.get("EEG_SAVE_REPEATS", "0").split(",") if r != ""}


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


#SETUP#
# %% [markdown]
# ## 1. Load Kara One
# The cache (`cache/karaone3_<id>.npz`) holds the continuous recording too, which JEPA pretraining needs. It is found under `INPUT`, downloaded from the GitHub release, or built from the raw recordings (see `EEG_DATA`).

# %%
