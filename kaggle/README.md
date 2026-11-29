# Getting the datasets on Kaggle

To use a dataset, open your training notebook, click **Add Input**, and add the items below. Each one is mounted under `/kaggle/input/...`.

## Already on Kaggle (other people's copies)

I checked each copy against the original's file list and size.

| Dataset | Kaggle source | Check |
|---|---|---|
| BCI Competition 2020 Track 3 | `abdulkareembageri/imagined-speech-eeg-signal-bci2020` | Original `.mat` files: Training, Validation and Test sets for all 15 subjects (2.3 GB) |
| FEIS | `eddieguo1128/feis-data` | Unzipped FEIS v1.1 CSVs: 21 English subjects plus 2 Chinese (9.2 GB) |
| ZuCo 1.0 | `alphajr7/zuco1-semkey` | All Matlab files for SR, NR and TSR (29.7 GB, same total as OSF) |
| ZuCo 2.0 (NR) | `maukman/zuco-2-full-matlab` | All 18 `results*_NR.mat` files (34.6 GB, same total as OSF) |

These are re-uploads by other users. Cite the original papers, not the Kaggle pages. The licence labels on Kaggle are not always correct; the real terms are listed in `../datasets/README.md`.

## Not on Kaggle: pulled by your own private notebooks

`push_all.sh` creates one private script notebook per part on your Kaggle account. Each notebook downloads its part from the original source on Kaggle's network, then saves it as notebook output.

| Notebook | Contents | Output |
|---|---|---|
| `eeg-pull-karaone-1` | Kara One MM05, MM08, MM09, MM10 | `karaone/` |
| `eeg-pull-karaone-2` | Kara One MM11, MM12, MM14, MM15 | `karaone/` |
| `eeg-pull-karaone-3` | Kara One MM16, MM18, MM19 | `karaone/` |
| `eeg-pull-karaone-4` | Kara One MM20, MM21, P02, plus the authors' code and paper | `karaone/` |
| `eeg-pull-asu-innerspeech` | ASU (Nguyen 2017), all 4 conditions, MD5-checked; ds004196 inner speech, EEG part only | `asu_nguyen2017/`, `inner_speech_ds004196/` |

Kara One is split into four parts because Kaggle saves at most 20 GB of output per notebook.

To use these in a training notebook, choose **Add Input → Your Work → Notebooks**.

```bash
bash push_all.sh             # push all five
bash push_all.sh karaone-3   # re-push one part
```

You need the Kaggle CLI (`pip install kaggle`) with `~/.kaggle/kaggle.json`. Internet access in Kaggle notebooks also requires a phone-verified account.
