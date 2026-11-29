# English speech-EEG datasets

> **Status, 2026-10-28:** training happens on Kaggle, so the local downloads were stopped. This folder holds only partial archives.
> All seven datasets are reached from Kaggle instead; see `../kaggle/README.md`. The table below is still the reference for contents, licences and citations.

Downloaded by `../scripts/download_datasets.sh`. Logs are in `../logs/`.
Re-running the script resumes partial files and skips finished ones, because each finished file gets a `.done` marker.
Archives (`_archives/`) are not extracted yet.

| # | Folder | Dataset | What subjects do | Subjects / channels | Size | Source | Licence / terms |
|---|---|---|---|---|---|---|---|
| 1 | `bci2020_track3/` | BCI Competition 2020, Track 3 | Imagine 5 phrases: hello, help me, stop, thank you, yes | 15 / 64 ch, 256 Hz | 0.6 GB | NEMAR nm000113 (BIDS/EDF conversion of the OSF release) | CC-BY-4.0 |
| 2 | `karaone/` | Kara One (Zhao & Rudzicz, ICASSP 2015) | Imagine, then say, 7 phonemes + 4 words (pat, pot, knew, gnaw) | 14 / 64 ch, 1 kHz, plus face and audio | 24 GB | cs.toronto.edu/~complingweb/data/karaOne | Free for academic use, citation required |
| 3 | `asu_nguyen2017/` | ASU (Nguyen, Karavas & Artemiadis, J. Neural Eng. 2017) | Imagine vowels /a/ /i/ /u/; short words in, out, up; long words cooperate, independent | 15 / 64 ch, 256 Hz | 6.3 GB | Zenodo 19502794 (MOABB re-host) | Open, cite 10.1088/1741-2552/aa8235 |
| 4 | `feis/` | FEIS v1.1 (Wellington & Clayton 2019) | Hear, imagine, then speak 16 English phonemes | 21 / 14 ch (Emotiv EPOC+), 256 Hz | 1.6 GB | Zenodo 3554128 | ODC-BY |
| 5 | `inner_speech_ds004196/` | Bimodal inner speech (Liwicki et al., Sci. Data 2023) | Inner speech of 8 words: child, daughter, father, wife, four, three, ten, six | 4 / 64 ch, 512 Hz | 0.6 GB (EEG only; 9.4 GB of fMRI skipped) | OpenNeuro ds004196 via NEMAR | CC0 |
| 6 | `zuco1/` | ZuCo 1.0 (Hollenstein et al., Sci. Data 2018) | Natural **reading** of English sentences, with eye tracking (word-level EEG) | 12 / 128 ch, 500 Hz | 29.7 GB (preprocessed Matlab files only) | OSF q3zws | CC-BY-4.0 |
| 7 | `zuco2/` | ZuCo 2.0 (Hollenstein et al., LREC 2020) | Natural reading, task NR | 18 / 128 ch | 34.6 GB | OSF 2urht | CC-BY-4.0 (**not downloaded yet**) |

## Why these seven

- **Datasets 1–3** are the English datasets in the six most-used public datasets in Zhang et al. 2024 (the survey). The other three were left out: Coretto and Thinking Out Loud are Spanish, and DaSalla 2009 has no working public download anymore.
- **Datasets 4 and 5** are the other public English imagined-speech datasets.
- **Datasets 6 and 7** are not imagined speech. They are the standard benchmark for EEG-to-text, i.e. turning EEG into words or sentences, which is the end goal of this project.
  - Use them for pretraining and for open-vocabulary decoding.
  - Always run a noise-input control on them: published audits found EEG-to-text models scoring almost as well on noise.

## Notes per dataset

- **BCI 2020 Track 3:** run-00 is train, run-01 is validation, and run-02 is test. The organisers kept the test labels private at first, so check the run-02 events before relying on them. If they are missing, use run-01 as the held-out set.
- **Kara One:** each `MMxx.tar.bz2` holds one subject's raw `.cnt` EEG, plus face and audio data. `src.zip` has the authors' MATLAB feature code.
- **ASU:** each condition used a different subset of subjects (see the Zenodo README). The data are already band-passed 8–70 Hz with a 60 Hz notch.
- **ZuCo 1.0:** contains tasks SR (sentiment reading), NR (normal reading) and TSR (task-specific reading). EEG-to-text papers use SR + NR + TSR from ZuCo 1.0 plus NR from ZuCo 2.0. `scripts/` has the official readers.
