#!/usr/bin/env bash
# Downloads the English speech-EEG datasets into ../datasets/<name>/_archives.
# Safe to re-run: curl resumes partial files (-C -) and skips finished ones.
# Usage: bash download_datasets.sh [bci2020|feis|asu|karaone|...]   (no args = all)

set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)/datasets"

fetch() {  # fetch <dataset> <url> <filename>
  local dir="$ROOT/$1/_archives"
  mkdir -p "$dir"
  if [ -f "$dir/$3.done" ]; then echo "[skip] $1/$3"; return 0; fi
  echo "[get ] $1/$3"
  if curl -L --fail --retry 10 --retry-delay 10 -C - -sS -o "$dir/$3" "$2"; then
    touch "$dir/$3.done"; echo "[done] $1/$3"
  else
    echo "[FAIL] $1/$3 from $2"
  fi
}

fetch_list() {  # fetch_list <dataset> <list file of "url<TAB>relative/path">, kept unzipped in datasets/<dataset>/
  local here; here="$(cd "$(dirname "$0")" && pwd)"
  while IFS=$'\t' read -r url rel; do
    [ -z "$url" ] && continue
    local out="$ROOT/$1/$rel"
    mkdir -p "$(dirname "$out")"
    if [ -f "$out.done" ]; then continue; fi
    echo "[get ] $1/$rel"
    if curl -L --fail --retry 10 --retry-delay 10 -C - -sS -o "$out" "$url"; then
      touch "$out.done"
    else
      echo "[FAIL] $1/$rel from $url"
    fi
  done < "$here/$2"
  echo "[done] $1 (list $2)"
}

bci2020() {  # BCI Competition 2020 Track 3, BIDS/EDF mirror on NEMAR (CC-BY-4.0)
  fetch bci2020_track3 "https://data.nemar.org/nm000113/v1.0.0.zip" nm000113_v1.0.0.zip
}

feis() {  # FEIS v1.1, Wellington & Clayton 2019, Zenodo (ODC-BY)
  fetch feis "https://zenodo.org/records/3554128/files/scottwellington/FEIS-v1.1.zip?download=1" FEIS-v1.1.zip
}

asu() {  # ASU / Nguyen et al. 2017, MOABB re-host on Zenodo (cite 10.1088/1741-2552/aa8235)
  for f in Vowels Short_words Long_words Short_Long_words; do
    fetch asu_nguyen2017 "https://zenodo.org/records/19502794/files/$f.zip?download=1" "$f.zip"
  done
  fetch asu_nguyen2017 "https://zenodo.org/records/19502794/files/README.md?download=1" README.md
}

karaone() {  # Kara One, Zhao & Rudzicz 2015, U. Toronto (free for academic use, cite ICASSP 2015)
  local base="https://www.cs.toronto.edu/~complingweb/data/karaOne"
  for s in MM05 MM08 MM09 MM10 MM11 MM12 MM14 MM15 MM16 MM18 MM19 MM20 MM21 P02; do
    fetch karaone "$base/$s.tar.bz2" "$s.tar.bz2"
  done
  fetch karaone "$base/src.zip" src.zip
  fetch karaone "$base/ZhaoRudzicz15.pdf" ZhaoRudzicz15.pdf
}

innerspeech() {  # Bimodal inner speech, Liwicki et al. 2023, OpenNeuro ds004196 via NEMAR (CC0); EEG part only, fMRI skipped
  fetch_list inner_speech_ds004196 ds004196_eeg_urls.txt
}

zuco1() {  # ZuCo 1.0, Hollenstein et al. 2018, OSF q3zws (CC-BY-4.0); preprocessed Matlab files + scripts + task materials
  fetch_list zuco1 zuco1_urls.txt
}

if [ $# -eq 0 ]; then set -- bci2020 feis asu innerspeech karaone zuco1; fi
for d in "$@"; do "$d"; done
