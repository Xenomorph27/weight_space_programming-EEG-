# Kaggle script kernel: downloads one dataset part straight from its source into /kaggle/working,
# so the notebook output can be attached as an input to training notebooks.
# PART is filled in by push_all.sh. Needs "Internet on" (phone-verified Kaggle account).
import hashlib
import json
import os
import shutil
import subprocess
import time
import urllib.request

PART = "asu-innerspeech"
OUT = "/kaggle/working"
TMP = "/tmp/dl"
LIMIT_GB = 19.5  # Kaggle keeps at most 20 GB of /kaggle/working

KARAONE = "https://www.cs.toronto.edu/~complingweb/data/karaOne"
KARAONE_PARTS = {
    "karaone-1": ["MM05", "MM08", "MM09", "MM10"],
    "karaone-2": ["MM11", "MM12", "MM14", "MM15"],
    "karaone-3": ["MM16", "MM18", "MM19"],
    "karaone-4": ["MM20", "MM21", "P02"],
}
ASU = "https://zenodo.org/records/19502794/files"
ASU_MD5 = {
    "Vowels.zip": "da68ad480ce06a8cd831b7135d0640fd",
    "Short_words.zip": "39a67a381da4c897321efd0f25cffc7b",
    "Long_words.zip": "320476b75ac377725e92123d630ec1b0",
    "Short_Long_words.zip": "ac96dff3bd2dfb0a031b2ea564622a30",
}
NEMAR_INNER = "https://data.nemar.org/on004196/latest/manifest.json"


def fetch(url, dest, attempts=20):
    # The Kara One and NEMAR servers reset connections mid-transfer, so resume (-C -) in a loop
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for i in range(attempts):
        r = subprocess.run(["curl", "-L", "--fail", "--retry", "5", "--retry-delay", "10",
                            "--retry-all-errors", "-C", "-", "-sS", "-o", dest, url])
        if r.returncode == 0:
            print(f"got {dest} ({os.path.getsize(dest) / 1e9:.2f} GB)", flush=True)
            return
        print(f"curl exit {r.returncode} on {url}, resuming (attempt {i + 2})", flush=True)
        time.sleep(15)
    raise RuntimeError(f"failed to download {url}")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def du_gb(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs) / 1e9


def karaone(subjects, extras):
    dst = f"{OUT}/karaone"
    os.makedirs(dst, exist_ok=True)
    for s in subjects:
        arc = f"{TMP}/{s}.tar.bz2"
        fetch(f"{KARAONE}/{s}.tar.bz2", arc)
        subprocess.run(["tar", "-xjf", arc, "-C", dst], check=True)
        os.remove(arc)
        print(f"extracted {s}; output now {du_gb(OUT):.2f} GB", flush=True)
    for name in extras:
        fetch(f"{KARAONE}/{name}", f"{dst}/{name}")


def asu():
    dst = f"{OUT}/asu_nguyen2017"
    fetch(f"{ASU}/README.md?download=1", f"{dst}/README.md")
    for name, want in ASU_MD5.items():
        arc = f"{TMP}/{name}"
        fetch(f"{ASU}/{name}?download=1", arc)
        got = md5(arc)
        if got != want:
            raise RuntimeError(f"{name}: md5 {got} != {want}")
        shutil.unpack_archive(arc, f"{dst}/{name[:-4]}")
        os.remove(arc)


def inner_speech():
    # EEG part of OpenNeuro ds004196 (CC0); the fMRI files are skipped
    dst = f"{OUT}/inner_speech_ds004196"
    req = urllib.request.Request(NEMAR_INNER, headers={"User-Agent": "Mozilla/5.0"})
    manifest = json.load(urllib.request.urlopen(req, timeout=120))
    for x in manifest:
        if "/eeg/" in x["path"] or "/" not in x["path"]:
            fetch(x["url"], f"{dst}/{x['path']}")


os.makedirs(TMP, exist_ok=True)
if PART in KARAONE_PARTS:
    karaone(KARAONE_PARTS[PART], ["src.zip", "ZhaoRudzicz15.pdf"] if PART == "karaone-4" else [])
elif PART == "asu-innerspeech":
    asu()
    inner_speech()
else:
    raise ValueError(PART)

size = du_gb(OUT)
print(f"done: {PART}, {size:.2f} GB in {OUT}")
if size > LIMIT_GB:
    raise RuntimeError(f"output {size:.2f} GB is over the {LIMIT_GB} GB Kaggle output limit")
