# %% [markdown]
# # EEG-JEPA v4 large: combined results
#
# Attach the outputs of every **eeg-jepa-4-large** run (groups 0, 1 and 2, including any repeat runs) as inputs. This notebook trains nothing: it merges their `results.csv` files (each person once, from the run that finished them) and prints the full v4 result set over all 14 people.

# %%
import glob, os, time
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

INPUT = os.environ.get("EEG_INPUT", "/kaggle/input")
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "./work"
os.makedirs(OUT, exist_ok=True)
T_START = time.time()
IMAG_MODELS = ["eegnet", "ts-lr", "ts-lr-rc", "scratch", "jepa", "jepa-cov", "jepa-cov-rc", "msup"]
NULL_MODELS = ["ts-lr", "ts-lr-rc", "jepa-cov", "jepa-cov-rc"]
KO_SUBJ = ["MM05", "MM08", "MM09", "MM10", "MM11", "MM12", "MM14", "MM15",
           "MM16", "MM18", "MM19", "MM20", "MM21", "P02"]

parts, orders, seen = [], [], set()
for f in sorted(glob.glob(f"{INPUT}/**/done_*.txt", recursive=True)):
    tag, subj = open(f).read().strip(), os.path.basename(f)[5:-4]
    if not tag.startswith("v4-large") or subj in seen:
        continue
    folder = os.path.dirname(f)
    r = pd.read_csv(os.path.join(folder, "results.csv"))
    parts.append(r[r.subject == subj])
    seen.add(subj)
    if os.path.exists(os.path.join(folder, "order_report.csv")):
        orders.append(pd.read_csv(os.path.join(folder, "order_report.csv")))
assert parts, "no eeg-jepa-4-large outputs found: attach them as inputs"
RESULTS = pd.concat(parts, ignore_index=True).to_dict("records")
ORDER = pd.concat(orders).drop_duplicates("subject") if orders else pd.DataFrame(columns=["subject"])
missing = [s for s in KO_SUBJ if s not in seen]
print(f"{len(seen)} people found: {sorted(seen)}")
if missing:
    print(f"MISSING (not finished in any attached run): {missing}. The tables below cover the others only.")
pd.DataFrame(RESULTS).to_csv(f"{OUT}/results_all.csv", index=False)

# %% [markdown]
# ## 6. Results
# - **Imagined table:** blocked-fold balanced accuracy, people × models.
# - **Rest table:** the same models and folds on the rest window before each trial (the null).
# - **Headline:** imagined minus rest, per person, with a Wilcoxon test over people. A model shows imagined-speech information only if this difference is clearly above 0.
# - **Step-by-step gains** on the imagined window.
# - **Shuffled folds** (ts-lr only), to compare with v3.

# %%
res = pd.DataFrame(RESULTS)
blk = res[res.task == "blocked"]


def table(window, models):
    t = blk[blk.window == window].pivot_table(index="subject", columns="model", values="test_bacc")
    t = t[[m for m in models if m in t]]
    t.loc["MEAN"] = t.mean()
    return t


def paired(a, b):
    diff = (b - a).dropna()
    try:
        p = float(wilcoxon(diff).pvalue) if (diff != 0).sum() >= 5 else float("nan")
    except ValueError:
        p = float("nan")
    return diff, p


imag = table("imagined", IMAG_MODELS + ["ensemble"])
rest = table("rest", NULL_MODELS + ["ensemble"])
imag.to_csv(f"{OUT}/imagined_table.csv"); rest.to_csv(f"{OUT}/rest_table.csv")
print("Imagined window, blocked folds, balanced accuracy % (chance 9.1):")
print((100 * imag).round(1).to_string())
print("\nRest window before each trial (null), same models and folds:")
print((100 * rest).round(1).to_string())

rows = []
for m in NULL_MODELS + ["ensemble"]:
    if m in imag and m in rest:
        diff, p = paired(rest[m].drop("MEAN"), imag[m].drop("MEAN"))
        rows.append(dict(model=m, imagined=round(100 * imag.loc["MEAN", m], 1), rest=round(100 * rest.loc["MEAN", m], 1),
                         imagined_minus_rest=round(100 * diff.mean(), 1), people_above=int((diff > 0).sum()),
                         people=len(diff), wilcoxon_p=round(p, 4),
                         verdict="above the leak" if p < 0.05 and diff.mean() > 0 else "not separable from the leak"))
head = pd.DataFrame(rows)
head.to_csv(f"{OUT}/headline.csv", index=False)
print("\nHEADLINE: imagined minus rest (percentage points, paired over people):")
print(head.to_string(index=False))

PAIRS = [("eegnet", "ts-lr"), ("ts-lr", "ts-lr-rc"), ("scratch", "jepa"), ("jepa", "jepa-cov"),
         ("jepa-cov", "jepa-cov-rc"), ("jepa-cov", "msup"), ("ts-lr", "jepa-cov"), ("jepa-cov", "ensemble")]
rows = []
wp = imag.drop(index="MEAN")
for a, b in PAIRS:
    if a in wp and b in wp:
        diff, p = paired(wp[a], wp[b])
        rows.append(dict(base=a, new=b, gain_points=round(100 * diff.mean(), 2), wins=int((diff > 0).sum()),
                         losses=int((diff < 0).sum()), people=len(diff), wilcoxon_p=round(p, 4)))
pair_df = pd.DataFrame(rows)
pair_df.to_csv(f"{OUT}/paired.csv", index=False)
print("\nStep-by-step gains on the imagined window (blocked folds):")
print(pair_df.to_string(index=False))

sh = res[res.task == "shuffled"]
if len(sh):
    print("\nShuffled folds (v3 protocol), mean % over people:")
    print((100 * sh.pivot_table(index="model", columns="window", values="test_bacc")).round(1).to_string())
cr = res[res.task == "cross"]
if len(cr):
    print(f"\nZero-shot multi-subject model: {100 * cr.test_bacc.mean():.1f}% (chance 9.1%)")
ck = res[res.task == "check"]
if len(ck):
    print(f"\nRest window -> previous trial's word (shuffled folds): {100 * ck.test_bacc.mean():.1f}% (chance 9.1%)")
if len(ORDER):
    print("\nTrial order (from section 1):")
    print(ORDER[["subject", "repeat_next", "mean_run", "max_run", "class_x_fifth_chi2_p",
                 "lag1_guess", "lag1_guess_if_random", "lag1_p"]].to_string(index=False))
print(f"\nTotal time {(time.time() - T_START) / 60:.0f} min")
