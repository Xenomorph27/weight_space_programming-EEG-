"""Second v5 edit: learn a regularized mixture of the five classifiers for each class.

Only inner out-of-fold probabilities and outer-training labels enter the optimizer.
Runs on saved primary folds, and on any other condition once all its folds are present.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "experiment_inputs/inputs/karaone-cache/cache"
RESULTS = ROOT / "standard_results"
MEMBERS = ["ts-lr", "ts-fine", "ts-sel", "ts-lda", "bp-lr"]
CLASSES = {"phoneme": ["/diy/", "/iy/", "/m/", "/n/", "/piy/", "/tiy/", "/uw/"],
           "word": ["gnaw", "knew", "pat", "pot"]}


def fit_weights(inner, labels):
    m, n, k = inner.shape
    uniform = np.full(m, 1/m)
    # Equal total influence for each actual class, matching balanced accuracy.
    sample_weight = 1 / (k * np.bincount(labels, minlength=k)[labels])
    weights = []
    for c in range(k):
        design = inner[:, :, c].T
        # One fixed ridge penalty around the original equal mixture per training fold.
        gram = design.T @ (sample_weight[:, None] * design) + np.eye(m)/n
        rhs = design.T @ (sample_weight * (labels == c)) + uniform/n
        fit = minimize(lambda w: w @ gram @ w - 2*w @ rhs, uniform,
                       jac=lambda w: 2*(gram @ w-rhs), method="SLSQP",
                       constraints=[{"type": "eq", "fun": lambda w: w.sum()-1,
                                     "jac": lambda w: np.ones_like(w)}],
                       bounds=[(0., 1.)]*m, options={"ftol": 1e-12, "maxiter": 150})
        if not fit.success:
            raise RuntimeError(f"Class {c}: {fit.message}")
        weights.append(fit.x)
    return np.array(weights)


def run(out, protocol, band, window):
    folds = pd.read_csv(RESULTS/"fold_manifest.csv")
    folds = folds[folds.protocol == protocol]
    prob_rows, weight_rows = [], []
    for (person, task), group in folds.groupby(["subject","task"]):
        classes = CLASSES[task]
        with np.load(INPUT/f"karaone3_{person}.npz") as data:
            labels = data["y"] - (7 if task == "word" else 0)
        for (rep, fold), split in group.groupby(["repeat","fold"]):
            path = RESULTS/"v5"/protocol/band/window/person/task/f"{rep}-{fold}.npz"
            with np.load(path, allow_pickle=False) as z:
                a, b = z["inner_trial"], z["trial"]
                np.testing.assert_array_equal(a, split[split.role=="train"].trial)
                np.testing.assert_array_equal(b, split[split.role=="test"].trial)
                assert not np.intersect1d(a,b).size
                assert len(np.unique(labels[a])) == len(classes)
                assert list(z["member_names"]) == MEMBERS
                w = fit_weights(z["inner"], labels[a])
                np.testing.assert_allclose(w.sum(1), 1., atol=1e-10)
                members = z["members"]
                np.testing.assert_allclose(members.mean(0), z["base"], atol=1e-12)
                scores = np.einsum("mnk,km->nk", members, w)
                second = scores/scores.sum(1,keepdims=True)
                assert np.isfinite(second).all()
                np.testing.assert_array_equal(z["label"], labels[b])
                for c, row in zip(classes, w):
                    weight_rows.append([person,task,rep,fold,c,*row])
                for i,trial in enumerate(b):
                    prob_rows.append([person,task,rep,fold,trial,labels[trial],
                                      z["base"][i].argmax(),z["edited"][i].argmax(),
                                      second[i].argmax(),*second[i],*([np.nan]*(7-len(classes)))])

    predictions = pd.DataFrame(prob_rows, columns=["person","task","repeat","fold","trial",
        "truth","original","first","second",*[f"second_probability_{i}" for i in range(7)]])
    assert not predictions.duplicated(["person","task","repeat","trial"]).any()
    people = []
    variants = ["original","first","second"]
    for (person,task,rep), rows in predictions.groupby(["person","task","repeat"]):
        assert rows.fold.nunique() == 5
        scores = [100*(rows[v] == rows.truth).groupby(rows.truth).mean().mean() for v in variants]
        people.append([person, task, rep, *scores])
    people = pd.DataFrame(people,columns=["person","task","repeat",*variants])
    people = people.groupby(["task","person"])[variants].mean().reset_index()
    summary = []
    for task,g in people.groupby("task"):
        assert len(g)==14
        gain = (g.second-g.original).to_numpy()
        boot = np.random.default_rng(0).choice(gain,(10000,len(gain))).mean(1)
        summary.append([task,len(g),*g[variants].mean(),gain.mean(),(g.second-g["first"]).mean(),
                        *np.quantile(boot,[.025,.975]),np.sum(gain>1e-9)])
    summary = pd.DataFrame(summary,columns=["task","participants",*variants,"gain_vs_original",
        "gain_vs_first","ci_low_vs_original","ci_high_vs_original","participants_improved"])
    out.mkdir(exist_ok=True,parents=True)
    for name,frame in [("weights",pd.DataFrame(weight_rows,columns=["person","task","repeat","fold","class",*MEMBERS])),
                       ("predictions",predictions),("participants",people),("summary",summary)]:
        target = out/f"{name}.csv"
        tmp = target.with_suffix(".tmp")
        frame.to_csv(tmp,index=False)
        tmp.replace(target)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--protocol", choices=["shuffled","blocked"],default="shuffled")
    parser.add_argument("--band",choices=["full","low"],default="full")
    parser.add_argument("--window",choices=["imagined","rest"],default="imagined")
    args=parser.parse_args()
    run(args.out,args.protocol,args.band,args.window)
