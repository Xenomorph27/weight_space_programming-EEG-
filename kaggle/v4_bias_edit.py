"""A single fixed intercept edit on the saved v4 standard ensemble logits."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "standard_results"
CACHE = ROOT / "experiment_inputs/inputs/karaone-cache/cache"
NAMES = {"phoneme": ["/diy/","/iy/","/m/","/n/","/piy/","/tiy/","/uw/"],
         "word": ["gnaw","knew","pat","pot"]}


def summed_logits(branches):
    # The original autocast model adds its two heads at FP16 before predicting.
    return branches.sum(axis=1).astype(np.float16).astype(np.float64)


def calibrate(logits, labels):
    crops, n, k = logits.shape
    assert n == len(labels) and np.array_equal(np.unique(labels), np.arange(k))
    sample_weights = 1 / (k * np.bincount(labels)[labels])
    target = np.eye(k)[labels]
    def loss(bias):
        scores = logits + bias
        nll = logsumexp(scores,axis=-1) - (scores * target).sum(axis=-1)
        residual = softmax(scores,axis=-1) - target
        gradient = np.einsum("tnk,n->k",residual,sample_weights)/crops
        return nll.mean(0) @ sample_weights + bias @ bias/(2*n), gradient + bias/n
    result = minimize(loss,np.zeros(k),method="L-BFGS-B",jac=True,
                      options={"gtol":1e-8,"ftol":1e-12})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def run(out, protocol, band, window):
    manifest = pd.read_csv(RUN/"fold_manifest.csv")
    groups = manifest[manifest.protocol == protocol].groupby(["subject","task","repeat","fold"])
    preds, edits = [], []
    labels = {}
    for (person,task,rep,fold), roles in groups:
        if person not in labels:
            with np.load(CACHE/f"karaone3_{person}.npz") as data:
                labels[person] = data["y"]
        y = labels[person] - (7 if task == "word" else 0)
        file = RUN/"v4"/protocol/band/window/person/task/f"{rep}-{fold}.npz"
        with np.load(file) as z:
            a, b = z["inner_trial"], z["trial"]
            np.testing.assert_array_equal(roles[roles.role=="test"].trial,b)
            assert not np.intersect1d(a,b).size and len(np.unique(a)) == len(a)
            assert np.isin(a,roles[roles.role=="train"].trial).all()
            bias = calibrate(summed_logits(z["inner_logits"]),y[a])
            x = summed_logits(z["branch_logits"])
            base = z["base"]
            rebuilt = softmax(x,axis=-1).mean(0)
            np.testing.assert_allclose(rebuilt,base,atol=1e-6,rtol=1e-6)
            np.testing.assert_array_equal(rebuilt.argmax(1),base.argmax(1))
            # Fitted bias is used as the final FP32 class intercept, before each crop's softmax.
            new = softmax(x + bias.astype(np.float32),axis=-1).mean(0)
            np.testing.assert_array_equal(z["label"],y[b])
            for name,intercept in zip(NAMES[task],bias):
                edits.append((person,task,rep,fold,name,intercept))
            for i,trial in enumerate(b):
                preds.append((person,task,rep,fold,trial,y[trial],base[i].argmax(),
                              z["edited"][i].argmax(),new[i].argmax(),*new[i],
                              *([np.nan]*(7-len(NAMES[task])))))
    variants = ["original","branch_edit","bias_edit"]
    df = pd.DataFrame(preds,columns=["subject","task","repeat","fold","trial","truth",
        *variants,*[f"p{i}" for i in range(7)]])
    assert not df.duplicated(["subject","task","repeat","trial"]).any()
    scores = []
    for (s,t,r),g in df.groupby(["subject","task","repeat"]):
        assert g.fold.nunique()==5 and g.truth.nunique()==len(NAMES[t])
        scores.append((s,t,r,*[100*(g[v]==g.truth).groupby(g.truth).mean().mean() for v in variants]))
    people = (pd.DataFrame(scores,columns=["subject","task","repeat",*variants])
              .groupby(["task","subject"])[variants].mean().reset_index())
    summary = []
    for t,g in people.groupby("task"):
        assert len(g)==14
        gain=(g.bias_edit-g.original).to_numpy()
        ci=np.quantile(np.random.default_rng(0).choice(gain,(10000,len(gain))).mean(1),[.025,.975])
        summary.append((t,*g[variants].mean(),gain.mean(),*ci,int((gain>1e-9).sum()),len(g)))
    table=pd.DataFrame(summary,columns=["task",*variants,"gain_vs_original","ci_low","ci_high",
                                        "people_improved","people"])
    out.mkdir(parents=True,exist_ok=True)
    for name,frame in [("summary",table),("participants",people),("predictions",df),
                       ("biases",pd.DataFrame(edits,columns=["subject","task","repeat","fold","class","bias"]))]:
        temp=out/f"{name}.tmp"
        frame.to_csv(temp,index=False)
        temp.replace(out/f"{name}.csv")
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--protocol",choices=["shuffled","blocked"],default="shuffled")
    p.add_argument("--band",choices=["full","low"],default="full")
    p.add_argument("--window",choices=["imagined","rest"],default="imagined")
    args=p.parse_args()
    run(args.out,args.protocol,args.band,args.window)
