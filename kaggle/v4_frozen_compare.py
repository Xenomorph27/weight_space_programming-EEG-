"""Compare personal ridge and transfer ridge on identical frozen Kara One features.

Run using the EEG CUDA environment. --window imagined is primary; --window rest
repeats both fits on pre-prompt rest. --protocol blocked uses the v5 purge gaps.
"""
import argparse
import hashlib
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from standard_compare import DATA, INPUT, OUT, ROOT, SIZES, load_backbones, v4


def cache_signature(person, group):
    src = DATA / f"karaone3_{person}.npz"
    stat = src.stat()
    with ZipFile(INPUT / "v4-std/results.zip") as archive:
        checksum = archive.getinfo(f"jepa_backbone_g{group}.pt").CRC
    # New feature code receives a fresh cache namespace.
    h = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    return f"{h}-{stat.st_size}-{stat.st_mtime_ns}-{checksum:x}"


@torch.inference_mode()
def read_features(root, person, group, model, window, device):
    cache = root / "features" / window / f"g{group}"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{person}-{cache_signature(person,group)}.npz"
    if not path.exists():
        with np.load(DATA / f"karaone3_{person}.npz", allow_pickle=False) as z:
            x = z["X"][:, :, 128:640] if window=="imagined" else z["rest"][:, :, -512:]
            labels, valid, names = z["y"], z["rest_ok"], list(z["ch"])
        # Identity tangent reference is fixed across recordings. The subject mean and
        # scale of these vectors are subsequently estimated from permitted training trials.
        v4.DEV = "cpu"
        channels = torch.tensor([sorted(names).index(c) for c in names], device=device)
        eye = torch.eye(len(names), dtype=torch.float64)
        eeg, cov = [], []
        for start in range(0, len(x), 4):
            batch = torch.as_tensor(x[start:start+4],dtype=torch.float32)
            c = v4.covs_of(batch)
            cov.append(v4.tangent(c.double(), eye).float().numpy())
            batch = batch.to(device)
            crops = []
            for offset in (0,64,128):
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=device=="cuda"):
                    encoded,(nch,patches) = model(batch[:,:,offset:offset+384], channels)
                # Preserve sensor identity and mean-pool only the time tokens.
                vectors = encoded.float().reshape(len(batch),nch,patches,-1).mean(2)
                crops.append(vectors.cpu().numpy())
            eeg.append(np.mean(crops, axis=0))
        def flatten(rows):
            return np.concatenate(rows).reshape(len(x),-1)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez(stream,eeg=flatten(eeg),cov=flatten(cov),labels=labels,valid=valid,
                     channels=np.asarray(names))
        os.replace(tmp,path)
        print(f"Cached frozen features: {window}, g{group}, {person}",flush=True)
    with np.load(path,allow_pickle=False) as z:
        return {key:z[key] for key in z.files}


def project(features, train, rows):
    blocks = []
    for name in ("eeg","cov"):
        x = features[name]
        mu = np.mean(x[train],axis=0,dtype=np.float64).astype(np.float32)
        centered = x[train]-mu
        # Equal average squared norm for each of the two feature blocks.
        scale = np.sqrt(2*np.einsum("ij,ij->",centered,centered,dtype=np.float64)/len(train))
        blocks.append((x[rows]-mu)/max(float(scale),1e-8))
    return np.concatenate(blocks,axis=1)


def response(y,k):
    counts = np.bincount(y,minlength=k)
    if not np.all(counts>0):
        raise ValueError("Training split missing a class")
    # Total training weight one per person, equal contributions from classes.
    weights = 1/(k*counts[y])
    return np.eye(k)[y]-1/k, weights


def ridge(x,y,weights,alpha):
    # Minimize weighted squared residual plus alpha times squared coefficient norm.
    sw = np.sqrt(weights)
    gram = (x@x.T).astype(np.float64)*np.outer(sw,sw)
    gram.flat[::len(gram)+1] += alpha
    coef = solve(gram, sw[:,None]*y,assume_a="pos",check_finite=False)
    return x.T@(sw[:,None]*coef)


def run_person(data, person, task, manifest, alpha):
    lo,hi = SIZES[task]
    k=hi-lo
    predictors,targets,importance=[],[],[]
    for name, d in data.items():
        if name==person:
            continue
        train=np.flatnonzero(d["valid"] & (d["labels"]>=lo) & (d["labels"]<hi))
        src_y,src_w=response(d["labels"][train]-lo,k)
        predictors.append(project(d,train,train))
        targets.append(src_y)
        importance.append(src_w)
    # Each source participant has 1/13 of the source objective's weight.
    shared=ridge(np.concatenate(predictors),np.concatenate(targets),
                 np.concatenate(importance)/len(importance),alpha)
    d=data[person]
    predictions=[]
    for (repeat,fold), split in manifest.groupby(["repeat","fold"]):
        tr=split.loc[split.role=="train","trial"].to_numpy()
        te=split.loc[split.role=="test","trial"].to_numpy()
        assert not np.intersect1d(tr,te).size and d["valid"][np.r_[tr,te]].all()
        x=project(d,tr,np.r_[tr,te])
        xtr,xte=x[:len(tr)],x[len(tr):]
        y,w=response(d["labels"][tr]-lo,k)
        # Solve both heads together to share the target Gram factorization.
        # The shared head is the ridge prior mean; same lambda and training examples.
        residuals=np.column_stack((y,y-xtr@shared))
        coefficients=ridge(xtr,residuals,w,alpha)
        scores=xte@coefficients
        personal=scores[:,:k]
        transfer=scores[:,k:]+xte@shared
        assert np.isfinite(personal).all() and np.isfinite(transfer).all()
        predictions.extend((person,task,repeat,fold,j,d["labels"][j]-lo,a,b)
                           for j,a,b in zip(te,personal.argmax(1),transfer.argmax(1)))
    return pd.DataFrame(predictions,columns="subject task repeat fold trial truth personal transfer".split())


def output_csv(frame,path):
    tmp=path.with_suffix(".tmp")
    frame.to_csv(tmp,index=False)
    os.replace(tmp,path)


def summarize(predictions,window,protocol):
    rows=[]
    for (task,person,rep),g in predictions.groupby(["task","subject","repeat"]):
        assert g.trial.is_unique and g.fold.nunique()==5
        means=[100*(g[name]==g.truth).groupby(g.truth).mean().mean()
               for name in ("personal","transfer")]
        rows.append((task,person,rep,*means))
    subjects=pd.DataFrame(rows,columns=["task","subject","repeat","personal","transfer"])
    subjects=subjects.groupby(["task","subject"])[["personal","transfer"]].mean().reset_index()
    with ZipFile(INPUT/"v5-std"/"results.zip") as z:
        hist=pd.read_csv(z.open("results.csv"))
    hist=hist[(hist.window==window)&(hist.protocol==protocol)&(hist.model=="ens")]
    subjects=subjects.merge(hist[["task","subject","bacc"]],on=["task","subject"],validate="one_to_one")
    subjects["v5"]=subjects.pop("bacc")*100
    summary=[]
    for task,g in subjects.groupby("task"):
        assert g.subject.nunique()==14
        delta=(g.transfer-g.personal).to_numpy()
        ci=np.quantile(np.random.default_rng(0).choice(delta,(10000,len(delta))).mean(1),[.025,.975])
        summary.append((task,len(g),g.personal.mean(),g.transfer.mean(),g.v5.mean(),
                        delta.mean(),*ci,g.transfer.mean()-g.v5.mean(),(delta>1e-9).sum()))
    return subjects,pd.DataFrame(summary,columns="task people personal transfer v5 delta_personal ci_low ci_high delta_v5 people_improved".split())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window",choices=["imagined","rest"],default="imagined")
    parser.add_argument("--protocol",choices=["shuffled","blocked"],default="shuffled")
    parser.add_argument("--out",type=Path,default=ROOT/"frozen_v4_results")
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    args=parser.parse_args()
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("Use the project's CUDA Python environment")
    groups,states=load_backbones()
    manifest=pd.read_csv(OUT/"fold_manifest.csv")
    manifest=manifest[manifest.protocol==args.protocol]
    run=args.out/args.protocol/args.window
    run.mkdir(parents=True,exist_ok=True)
    people=sorted(set(manifest.subject))
    assert len(people)==14 and set(groups.index)==set(people)
    with np.load(DATA/f"karaone3_{people[0]}.npz") as z:
        channels=list(z["ch"])
    # Use a single held-out-group encoder across target and ALL its sources.
    for group,state in states.items():
        needed=[(p,t) for p in people if groups[p]==group for t in SIZES
                if not (run/f"{p}_{t}.csv").exists()]
        if not needed:
            continue
        model=v4.Backbone(128,4,4,len(channels))
        model.load_state_dict(state,strict=True)
        model.eval().requires_grad_(False).to(args.device)
        data={p:read_features(args.out,p,group,model,args.window,args.device) for p in people}
        assert all(list(d["channels"])==channels for d in data.values())
        for person,task in needed:
            # Fixed before evaluation. At 100 target trials alpha=.01 corresponds
            # to ridge strength one on the equivalent unweighted summed loss.
            scores=run_person(data,person,task,manifest[(manifest.subject==person)&(manifest.task==task)],.01)
            output_csv(scores,run/f"{person}_{task}.csv")
            print(f"Scored {args.window} {args.protocol} {person} {task}",flush=True)
        del data,model
    all_rows=pd.concat([pd.read_csv(run/f"{p}_{t}.csv") for p in people for t in SIZES])
    subjects,summary=summarize(all_rows,args.window,args.protocol)
    output_csv(subjects,run/"participants.csv")
    output_csv(summary,run/"summary.csv")
    print(summary.to_string(index=False),flush=True)


if __name__=="__main__":
    # Use the same attention path as the verified mixed-precision v4 runtime.
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
