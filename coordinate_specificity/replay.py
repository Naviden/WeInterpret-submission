"""Verify the frozen sample and optionally re-score matched word pairs from vectors.

Run from the repository root with: python -m coordinate_specificity.replay
Add --model mini|mpnet and either --vectors FILE.npy or --encoder LOCAL_SNAPSHOT.
No downloads. The 3,918 vector rows must follow frame/word order in panels.json.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .reproduce import D, FRAME_IDS, METHODS, checked_inputs, digest, evidence

def seed(*parts):
    return int(hashlib.sha256("\x1f".join(map(str,parts)).encode()).hexdigest()[:16],16)

def graph(path):
    labels=defaultdict(set)
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            relation=tuple(sorted([r["level_0"],r["level_1"]]))
            for col in r["flagged_columns"].split(","):
                labels[int(col)-1].add(relation)
    return {i:sorted(es) for i,es in labels.items()}

def panels():
    if digest(D/"panels.json")!=checked_inputs()["pair_replay_input_sha256"]:
        raise ValueError("Frozen pair panel checksum mismatch")
    return json.loads((D/"panels.json").read_text())

def validate():
    design,rows=evidence(); data=panels()
    discovery=set(json.loads((D.parent/"data/seed_words/list_all_words_for_20N.json").read_text()))
    assert len(discovery)==1037
    labels={}; idx={}; seen=set(); total=0
    for model,z in design.items():
        path=D.parent/z["release_file"]
        if digest(path)!=z["release_sha256"]:raise ValueError("Released label mapping checksum mismatch")
        graph_by_dim=graph(path)
        sampled=np.random.default_rng(seed("coordinates",model)).choice(z["width"],128,replace=False)
        assert sampled.tolist()==[i["dim"] for i in z["items"]]
        for i in z["items"]:
            dim=i["dim"];ctrl=i["controls"]; candidates=graph_by_dim[dim]
            ix=np.random.default_rng(seed("label",model,dim,"released_rsca")).integers(len(candidates))
            assert tuple(i["labels"]["released_rsca"])==candidates[ix]
            assert dim not in ctrl and len(set(ctrl))==len(ctrl)==5 and all(0<=c<z["width"] for c in ctrl)
            for method in METHODS:labels[model,dim,method]=tuple(i["labels"][method])
    for f in FRAME_IDS:
        fr=data[str(f)]; words=fr["words"];n=len(words);N=n*(n-1)//2
        assert len(set(words))==n and set(words).isdisjoint(seen|discovery)
        seen.update(words)
        for model,entries in fr["models"].items():
            for p in entries:
                pos=p["positive"];neg=p["negative"]
                assert 10<=len(pos)==len(neg)<=60 and len(set(pos)|set(neg))==len(pos)+len(neg)
                assert all(0<=x<N for x in pos+neg) and max(map(abs,p["smd"]))<=.10
                key=(f,model,tuple(p["label"]))
                assert key not in idx;idx[key]=len(pos)
    used=set()
    for r in rows:
        key=(int(r["frame"]),r["model"],labels[r["model"],int(r["coordinate"]),r["method"]])
        assert (r["status"]=="ok")==(key in idx)
        if r["status"]=="ok":
            assert idx[key]==int(r["pairs_per_arm"]);used.add(key);total+=1
    assert used==set(idx) and len(seen)==3918
    return dict(unique_evaluation_words=len(seen),discovery_overlap=0,
                coordinate_frame_method_slots=len(rows),evaluable_slots=total,matched_panels=len(idx))

def verify_vectors(model,vectors,atol=1e-12):
    """Direct pair-comparison AUC with half ties, independent of the original rank formula."""
    data=panels(); design,rows=evidence();z=design[model];vectors=np.asarray(vectors)
    if vectors.shape!=(sum(len(data[str(f)]["words"]) for f in FRAME_IDS),z["width"]) or not np.isfinite(vectors).all():
        raise ValueError("Expected a finite ordered 3918-by-model-width array")
    items={i["dim"]:i for i in z["items"]}
    lookup=defaultdict(list)
    for r in rows:
        if r["model"]!=model or r["status"]!="ok":continue
        i=items[int(r["coordinate"])]
        label=tuple(i["labels"][r["method"]])
        expected=[float(r["assigned_auc"]),*[float(r[f"matched_auc_{j}"]) for j in range(1,6)]]
        lookup[int(r["frame"]),label].append(([i["dim"],*i["controls"]],expected))
    start=0;ncomp=0;bad=0;maximum=0.
    for f in FRAME_IDS:
        frame=data[str(f)];n=len(frame["words"]);x=vectors[start:start+n].astype(np.float64);start+=n
        a,b=np.triu_indices(n,1) # all noun pairs in the supplied frames have paths
        for p in frame["models"][model]:
            req=lookup[f,tuple(p["label"])]
            dims=sorted({d for ds,_ in req for d in ds});col={d:j for j,d in enumerate(dims)}
            def diffs(ids):
                return np.abs(x[np.ix_(a[ids],dims)]-x[np.ix_(b[ids],dims)])
            pos,neg=diffs(p["positive"]),diffs(p["negative"])
            auc=[]
            for j in range(len(dims)):
                ordered=np.sort(neg[:,j]);v=pos[:,j]
                # Sum twice the strict wins plus ties, divided by twice all comparisons.
                auc.append((np.searchsorted(ordered,v,"left").sum()+np.searchsorted(ordered,v,"right").sum())/(2*len(neg)*len(pos)))
            for ds,expect in req:
                e=np.abs(np.array([auc[col[d]] for d in ds])-expect)
                maximum=max(maximum,float(e.max()));bad+=int((e>atol).sum());ncomp+=len(ds)
    return dict(model=model,checked_aucs=ncomp,max_absolute_difference=maximum,over_tolerance=bad,tolerance=atol)

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model",choices=("mini","mpnet"))
    g=p.add_mutually_exclusive_group()
    g.add_argument("--vectors",type=Path,help="Local matrix with rows following panels.json frame and word order")
    g.add_argument("--encoder",type=Path,help="Local pinned sentence-transformers snapshot, not a Hub identifier")
    p.add_argument("--atol",type=float,default=1e-12)
    a=p.parse_args()
    if bool(a.model)!=bool(a.vectors or a.encoder) or not np.isfinite(a.atol) or a.atol<0:
        p.error("Supply model and vector source together, and a finite nonnegative tolerance")
    print(json.dumps(validate()))
    if not a.model:return
    if a.vectors:x=np.load(a.vectors,allow_pickle=False)
    else:
        if not a.encoder.is_dir():p.error("Provide an existing local snapshot directory")
        from sentence_transformers import SentenceTransformer
        d=panels();words=[w for f in FRAME_IDS for w in d[str(f)]["words"]]
        enc=SentenceTransformer(str(a.encoder.resolve()),device="cpu",local_files_only=True)
        x=enc.encode(words,batch_size=128,show_progress_bar=False,convert_to_numpy=True,normalize_embeddings=False)
    report=verify_vectors(a.model,x,a.atol);print(json.dumps(report))
    if report["over_tolerance"]:raise SystemExit(1)

if __name__=="__main__":main()
