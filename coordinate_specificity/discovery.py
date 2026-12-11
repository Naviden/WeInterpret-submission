"""Rebuild the discovery annotations and their control-coordinate sample offline.

python -m coordinate_specificity.discovery --model mini --vectors /path/to/20ng.npy
The 1,037 input rows must follow data/seed_words/list_all_words_for_20N.json.
"""
import argparse
from array import array
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse
from nltk.corpus import wordnet as wn

from src.senses import wordnet_paths as wp
from src.senses.strategies import MostFrequentSense
from src.weinterpret.rsca import normalize
from .replay import graph, seed
from .reproduce import checked_inputs, D

def graph_sha(graph_rows):
    b=json.dumps(graph_rows,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
    return hashlib.sha256(b).hexdigest()

@lru_cache(maxsize=None)
def senses(word):
    return tuple(wp.synsets(word,None))

@lru_cache(maxsize=None)
def ancestors(s):
    return frozenset(a for path in s.hypernym_paths() for a in path)

@lru_cache(maxsize=None)
def rank(s):
    return (-s.max_depth(),s.name())

@lru_cache(maxsize=None)
def chain(s,a):
    return tuple(n.lemma_names()[0] for n in wp.path_to_ancestor(s,a))

def path(left,right):
    """WordNet's deepest common hypernym, alphabetic tie break, then public anchoring."""
    for s in senses(left):
        ax=ancestors(s)
        for t in senses(right):
            common=ax & ancestors(t)
            if common:
                root=min(common,key=rank)
                return wp.anchor(chain(s,root)+chain(t,root)[::-1][1:],left,right)
    return None

def incidence(words,left,right):
    # CSR multiplicities retain repeated occurrences of an edge on the same path.
    ptr=array("i",[0]); ids=array("i"); labels={};kept=0
    crosscheck=set(np.random.default_rng(42).choice(len(left),64,replace=False))
    stock=MostFrequentSense()
    for p,(i,j) in enumerate(zip(left,right)):
        e=path(words[i],words[j])
        if p in crosscheck and e!=stock.path(words[i],words[j]):
            raise ValueError("Memoized WordNet path != public reference implementation")
        if e:
            kept+=1
            for a,b in zip(e,e[1:]):
                edge=(a,b) if a<=b else (b,a)
                ids.append(labels.setdefault(edge,len(labels)))
        ptr.append(len(ids))
    return list(labels),sparse.csr_matrix((np.ones(len(ids),np.int32),np.asarray(ids),np.asarray(ptr)),
                                          shape=(len(left),len(labels))),kept

def flags_and_rates(x,left,right):
    chunks=[]; totals=np.zeros(x.shape[1],dtype=np.int64)
    for i in range(0,len(left),2048):
        s=slice(i,i+2048); diffs=np.abs(x[left[s]]-x[right[s]])
        flags=diffs>=np.percentile(diffs,95,axis=1,keepdims=True)
        chunks.append(sparse.csr_matrix(flags,dtype=np.int32));totals+=flags.sum(0)
    return sparse.vstack(chunks,format="csr"),totals/len(left)

def scored_graphs(words,vectors):
    x=np.asarray(vectors,dtype=np.float64)
    left,right=np.triu_indices(len(words),1)
    edges,pair_edges,kept=incidence(words,left,right)
    pair_flags,rates=flags_and_rates(x,left,right)
    counts=(pair_edges.T.tocsr()@pair_flags).toarray()
    keep=np.flatnonzero(counts.max(axis=1)>100)
    if not 0<len(keep)<=10_000:raise ValueError("Support/variance cap differs from the frozen design")
    counts=counts[keep]; edges=[edges[i] for i in keep]
    normalized=normalize(pd.DataFrame(counts),method="rsca").to_numpy()
    out={}
    for k,scores,delta in [("raw",counts,0),("rebuilt_rsca",normalized,.01)]:
        selected=scores>=scores.max(0,keepdims=True)-delta
        out[k]=[sorted(edges[i] for i in np.flatnonzero(selected[:,j])) if scores[:,j].max()>0 else []
                for j in range(x.shape[1])]
    return out,rates,kept,len(keep)

def confirm(model,vectors,words):
    checked_inputs()
    d=json.loads((D/"assignments.json").read_text())["models"][model]
    width=d["width"];x=np.asarray(vectors)
    if x.shape!=(1037,width) or len(words)!=1037 or len(set(words))!=1037 or not np.isfinite(x).all():
        raise ValueError("Expected 1,037 finite vectors of the selected model width in discovery-word order")
    if wn.get_version()!="3.0":raise ValueError("WordNet 3.0 is required for this replay")
    t=time.monotonic(); gs,rates,kept,nrows=scored_graphs(words,x)
    archived=graph(D.parent/d["release_file"])
    gs["released_rsca"]=[archived.get(j,[]) for j in range(width)]
    hashes={k:graph_sha(g) for k,g in gs.items()}
    graph_mismatches=[k for k,v in hashes.items() if v!=d["complete_graphs_sha256"][k]]
    std=x.std(axis=0,dtype=np.float64)
    if np.min(std)<=0:raise ValueError("Constant discovery dimension")
    cov=np.column_stack([np.log(std),rates]);z=(cov-cov.mean(0))/cov.std(0)
    coords=np.random.default_rng(seed("coordinates",model)).choice(width,128,replace=False)
    check={"coordinate_ids":0,"control_sets":0,"label_draws_or_candidate_counts":0}
    for dim,it in zip(coords,d["items"],strict=True):
        dim=int(dim);check["coordinate_ids"]+=int(dim!=it["dim"])
        ds=np.linalg.norm(z-z[dim],axis=1);others=np.flatnonzero(np.arange(width)!=dim)
        nearest=others[np.lexsort((others,ds[others]))[:12]]
        controls=np.random.default_rng(seed("controls",model,dim)).choice(nearest,5,replace=False).tolist()
        check["control_sets"]+=int(controls!=it["controls"])
        for k,g in gs.items():
            opts=g[dim]
            ix=np.random.default_rng(seed("label",model,dim,k)).integers(len(opts)) if opts else None
            label=list(opts[ix]) if ix is not None else None
            check["label_draws_or_candidate_counts"]+=int(label!=it["labels"][k] or len(opts)!=it["n_labels"][k])
    return dict(model=model,paths_found=kept,supported_rows=nrows,full_graph_hashes=hashes,
                full_graph_mismatches=graph_mismatches,sampling_mismatches=check,
                elapsed_seconds=round(time.monotonic()-t,3))

def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model",choices=("mini","mpnet"),required=True)
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--vectors",type=Path,help="Local matrix in published 20NG discovery-word order")
    g.add_argument("--encoder",type=Path,help="Local pinned sentence-transformers snapshot, not a Hub identifier")
    args=parser.parse_args()
    words=json.loads((D.parent/"data/seed_words/list_all_words_for_20N.json").read_text())
    if args.vectors:x=np.load(args.vectors,allow_pickle=False)
    else:
        if not args.encoder.is_dir():parser.error("Provide an existing local snapshot directory")
        from sentence_transformers import SentenceTransformer
        enc=SentenceTransformer(str(args.encoder.resolve()),device="cpu",local_files_only=True)
        x=enc.encode(words,batch_size=32,show_progress_bar=False,convert_to_numpy=True,normalize_embeddings=False)
    result=confirm(args.model,x,words);print(json.dumps(result,indent=2))
    if result["full_graph_mismatches"] or any(result["sampling_mismatches"].values()):raise SystemExit(1)

if __name__=="__main__":main()
