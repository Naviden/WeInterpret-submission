#!/usr/bin/env python3
"""Reproduce the numeric JDSA table bodies from public aggregate evidence, offline.

python reproduce.py --table all
python reproduce.py --table 3 --json
Tables 1, 2, 3, 9 and 11 use NumPy. Inputs are bundled; no network or retraining.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

if __name__ == '__main__':
    sys.dont_write_bytecode = True

ROOT=Path(__file__).resolve().parent
EVIDENCE_SHA='e763d232449e7173baada35c873d74f3d1c3bee36496c291bf4c0a239537821e'
MODELS=('all-mpnet-base-v2','all-MiniLM-L6-v2')
WIDTHS={'all-MiniLM-L12-v2':384,'all-MiniLM-L6-v2':384,'all-distilroberta-v1':768,
        'all-mpnet-base-v2':768,'fasttext':300,'glove':100,'multi-qa-mpnet-base-dot-v1':768,
        'paraphrase-MiniLM-L6-v2':384,'roberta-base-emotion':768,'word2vec':300}
TABLES=tuple(str(n) for n in range(1,12))+('human',)
LABELS={
    '1':'Interpretation comparisons, paired AUC difference; Bonferroni 99.375% CI (8 tests)',
    '2':'WeInterpret minus matched random, paired AUC difference; post hoc Bonferroni 99.167% CI (6 tests)',
    '3':'Specificity of released coordinate–label assignments; paired AUC difference, 97.5% crossed-bootstrap intervals',
    '4':'Cosine neighbours before and after transformation; 5,000 queries per encoder and transform',
    '5':'Classification test performance changes (percentage points); original archived runs',
    '6':'STS-B after validation selection; stored paired 95% CIs and one-sided null p, recomputed Holm',
    '7':'Cumulative ablation: equal-weight means of 20NG, Emotion, SMS Spam; coverage is percent of all dimensions',
    '8':'Native held-out relation AUC at two coordinates: mean of ten split means',
    '9':'Noun-only (N) versus POS extension (X): stability, paired relation recovery, mappable classes',
    '10':'Full classification table (original archived runs); stored 95% CIs and one-sided null p, recomputed Holm',
    '11':'Coordinate specificity of rebuilt RSCA and raw counts; paired AUC difference, unadjusted 95% crossed-bootstrap intervals',
    'human':'Historical intruder accuracy on 30 selected lists: published aggregate counts only',
}
def evidence():
    raw=(ROOT/'evidence/evidence.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=EVIDENCE_SHA:raise ValueError('Aggregate evidence checksum mismatch')
    return json.loads(raw)

def holm(p):
    seen=0.;out={}
    for i,k in enumerate(sorted(p,key=p.get)):
        seen=max(seen,min(1.,(len(p)-i)*p[k]));out[k]=seen
    return out

@lru_cache(maxsize=10)
def draws(sizes):
    """Same PCG64 stream/order as the archived two-level bootstrap. Relation counts
    may differ; group order is the original encounter order, not string order."""
    import numpy as np
    rng=np.random.default_rng(0);n=len(sizes);dims=np.asarray(sizes)
    if min(sizes)<1:raise ValueError('empty relation cohort')
    # One cache shared across table cells. Keep original PCG64 per-split calls.
    frames=np.empty((10000,n),dtype=np.int16);picks=np.empty((10000,n,max(sizes)),dtype=np.int16)
    for i in range(len(frames)):
        frames[i]=rng.choice(n,size=n,replace=True)
        if min(sizes)==max(sizes):
            picks[i]=rng.integers(0,sizes[0],size=(n,sizes[0]))
        else:
            for j,f in enumerate(frames[i]):
                size=sizes[f]
                picks[i,j,:size]=rng.integers(0,size,size=size)
    return frames,picks

def interval(groups,level):
    import numpy as np
    blocks=[np.asarray(z,dtype=float) for seed,z in groups]
    sizes=tuple(map(len,blocks));sel,p=draws(sizes)
    if min(sizes)==max(sizes):
        vs=np.stack(blocks);bs=vs[sel[:,:,None],p].mean(axis=2).mean(axis=1)
    else:
        # Stratified subset operations avoid extrapolating short cohorts.
        xy=np.empty(sel.shape)
        for i,v in enumerate(blocks):
            mask=sel==i;xy[mask]=v[p[mask][:,:len(v)]].mean(axis=1)
        bs=xy.mean(axis=1)
    return float(np.mean([v.mean() for v in blocks])),*np.quantile(bs,[(1-level)/2,1-(1-level)/2]).tolist()

def relation(z,id):
    primary=id=='1';level=1-.05/(8 if primary else 6)
    for name in z['contrasts']:
        if name.endswith('_vs_random')==primary: continue
        for m in MODELS:
            d,lo,hi=interval(z['relation_differences_by_split'][m][name],level)
            a,b=z['contrasts'][name]
            yield dict(model=m,first=a,second=b,delta_auc=d,ci_low=lo,ci_high=hi)

def classification(z,full):
    cls=z['classification'];padj=holm({(m,d):p for m,d,_,_,_,_,p in cls})
    for m,d,acc,aci,f1,fci,p in sorted(cls,key=lambda v:(v[0],v[1])):
        a=dict(model=m,dataset=d,delta_accuracy_pp=acc,delta_macro_f1_pp=f1)
        if full:a.update(acc_ci95=aci,f1_ci95=fci,p=p,p_holm=padj[m,d])
        yield a

def stsb(z):
    table=z['semantic_similarity'];h=holm({r[0]:r[-1] for r in table})
    for m,sp0,sp1,sci,pr0,pr1,pci,p in table:
        yield dict(model=m,untuned_spearman=sp0,delta_spearman=sp1-sp0,spearman_ci95=sci,
                   delta_pearson=pr1-pr0,pearson_ci95=pci,p_spearman=p,p_holm=h[m])

def ablation(z):
    groups=defaultdict(list)
    for model,dataset,step,nsenses,perdim,covered in z['ablation_by_vocabulary']:
        groups[model,step].append((dataset,nsenses,perdim,100*covered/WIDTHS[model]))
    for model,step in sorted(groups):
        v=groups[model,step]
        assert {q[0] for q in v}=={'20NG','emotion','sms_spam'} and len(v)==3
        yield dict(model=model,step=step,senses=mean(q[1] for q in v),senses_per_labelled_dimension=mean(q[2] for q in v),
                   coverage_pct=mean(q[3] for q in v))

def grid(z):
    groups=defaultdict(list)
    for m,rho,tau,seed,nrels,score in z['grid_by_split']:
        assert nrels>0;groups[m,rho,tau].append((seed,score))
    for (m,rho,tau),v in groups.items():
        assert len(v)==10 and {s for s,_ in v}==set(range(10))
        yield dict(model=m,method='matched_random' if rho is None else 'weinterpret_rsca',
                   rho=rho,tau=tau,mean_auc=mean(score for _,score in v))

def pos(z):
    import numpy as np
    rng=np.random.default_rng(0)
    for m in MODELS:
        arms=z['pos_stability']
        v={}
        for a in ('N','X'):
            vals=arms[a][m];seeds=sorted(vals['weinterpret_rsca'],key=int)
            v[a]=np.array([vals['weinterpret_rsca'][s] for s in seeds])
            v[a+'gap']=v[a]-np.array([vals['frequency_only'][s] for s in seeds])
        n=len(v['N']);assert n==len(v['X'])==20
        # Archive alternates draws from X then N, and draws another comparison
        # for the frequency advantage before proceeding to the next model.
        idx=rng.integers(0,n,size=(10000,2,n))
        boot=v['X'][idx[:,0]].mean(1)-v['N'][idx[:,1]].mean(1)
        rng.integers(0,n,size=(10000,2,n))
        yield dict(model=m,quantity='stability',N=float(v['N'].mean()),X=float(v['X'].mean()),
                   X_minus_N=float(v['X'].mean()-v['N'].mean()),difference_ci95=np.quantile(boot,[.025,.975]).tolist())
        for base in ('matched_random','frequency_only'):
            out=dict(model=m,quantity='relation_auc_minus_'+base)
            for a in ('N','X'):
                point,lo,hi=interval(z['pos_recovery'][a][m][base],.95)
                out[a]=point;out[a+'_ci95']=[lo,hi]
            yield out
        yield dict(model=m,quantity='number_of_mappable_classes_out_of_10',
                   N=sum(z['pos_class_passes']['N'][m]),X=sum(z['pos_class_passes']['X'][m]))

def records(z,i):
    if i in ('1','2'):return relation(z,i)
    if i in ('3','11'):
        from coordinate_specificity.reproduce import table_rows
        return table_rows(i)
    if i=='4':
        from extra_analysis.reproduce import geometry_rows
        return geometry_rows()
    if i in ('5','10'):return classification(z,i=='10')
    if i=='6':return stsb(z)
    if i=='7':return ablation(z)
    if i=='8':return grid(z)
    if i=='9':return pos(z)
    if i=='human':
        h=z['human'];assert h['n_responses']==h['n_lists']*h['n_participants']
        return [dict(correct=h['n_correct'],responses=h['n_responses'],accuracy_percent=100*h['n_correct']/h['n_responses'])]
    raise ValueError(i)

def cell(v,dec):
    if isinstance(v,float):return f'{v:.{dec}f}'
    if isinstance(v,list):return '['+', '.join(cell(a,dec) for a in v)+']'
    return '—' if v is None else str(v)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    group=a.add_mutually_exclusive_group()
    group.add_argument('--table',choices=('all',*TABLES),default='all')
    group.add_argument('--all',dest='table',action='store_const',const='all',default=argparse.SUPPRESS,
                       help='show all manuscript tables and the historical human summary (default)')
    a.add_argument('--json',action='store_true',help='emit machine-readable full-precision values on stdout')
    args=a.parse_args();z=evidence();out={t:list(records(z,t)) for t in (TABLES if args.table=='all' else [args.table])}
    if args.json:print(json.dumps(out,indent=2,allow_nan=False));return
    for t,rows in out.items():
        print(f"\n{('Table '+t) if t!='human' else 'Human study'} — {LABELS[t]}")
        header=None
        for row in rows:
            if tuple(row)!=header:header=tuple(row);print(' | '.join(header))
            print(' | '.join(cell(v,3 if k in ('p','p_holm','p_spearman') else
                2 if t in ('5','10','human') else 1 if t=='7' or (t=='4' and k=='retention10_pct') else
                4 if t in ('3','11') or (t=='6' and k!='untuned_spearman') else 3) for k,v in row.items()))
    if not args.json and any(t in out for t in ('5','10')):
        print("\nBanking77/MultiQA displays the original archived cell, not a confirmed independent rerun; see DATA_NOTICES.md.")

if __name__=='__main__':main()
