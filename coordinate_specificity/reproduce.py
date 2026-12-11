"""Read-only reproduction of Tables 3 and 11 and Appendix F from coordinate measurements."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
FRAME_IDS = tuple(range(931, 941))
MODELS = ("mini", "mpnet")
METHODS = ("released_rsca", "rebuilt_rsca", "raw")
EVIDENCE_HASH = "1db588cf3817a59a6ec3bb357bf02982282d99b25aebb63d07410becb1072c7b"
REPS, SEED = 10_000, 20261211

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def checked_inputs():
    if digest(D/"provenance.json") != EVIDENCE_HASH:
        raise ValueError("Coordinate provenance checksum mismatch")
    meta = json.loads((D/"provenance.json").read_text())
    if digest(D/"PROTOCOL.md") != meta["locked_protocol_sha256"]:
        raise ValueError("Coordinate protocol checksum mismatch")
    for name,value in meta["tables_input_files_sha256"].items():
        if digest(D/name) != value:
            raise ValueError(f"{name}: checksum mismatch")
    return meta

def draws(frames, axes, n=REPS):
    # Keep draw order and PCG64 stream identical to the locked analysis.
    rng = np.random.default_rng(SEED)
    return (rng.multinomial(frames,np.full(frames,1/frames),size=n),
            rng.multinomial(axes,np.full(axes,1/axes),size=n))

def point(a):
    counts=np.isfinite(a).sum(axis=1)
    keep=counts>0
    return float((np.nansum(a,axis=1)[keep]/counts[keep]).mean()) if keep.any() else None

def interval(a, fdraw, adraw, confidence):
    finite=np.isfinite(a)
    if min(finite.any(0).sum(),finite.any(1).sum()) < 2:
        return None
    counts=adraw@finite.T
    sums=adraw@np.where(finite,a,0).T
    means=np.divide(sums,counts,out=np.zeros_like(sums,dtype=float),where=counts>0)
    weights=fdraw*(counts>0)
    den=weights.sum(1)
    use=den>0
    values=(means*weights).sum(1)[use]/den[use]
    return np.quantile(values,[(1-confidence)/2,1-(1-confidence)/2]).tolist()

def evidence():
    checked_inputs()
    design=json.loads((D/"assignments.json").read_text())["models"]
    with (D/"measurements.csv").open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    return design,rows

@lru_cache(maxsize=1)
def outputs():
    design,rows=evidence()
    fdraw,adraw=draws(len(FRAME_IDS),128)
    tables={"3":[], "11":[], "paired":[], "coverage":[]}
    for m in MODELS:
        model=design[m]["model"]
        items=design[m]["items"]
        coords={it["dim"]:j for j,it in enumerate(items)}
        if len(items)!=128 or len(coords)!=128:
            raise ValueError("Expected 128 different coordinates per model")
        val={method:np.full((2,len(FRAME_IDS),128),np.nan) for method in METHODS}
        counts={method:Counter() for method in METHODS}
        seen=set()
        for r in rows:
            if r["model"]!=m:
                continue
            k=r["method"]; j=coords[int(r["coordinate"])]; t=FRAME_IDS.index(int(r["frame"]))
            key=k,t,j
            if key in seen: raise ValueError("Repeated coordinate/frame measurement")
            seen.add(key);counts[k][r["status"]]+=1
            if r["status"]!="ok":
                if r["assigned_auc"] or any(r[f"matched_auc_{i}"] for i in range(1,6)):
                    raise ValueError("Non-evaluable measurement contains an AUC")
                continue
            a=float(r["assigned_auc"])
            cs=[float(r[f"matched_auc_{i}"]) for i in range(1,6)]
            if not (10<=int(r["pairs_per_arm"])<=60 and all(0<=v<=1 for v in [a,*cs])):
                raise ValueError("Invalid balanced-panel measurement")
            val[k][:,t,j]=[a,np.mean(cs)]
        if len(seen)!=3*len(FRAME_IDS)*128:raise ValueError("Incomplete panel")
        gaps={}
        for k in METHODS:
            assigned,matched=val[k]
            gap=gaps[k]=assigned-matched
            mask=np.isfinite(gap);release=k=="released_rsca";level=.975 if release else .95
            tables["3" if release else "11"].append(dict(
                model=model,annotation=k,assigned_auc=point(assigned),matched_auc=point(matched),
                difference=point(gap),confidence=level,interval=interval(gap,fdraw,adraw,level),
                evaluable_coordinates=int(mask.any(0).sum()),sampled_coordinates=len(items),
                evaluable_coordinate_frames=int(mask.sum()),possible_coordinate_frames=int(mask.size)))
            labels=[tuple(x["labels"][k]) if x["labels"][k] is not None else None for x in items]
            assigned_labels=Counter(q for q in labels if q is not None)
            eval_labels={q for q,ok in zip(labels,mask.any(0)) if ok}
            most=assigned_labels.most_common(1)
            tables["coverage"].append(dict(model=model,annotation=k,distinct_assigned=len(assigned_labels),
                distinct_evaluable=len(eval_labels),most_frequent_label=list(most[0][0]) if most else None,
                coordinates_with_most_frequent_label=most[0][1] if most else 0,
                statuses=dict(counts[k]),evaluable_cells_by_frame=mask.sum(1).tolist()))
        for k in ("released_rsca","rebuilt_rsca"):
            diff=gaps[k]-gaps["raw"]  # NaNs enforce common axis/frame support.
            tables["paired"].append(dict(model=model,contrast=f"{k}_minus_raw",difference_of_gaps=point(diff),
                 confidence=.95,interval=interval(diff,fdraw,adraw,.95),
                 common_coordinate_frames=int(np.isfinite(diff).sum())))
    return tables

def table_rows(table):
    """Return one dictionary per printed row, in manuscript order, at full precision."""
    if str(table) not in ("3","11"):
        raise ValueError("coordinate tables are 3 and 11")
    return outputs()[str(table)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--table",choices=("3","11","appendix","all"),default="all")
    p.add_argument("--json",action="store_true",help="Print a single full-precision JSON object.")
    args=p.parse_args()
    keys={"all":("3","11","paired","coverage"),"appendix":("11","paired","coverage")}.get(args.table,(args.table,))
    result={k:outputs()[k] for k in keys}
    if args.json:print(json.dumps(result,indent=2,allow_nan=False))
    else:
        for k,ls in result.items():
            print(f"\n{('Table '+k) if k.isdigit() else ('Appendix F: '+k)}")
            for row in ls:print(" | ".join(f"{key}={value:.4f}" if isinstance(value,float) else
                f"{key}=[{value[0]:.4f}, {value[1]:.4f}]" if key=="interval" else
                f"{key}={value}" for key,value in row.items()))

if __name__=="__main__":main()
