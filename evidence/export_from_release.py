"""Rebuild only the public aggregate evidence; never opens participant data or raw texts.

Optional: python evidence/export_from_release.py /path/to/WeInterpret_release --out /new/directory
Use the historical release commit identified in DATA_NOTICES.md. This exporter is unnecessary
for the normal offline reproduce.py command. Only the result tables, not opaque pickles, are read.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

MODELS = ("all-mpnet-base-v2", "all-MiniLM-L6-v2")


def export(release, dest):
    root = Path(release).resolve()
    dest = Path(dest).resolve(); dest.mkdir(exist_ok=True, parents=True)
    if any((dest/n).exists() for n in ("evidence.json", "source_hashes.json")):
        raise FileExistsError("Use a new empty destination; do not overwrite existing evidence")
    r = root / "results"; hashes = {}
    def take(p):
        data = p.read_bytes()
        hashes[str(p.relative_to(root))] = hashlib.sha256(data).hexdigest()
        return data
    def read(p): return json.loads(take(p))
    def lines(p): return [json.loads(v) for v in take(p).splitlines() if v.strip()]
    def paired(rows, model, method1, method2):
        vals = defaultdict(list)
        for (m, seed, _), v in rows.items():
            if m == model and method1 in v and method2 in v:
                vals[seed].append(v[method1] - v[method2])
        return [[s, x] for s,x in vals.items()]
    comparisons = dict(
        native_vs_spine=["native/weinterpret_rsca","spine/own_top_words"],
        native_vs_polar=["native/weinterpret_rsca","polar/own_antonym_axes"],
        spine_vs_spine=["spine/weinterpret_rsca","spine/own_top_words"],
        polar_vs_polar=["polar/weinterpret_rsca","polar/own_antonym_axes"],
        **{s+"_vs_random":[s+"/weinterpret_rsca",s+"/matched_random"] for s in ("native","spine","polar")})
    tab=defaultdict(dict)
    for d in sorted((r/"relation_comparison/primary").iterdir()):
        if not d.is_dir(): continue
        read(d/"RUN_COMPLETE.json")
        for z in lines(d/"per_relation_measurements.jsonl"):
            a=z.get("held_out_relation_auc")
            if int(z["dims_per_relation"])!=2 or a is None or not math.isfinite(float(a)): continue
            sp,m=z['model'].split(':',1) if ':' in z['model'] else ('native',z['model'])
            tab[m,int(z['seed']),z['relation']][sp+'/'+z['method']]=float(a)
    t12={m:{k:paired(tab,m,*arms) for k,arms in comparisons.items()} for m in MODELS}
    for v in t12.values():
        assert all(len(splits)==10 and all(len(scores)==25 for s,scores in splits) for splits in v.values())
    cls=[]
    for p in sorted((r/"classification").glob("*.json")):
        z=read(p);t=z['tuned'];cls.append([z['model'],z['dataset'],t['test_acc_delta_pp'],t['acc_ci'],
            t['test_f1_delta_pp'],t['f1_ci'],z['random_dimension_null']['p_value_f1']])
    sts=[]
    for p in sorted((r/"semantic_similarity").glob("*.json")):
        z=read(p);t=z["tuned"];sts.append([z['model'],t['original']['spearman'],t['tuned']['spearman'],
            t['spearman_ci'],t['original']['pearson'],t['tuned']['pearson'],t['pearson_ci'],
            z['random_dimension_null']['p_value_spearman']])
    ab=list(csv.DictReader(take(r/'ablation/ablation_metrics.csv').decode().splitlines()))
    assert len(cls)==31 and len(sts)==6 and len(ab)==120
    ab=[[v['model'],v['dataset'],int(v['step']),int(v['num_senses']),float(v['senses_per_dim']),int(v['total_dims'])] for v in ab]
    grids=defaultdict(dict)
    for p in sorted((r/"relation_grid").glob("*.jsonl")):
        for z in lines(p):
            if int(z['dims_per_relation'])!=2 or z['method'] not in ('weinterpret_rsca','matched_random'):continue
            grids[z['model'],z['rho'],z['tau'],int(z['seed'])][z['relation']]=float(z['held_out_relation_auc'])
    grd=[[m,rho,tau,seed,len(z),mean(z.values())] for (m,rho,tau,seed),z in grids.items()]
    assert len(grd)==420
    dis=r/'pos_extension';bc={};cc={};dd={}
    for arm,folder in [('N','nouns'),('X','posx')]:
        for p in sorted((dis/('mapping_stability_'+folder)).glob("*.json")):
            if len(p.stem)!=16 or any(i not in "0123456789abcdef" for i in p.stem):continue
            z=read(p);hp=z.get('hyperparameters',{})
            if hp.get('condition')=='primary' and int(hp.get('dims_per_relation',-1))==2 and 'chance_corrected' in z.get('metrics',{}):
                if z['method'] in ['weinterpret_rsca','frequency_only']:
                    bc.setdefault(arm,{}).setdefault(z['embedding_model'],{}).setdefault(z['method'],{})[str(z['seed'])]=z['metrics']['chance_corrected']
        tab=defaultdict(dict)
        for z in lines(dis/('relation_comparison_'+folder)/'per_relation_measurements.jsonl'):
            a=z.get('held_out_relation_auc')
            if int(z['dims_per_relation'])==2 and a is not None and math.isfinite(float(a)):
                tab[z['model'],int(z['seed']),z['relation']][z['method']]=float(a)
        cc[arm]={m:{k:paired(tab,m,'weinterpret_rsca',k) for k in ('frequency_only','matched_random')} for m in MODELS}
    gate=read(dis/'gate.json')
    for arm in ('N','X'):
        dd[arm]={m:[bool(z['passes']) for z in gate[arm]['results'].values() if z['model']==m] for m in MODELS}
        assert all(len(vals)==10 for vals in dd[arm].values())
    out=dict(contrasts=comparisons,relation_differences_by_split=t12,classification=cls,
             semantic_similarity=sts,ablation_by_vocabulary=ab,grid_by_split=grd,
             pos_stability=bc,pos_recovery=cc,pos_class_passes=dd,
             human=dict(n_correct=2089,n_responses=2400,n_participants=80,n_lists=30,
                        origin="Manuscript aggregate counts only, independently of response files."))
    (dest/'evidence.json').write_text(json.dumps(out,ensure_ascii=True,separators=(',',':'),allow_nan=False)+'\n')
    # Hash selected original sources only, with relative paths. For stability, the
    # program reads the eligible record headers; publish a single digest of their
    # ordered relative-path/digest pairs instead of thousands of private metadata files.
    ordered=sorted(hashes.items())
    groups=defaultdict(list)
    for path,h in ordered:
        parts=path.split('/'); groups['/'.join(parts[:3]) if parts[1] in ('pos_extension','relation_comparison') else '/'.join(parts[:2])].append([path,h])
    provenance={key:{'n_original_files':len(items),'sha256_of_sorted_source_index':hashlib.sha256(
                    json.dumps(items,ensure_ascii=True,separators=(',',':')).encode()).hexdigest()} for key,items in groups.items()}
    (dest/'source_hashes.json').write_text(json.dumps(provenance,indent=2,sort_keys=True)+'\n')


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("release");a.add_argument("--out",required=True)
    opts=a.parse_args();export(opts.release,opts.out)
