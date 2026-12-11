"""Reproduce the JDSA numerical appendix to the submission's code package offline."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import statistics as stats
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
TABLE={('all-mpnet-base-v2','spine'):('69.5','.552','.537','.524','.580'),
       ('all-mpnet-base-v2','polar'):('36.8','.245','.212','.194','.374'),
       ('all-MiniLM-L6-v2','spine'):('71.3','.573','.538','.515','.714'),
       ('all-MiniLM-L6-v2','polar'):('32.8','.213','.170','.154','.350')}
GLOSS={'all-mpnet-base-v2':(-.8563,-.8605,20),'all-MiniLM-L6-v2':(-.8643,-.8660,18),'all-distilroberta-v1':(-.8586,-.8582,13)}


def must(ok,reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def geometry_rows(queries=HERE/'geometry_queries.csv.gz'):
    """Recompute the four Table 4 rows from per-query counts and correlations."""
    with (HERE/'geometry_expected.csv').open() as f:
        ref={(r['model'],r['space']):r for r in csv.DictReader(f)}
    grouped=defaultdict(list)
    with gzip.open(queries,'rt') as f:
        for r in csv.DictReader(f):
            inter=[int(r[f'intersection{k}']) for k in (10,25,50)]
            corr=float(r['rank_correlation'])
            must(all(0<=i<=k for i,k in zip(inter,(10,25,50))) and -1<=corr<=1,'invalid geometry row')
            grouped[r['encoder'],r['space']].append((inter[0]/10,*[i/(2*k-i) for i,k in zip(inter,(10,25,50))],corr))
    must(set(grouped)==set(ref)==set(TABLE),'missing geometry groups')
    rows=[]
    for key in TABLE:
        rs=grouped[key]
        must(len(rs)==5000==int(ref[key]['n_words']),'expected exactly 5000 queries per row')
        vals=list(map(stats.fmean,zip(*rs)))
        for i,col in enumerate(('recall_k10','jaccard_k10','jaccard_k25','jaccard_k50','cosine_rank_spearman')):
            must(abs(vals[i]-float(ref[key][col]))<1e-10,'geometry mismatch vs original full-precision aggregate')
        disp=[f'{100*vals[0]:.1f}',*[f'{x:.3f}'.lstrip('0') for x in vals[1:]]]
        must(tuple(disp)==TABLE[key],'geometry mismatch vs manuscript')
        rows.append(dict(encoder=key[0],space=key[1],retention10_pct=100*vals[0],
                         jaccard10=vals[1],jaccard25=vals[2],jaccard50=vals[3],mean_spearman=vals[4]))
    return rows


def geometry(queries):
    print('Table 4: encoder, transform, R10 (%), J10, J25, J50, mean rank correlation')
    for row in geometry_rows(queries):
        print(' ',row['encoder'],row['space'],f"{row['retention10_pct']:.1f}",
              *(f'{row[k]:.3f}' for k in ('jaccard10','jaccard25','jaccard50','mean_spearman')))


def coverage(repo):
    with (HERE/'coverage.csv').open() as f:
        rows=list(csv.DictReader(f))
    must(len({(r['encoder'],r['vocabulary']) for r in rows})==len(rows)==30,'coverage: expected 30 maps')
    for r in rows:
        if repo is None:
            continue
        path=repo/'data/mappings'/r['vocabulary']/f"peculiar_df_{r['encoder']}_{r['vocabulary']}.csv"
        must(sha(path)==r['mapping_sha256'],'mapping byte hash mismatch: '+path.name)
        n=int(r['n_dimensions']); counts=[0]*n; rel=set()
        with path.open() as f:
            for entry in csv.DictReader(f):
                rel.add((entry['level_0'],entry['level_1']))
                for d in map(int,re.findall(r'\d+',entry['flagged_columns'])):
                    must(1<=d<=n,'dimension out of range')
                    counts[d-1]+=1
        labeled=[c for c in counts if c>0]
        values={'n_labeled_dimensions':len(labeled),'labeled_dimension_fraction':len(labeled)/n,
                'n_unique_relation_pairs':len(rel),'n_assignments':sum(counts),
                'labels_per_labeled_dimension_median':stats.median(labeled),
                'top_10pct_dimensions_assignment_share':sum(sorted(counts,reverse=True)[:math.ceil(n*.1)])/sum(counts)}
        for k,v in values.items():
            must(abs(float(r[k])-v)<1e-12,'coverage mismatch: '+path.name+' '+k)
    print('Coverage: 30 mappings'+(' independently recounted from exact files' if repo else ' (archived rows; pass --repo to recount released maps)'))
    for col,scale,expected in [('labeled_dimension_fraction',100,[97.9,100]),('n_unique_relation_pairs',1,[741,1342]),('labels_per_labeled_dimension_median',1,[2,3]),('top_10pct_dimensions_assignment_share',100,[22.3,27.8])]:
        vals=[scale*float(r[col]) for r in rows]; limits=[round(min(vals),1),round(max(vals),1)]
        must(limits==expected,'coverage range mismatch '+col)
        print(' ',col, *limits)


def rotations():
    with (HERE/'gloss_npmi.csv').open() as f:
        rows=list(csv.DictReader(f))
    must(len(rows)==93 and {r['encoder'] for r in rows}==set(GLOSS),'missing gloss cells')
    hashes=[r[f'record_sha256_seed{i}'] for r in rows for i in range(5)]
    must(len(set(hashes))==465 and all(re.fullmatch('[a-f0-9]{64}',s) for s in hashes),'invalid gloss record provenance')
    print('Gloss NPMI: native, mean across 30 distinct rotations, rotations below native')
    for model,(mn,mr,below) in GLOSS.items():
        these=[r for r in rows if r['encoder']==model]
        orig,=[float(r['npmi']) for r in these if r['basis']=='original' and int(r['draw'])==0]
        rotated={int(r['draw']):float(r['npmi']) for r in these if r['basis']=='rotation'}
        must(len(these)==31 and set(rotated)==set(range(30)),'incomplete rotation panel')
        actual=(round(orig,4),round(stats.fmean(rotated.values()),4),sum(v<orig for v in rotated.values()))
        must(actual==(mn,mr,below),'NPMI mismatch')
        print(' ',model,*actual)


def cases():
    a=json.loads((HERE/'case_checks.json').read_text())
    s=a['shap']; x=s['top_medians']; n=len(x)
    must(n==len(set(x))==10,'ten coordinate medians with no ties required')
    rho=1-6*sum((i-sorted(x,reverse=True).index(v))**2 for i,v in enumerate(x))/(n*(n*n-1))
    must(abs(stats.fmean(x)-s['observed'])<1e-12 and abs(rho-s['rank_correlation'])<1e-12,'SHAP aggregates disagree')
    must([round(v,3) for v in (s['observed'],rho,s['random_mean'],*s['random_95_reference'])]==[.207,.903,.100,.051,.163] and (s['n_random_at_least_observed'],s['n_draws'])==(16,10000),'SHAP manuscript check')
    b=a['banking']; cpu=b['cpu']
    delta=[round(s-b,6) for b,s in zip(cpu['baseline_test_scores_pct'],cpu['selected_test_scores_pct'])]
    must(delta==cpu['test_deltas_pp'] and [round(x,2) for x in delta]==[0,-.26],'Banking77 rerun mismatch')
    must([round(v,2) for v in b['archived']['test_deltas_pp']]==[.17,3.96] and b['archived']['boost_dampen']==cpu['boost_dampen']==[1.8,.8] and cpu['correct_baseline_and_selected']==[566,566] and cpu['train_val_test_sizes'][-1]==600,'Banking77 original/rerun checks')
    print('SHAP: top-ten mean .207; rank correlation .903; archived matched draws: mean .100, central 95% .051–.163; 16/10000 >= observed.')
    print('Banking77/MultiQA: original +.17/+3.96 pp; CPU 0.00/−.26 pp (566/600 both); same b=1.8,d=.8.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,help='review package root containing data/mappings (recommended for full recount)')
    p.add_argument('--queries',type=Path,default=HERE/'geometry_queries.csv.gz')
    p.add_argument('--diagnostics-only',action='store_true',help='skip Table 4 if already checked via reproduce.py --table all')
    args=p.parse_args()
    if not args.diagnostics_only:
        geometry(args.queries)
    coverage(args.repo); rotations(); cases()
