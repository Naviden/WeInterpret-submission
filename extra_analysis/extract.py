"""Recreate portable, paper-scope witnesses from specified author archives (offline)."""
import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

from geometry import digest


def save(path, data):
    emit(path,(json.dumps(data,indent=2)+'\n').encode())


def emit(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError('refusing to replace non-identical ' + path.name)
    else:
        with path.open('xb') as f:
            f.write(data)


def main(args):
    dest,ws,root = args.output,args.workspace,args.original
    inputs = {}
    def src(key,path):
        inputs[key] = digest(path)
        return path
    topo = json.loads(src('archived_geometry_result',ws/'work/weinterpret_reviewer_gn4y/final/results.json').read_text())['topology']
    native_dir = root/'data/cache/ruler_encodings'
    trans_dir = args.release/'data/fitted_spaces'
    geo = {k:topo[k] for k in ('universe_size','universe_declared_sha256','universe_file_sha256','sample_size','sample_seed','sample_vocabulary_sha256')}
    geo['models'] = {}
    for model,z in topo['metrics'].items():
        npy = native_dir/f'{model}__3afb5e6cf04974ae.npy'
        if digest(npy) != z['native_encoding_sha256']:
            raise ValueError('native matrix not matched')
        s = geo['models'][model] = {'native_name':npy.name,'native_sha256':z['native_encoding_sha256']}
        for space in ('spine','polar'):
            npz, = trans_dir.glob(f'{space}__{model}__*.npz')
            if digest(npz) != z[space]['transform_sha256']:
                raise ValueError('wrong release transform')
            s[space] = {'name':npz.name,'sha256':z[space]['transform_sha256']}
    topo_csv = src('archived_geometry_csv',ws/'work/weinterpret_reviewer_gn4y/final/topology_summary.csv')
    with topo_csv.open() as f, io.StringIO(newline='') as out:
        fields = ['model','space','n_words','recall_k10','jaccard_k10','jaccard_k25','jaccard_k50','cosine_rank_spearman']
        w = csv.DictWriter(out,fields,extrasaction='ignore',lineterminator='\n')
        w.writeheader()
        w.writerows(r for r in csv.DictReader(f) if r['space'] in ('polar','spine'))
        emit(dest/'geometry_expected.csv',out.getvalue().encode())
    cov=src('archived_coverage_csv',ws/'work/weinterpret_jdsa/released_mapping_coverage.csv')
    emit(dest/'coverage.csv',cov.read_bytes())
    ar=json.loads(src('axis_run_manifest',root/'analysis/axis_identifiability_manifest.json').read_text())
    ar_path=src('axis_raw_archive',root/ar['archive']['path'])
    if inputs['axis_raw_archive'] != ar['archive']['sha256']:
        raise ValueError('axis archive manifest hash mismatch')
    axis={}
    with tarfile.open(ar_path,'r:gz') as f:
        for member in f:
            if not member.isfile() or not re.fullmatch(r'axis_identifiability/[0-9a-f]{16}\.json', member.name):
                continue
            data=f.extractfile(member).read()
            obj=json.loads(data)
            h,m=obj['hyperparameters'],obj['metrics']
            arm=h.get('condition_family')
            if arm not in ('rotation','original') or 'npmi.mean' not in m:
                continue
            key=obj['embedding_model'],arm,h['condition_draw']
            entry=axis.setdefault(key,{})
            if obj['seed'] in entry:
                raise ValueError('duplicate cell+seed')
            entry[obj['seed']]=m['npmi.mean'],hashlib.sha256(data).hexdigest()
    if len(axis)!=93:
        raise ValueError('requires three encoders x (30 rotations + one original)')
    with io.StringIO(newline='') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(['encoder','basis','draw','npmi',*[f'record_sha256_seed{i}' for i in range(5)]])
        for key,z in sorted(axis.items()):
            if set(z)!=set(range(5)) or len({v for v,_ in z.values()})!=1:
                raise ValueError('nominal seed records must agree exactly')
            w.writerow([*key,z[0][0],*[z[i][1] for i in range(5)]])
        emit(dest/'gloss_npmi.csv',out.getvalue().encode())
    shap=json.loads(src('shap_archived_check',ws/'work/weinterpret_jdsa/revision66_shap_assessment.json').read_text())
    bank=json.loads(src('banking_archived_check',ws/'work/weinterpret_jdsa/revision66_banking_assessment.json').read_text())
    check={'shap':{k:shap[k] for k in ('statistic','reference','seed','n_draws','snapshot','top_medians','observed','random_mean','random_95_reference','n_random_at_least_observed','rank_correlation')},
           'banking':{'provenance':bank['provenance'],'metric_order':bank['metric_order'],'archived':bank['archived'],'cpu':{k:bank['cpu'][k] for k in ('boost_dampen','train_val_test_sizes','baseline_test_scores_pct','selected_test_scores_pct','test_deltas_pp','correct_baseline_and_selected')}}}
    save(dest/'case_checks.json',check)
    if args.manuscript:
        src('manuscript_version',args.manuscript)
    save(dest/'provenance.json',{'source_sha256':inputs,'geometry':geo,'axis':{'archive_name':ar_path.name,'commit':ar['provenance']['code_commit'],'config_sha256':ar['provenance']['config_sha256'],'wordnet_path_policy':ar['provenance']['wordnet_path_policy'],'data_versions':ar['provenance']['data_versions'],'distinct_native':3,'distinct_rotations':90,'contributing_records':465}})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('workspace','original','release','output'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--manuscript',type=Path)
    main(p.parse_args())
