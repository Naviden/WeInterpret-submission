"""Reproduce the native-space level estimates in §5.2 and classifier counts in §6."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def checked_json(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'Checksum mismatch for {path.name}')
    return json.loads(raw)


def results():
    v = checked_json(HERE / 'sufficient.json', '8742459d68344d9740be844c7afe033d321ea19abbe1691d9c8f4c63d1658ce6')
    e = checked_json(HERE.parent / 'evidence/evidence.json', 'e763d232449e7173baada35c873d74f3d1c3bee36496c291bf4c0a239537821e')
    names = ('RSCA', 'matched_random', 'raw_counts')
    splits = defaultdict(dict)
    for model, seed, n, *means in v['native_splits']:
        if n != 25 or seed in splits[model] or len(means) != 3 or not all(0 <= a <= 1 for a in means):
            raise ValueError('Invalid native AUC split')
        splits[model][seed] = means
    expected = {'all-mpnet-base-v2': ['0.533','0.510','0.555'], 'all-MiniLM-L6-v2': ['0.547','0.504','0.566']}
    if set(splits) != set(expected) or not all(set(s) == set(range(10)) for s in splits.values()):
        raise ValueError('Incomplete native split panel')
    auc = {m: dict(zip(names, map(mean, zip(*groups.values())))) for m, groups in splits.items()}
    if any([f'{auc[m][n]:.3f}' for n in names] != cells for m,cells in expected.items()):
        raise ValueError('Native AUC results disagree with §5.2 at displayed precision')

    choices = {(m, d): (b, a) for m,d,b,a in v['classification_choices']}
    changes = {(m, d): (acc, f1) for m,d,acc,aci,f1,fci,p in e['classification']}
    if len(choices) != 31 or choices.keys() != changes.keys():
        raise ValueError('Mismatched classification panels')
    identity = {cell for cell, choice in choices.items() if choice == (1, 1)}
    zero = {cell for cell, deltas in changes.items() if deltas == (0, 0)}
    if not identity <= zero or (len(identity),len(zero)) != (8,11):
        raise ValueError('Classifier counts disagree with §6')
    return {'native_k2_auc': auc, 'classification': {'cells': len(choices), 'untuned_selected': len(identity),
            'both_deltas_exactly_zero': len(zero), 'nonidentity_with_both_deltas_zero': len(zero-identity)}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true'); args = parser.parse_args()
    r = results()
    if args.json:
        print(json.dumps(r, indent=2))
    else:
        print('§5.2 Native relation-first AUC, k=2, equally weighted split means:')
        for model, methods in r['native_k2_auc'].items():
            print(' ',model,', '.join(f'{m}={x:.3f}' for m,x in methods.items()))
        a = r['classification']
        print(f"§6 Classification: untuned selected in {a['untuned_selected']}/{a['cells']} cells; "
              f"both test changes exactly zero in {a['both_deltas_exactly_zero']}/{a['cells']}.")
