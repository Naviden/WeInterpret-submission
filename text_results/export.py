"""Optional: extract the paper's native AUC split means and selected classifier settings.

Run against the complete historical release identified in DATA_NOTICES.md, not the
compact public package: python text_results/export.py SOURCE NEW_JSON_PATH.
Only pre-existing relation summary and classification cell files are opened.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

MODELS = ('all-MiniLM-L6-v2', 'all-mpnet-base-v2')
METHODS = ('weinterpret_rsca', 'matched_random', 'frequency_only')


def extract(source):
    results = source / 'results'
    base = results / 'relation_comparison' / 'primary'
    groups = defaultdict(dict)
    for model in MODELS:
        for half in ('a', 'b'):
            directory = base / f'{model}_{half}'
            if not (directory / 'RUN_COMPLETE.json').is_file():
                raise ValueError(f'Incomplete source for {model}/{half}')
            with (directory / 'per_relation_measurements.jsonl').open() as f:
                for line in f:
                    r = json.loads(line)
                    if r['model'] != model or int(r['dims_per_relation']) != 2 or r['method'] not in METHODS:
                        continue
                    bucket = groups[model, int(r['seed']), r['method']]
                    if r['relation'] in bucket or not 0 <= r['held_out_relation_auc'] <= 1:
                        raise ValueError('Duplicate relation or invalid AUC')
                    bucket[r['relation']] = r['held_out_relation_auc']
    if len(groups) != 60:
        raise ValueError('Expected 2 encoders × 10 splits × 3 methods')
    split_means = []
    for model in MODELS:
        for seed in range(10):
            by_method = [groups[model, seed, meth] for meth in METHODS]
            relations = set(by_method[0])
            if len(relations) != 25 or not all(set(v) == relations for v in by_method):
                raise ValueError('Expected the same 25 relations across all methods')
            split_means.append([model, seed, len(relations), *[mean(v.values()) for v in by_method]])

    choices = []
    for path in sorted((results / 'classification').glob('*.json')):
        c = json.loads(path.read_bytes())
        boost, damp = c['tuned']['selected_cell']
        if c['tuned']['selected_is_identity'] != (boost == damp == 1):
            raise ValueError('Identity flag disagrees with selected settings')
        choices.append([c['model'], c['dataset'], boost, damp])
    if len(choices) != 31 or len({tuple(row[:2]) for row in choices}) != 31:
        raise ValueError('Expected 31 distinct classification cells')
    return {'native_split_columns': ['encoder', 'seed', 'n_relations', *METHODS],
            'native_splits': split_means,
            'choice_columns': ['encoder', 'dataset', 'boost', 'dampen'],
            'classification_choices': choices}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    payload = extract(args.source)
    with args.out.open('x') as out:
        out.write(json.dumps(payload, indent=2, allow_nan=False) + '\n')
