"""Rebuild Table 4 query statistics from frozen numerical inputs, without training."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
K = (10, 25, 50)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(native_dir, transforms_dir, output, manifest):
    import numpy as np
    from scipy.stats import rankdata
    s = np.sort(np.random.default_rng(manifest['sample_seed']).choice(
        manifest['universe_size'], manifest['sample_size'], replace=False))
    out = io.StringIO(newline='')
    w = csv.writer(out, lineterminator='\n')
    w.writerow(['encoder', 'space', 'intersection10', 'intersection25', 'intersection50', 'rank_correlation'])
    def norm(x):
        norms = np.linalg.norm(x, axis=1)
        if not (np.isfinite(norms) & (norms > 1e-12)).all():
            raise ValueError('original analysis found no zero/invalid rows in these frozen inputs')
        return x / norms[:, None]
    def top(m):
        cols = np.argpartition(-m, 49, axis=1)[:, :50]
        order = np.argsort(-np.take_along_axis(m, cols, axis=1), axis=1, kind='stable')
        return np.take_along_axis(cols, order, axis=1)
    for model, spec in manifest['models'].items():
        npy = native_dir / spec['native_name']
        if digest(npy) != spec['native_sha256']:
            raise ValueError('native input hash mismatch: ' + npy.name)
        data = np.load(npy, mmap_mode='r', allow_pickle=False)
        if len(data) != manifest['universe_size']:
            raise ValueError('unexpected number of native vocabulary rows')
        x = np.asarray(data[s], dtype=np.float64)
        native = norm(x)
        for space in ('spine', 'polar'):
            npz = transforms_dir / spec[space]['name']
            if digest(npz) != spec[space]['sha256']:
                raise ValueError('transform hash mismatch: ' + npz.name)
            with np.load(npz, allow_pickle=False) as t:
                z = ((x-t['mean'])/t['std']) @ t['encoder_weight'] + t['encoder_bias'] if space == 'spine' else x @ t['projection']
            trans = norm(np.clip(z, 0., 1.) if space == 'spine' else z)
            for start in range(0,len(s),64):
                stop = min(start+64,len(s))
                native_sim = native[start:stop] @ native.T
                trans_sim = trans[start:stop] @ trans.T
                local, cols = np.arange(stop-start), np.arange(start,stop)
                native_sim[local,cols] = trans_sim[local,cols] = -np.inf
                a,b = top(native_sim), top(trans_sim)
                for j,i in enumerate(cols):
                    mask = np.arange(len(s)) != i
                    rn,rt = (rankdata(m[j,mask], method='average') for m in (native_sim,trans_sim))
                    rn -= rn.mean()
                    rt -= rt.mean()
                    r = float((rn @ rt) / np.sqrt((rn @ rn)*(rt @ rt)))
                    w.writerow([model,space,*[len(set(a[j,:k]) & set(b[j,:k])) for k in K],r])
            print(model, space, len(s), 'queries', flush=True)
    output.write_bytes(gzip.compress(out.getvalue().encode(),mtime=0))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native-dir', type=Path, required=True)
    p.add_argument('--transforms-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('refusing to overwrite an existing output')
    run(args.native_dir,args.transforms_dir,args.output,json.loads((HERE/'provenance.json').read_text())['geometry'])
