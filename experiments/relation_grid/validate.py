"""Check that the reference cell (5, 100) reproduces the Section 5.2 native rows."""
import glob, json, os, sys
import numpy as np

def published(root):
    out = {}
    for f in glob.glob(os.path.join(root, "*", "per_relation_measurements.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if ":" in r["model"] or r["method"] not in ("weinterpret_rsca", "frequency_only"):
                continue
            out[(r["model"], r["seed"], r["method"], r["dims_per_relation"], r["relation"])] = (
                r["held_out_relation_auc"], list(r["dimensions"]))
    return out

def main(grid_dir, published_root):
    pub = published(published_root)
    n = bad = 0
    for f in glob.glob(os.path.join(grid_dir, "*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r["rho"] != 5 or r["tau"] != 100:
                continue
            key = (r["model"], r["seed"], r["method"], r["dims_per_relation"], r["relation"])
            n += 1
            if key not in pub or pub[key][1] != list(r["dimensions"]) or not np.isclose(pub[key][0], r["held_out_relation_auc"], atol=1e-12):
                bad += 1
                if bad <= 5:
                    print("mismatch", key, pub.get(key), r["held_out_relation_auc"], r["dimensions"])
    print(f"reference rows: {n}, mismatches: {bad}")
    return int(bad > 0 or n == 0)

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
