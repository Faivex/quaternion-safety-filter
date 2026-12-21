"""R2-4 / R4-3: tuning / sensitivity sweep of the robust HOCBF baseline."""
import numpy as np, itertools, json, sys
from multiprocessing import Pool
from sim import *
K0 = [1, 2, 5, 10, 20, 50]; K1 = [1, 2, 5, 10, 20, 50]; PS = [1.0, 1e2, 1e4]
def run(args):
    k0, k1, p, scn, don = args
    m = metrics(simulate(scn, HOCBF(k0=k0, k1=k1, kw=5.0, p=p, robust=True), dist_on=don))
    return dict(k0=k0, k1=k1, p=p, scn=scn, dist=don, max_qv=float(m["max_qv"]), max_w=float(m["max_w"]),
                safe=bool(m["max_qv"] <= QBAR and m["max_w"] <= WMAX), rmse=float(m["rmse_pos"]),
                slack=float(m.get("slack_frac", 0)), tv=float(m["tv_u"]))
if __name__ == "__main__":
    import os
    jobs = [(a, b, c, s, d) for a, b, c in itertools.product(K0, K1, PS)
            for s in [1, 2, 3] for d in [True, False]]
    done = [json.loads(l) for l in open("results/sweep_partial.jsonl")] if os.path.exists("results/sweep_partial.jsonl") else []
    have = {(d["k0"], d["k1"], d["p"], d["scn"], d["dist"]) for d in done}
    todo = [j for j in jobs if j not in have]
    print("todo", len(todo), "of", len(jobs), flush=True)
    with Pool(2) as pool, open("results/sweep_partial.jsonl", "a") as fh:
        for r in pool.imap_unordered(run, todo, chunksize=2):
            fh.write(json.dumps(r) + "\n"); fh.flush(); done.append(r)
    json.dump(done, open("results/hocbf_sweep.json", "w"), indent=0)
    print("done", len(done))
