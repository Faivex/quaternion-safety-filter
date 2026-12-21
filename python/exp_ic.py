"""R2-6: behaviour for initial states outside the certified ellipsoid but
inside the physical constraint set (||q_v||<=qbar, ||w||<=wmax)."""
import numpy as np, json
from multiprocessing import Pool
from sim import *
des = dict(np.load("design_gyro.npz"))
P = des["P"]
rng = np.random.default_rng(7)
def sample(nwant):
    out = []
    while len(out) < nwant:
        qv = rng.standard_normal(3); qv *= QBAR * rng.uniform(0, 1) ** (1 / 3) / np.linalg.norm(qv)
        w = rng.standard_normal(3); w *= WMAX * rng.uniform(0, 1) ** (1 / 3) / np.linalg.norm(w)
        z = np.concatenate([qv, w])
        V = z @ P @ z
        if 1.0 < V:
            out.append(z)
    return out
def run(z):
    x0 = np.zeros(13); x0[6:10] = np.concatenate([[np.sqrt(1 - z[:3] @ z[:3])], z[:3]]); x0[10:] = z[3:]
    res = {}
    for name, f in [("blend", Blend(des)), ("qp", EllipsoidQP(des, kappa=20.0)), ("none", Filter())]:
        lg = simulate(1, f, x0=x0, T=8.0)
        V = np.einsum("ij,jk,ik->i", lg["z"], P, lg["z"])
        inside = np.where(V <= 1.0)[0]
        m = metrics(lg, P)
        res[name] = dict(V0=float(V[0]), reenter=bool(len(inside) > 0),
                         t_reenter=(float(lg["t"][inside[0]]) if len(inside) else None),
                         stays_after=(bool(np.all(V[inside[0]:] <= 1.0 + 1e-6)) if len(inside) else None),
                         viol_q=bool(m["max_qv"] > QBAR), viol_w=bool(m["max_w"] > WMAX),
                         max_qv=float(m["max_qv"]), max_w=float(m["max_w"]))
    return res
if __name__ == "__main__":
    import os
    Z = sample(200)
    done = [json.loads(l) for l in open("results/ic_partial.jsonl")] if os.path.exists("results/ic_partial.jsonl") else []
    todo = Z[len(done):]
    print("todo", len(todo), flush=True)
    with Pool(2) as pool, open("results/ic_partial.jsonl", "a") as fh:
        for r in pool.imap(run, todo):
            fh.write(json.dumps(r) + "\n"); fh.flush(); done.append(r)
    json.dump(done, open("results/ic_outside.json", "w"), indent=0)
    print("done", len(done))
