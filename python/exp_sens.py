"""R5-3 / R6-4: sensitivity of the proposed filters to their tuning parameters,
and of the synthesized set to the design bounds."""
import numpy as np, json, itertools
from multiprocessing import Pool
from sim import *
from synthesis import Problem
des = dict(np.load("design_gyro.npz"))

def run_mix(args):
    hmin, hmax, shape, scn = args
    m = metrics(simulate(scn, Blend(des, hmin, hmax, shape)), des["P"])
    return dict(kind="mix", hmin=hmin, hmax=hmax, shape=shape, scn=scn,
                **{k: float(m[k]) for k in ["max_qv", "max_V", "mean_dev", "tv_u", "rmse_pos", "frac_active"]})

def run_kappa(args):
    kap, scn = args
    m = metrics(simulate(scn, EllipsoidQP(des, kappa=kap)), des["P"])
    return dict(kind="kappa", kappa=kap, scn=scn,
                **{k: float(m[k]) for k in ["max_qv", "max_V", "mean_dev", "tv_u", "rmse_pos"]})

def run_rate(args):
    h, which, scn = args
    f = Blend(des) if which == "blend" else EllipsoidQP(des, kappa=20.0)
    m = metrics(simulate(scn, f, h=h), des["P"])
    return dict(kind="rate", h=h, filt=which, scn=scn,
                **{k: float(m[k]) for k in ["max_qv", "max_V", "tv_u", "rmse_pos"]})

def run_design(args):
    what, val = args
    kw = dict(J=J, umax=TMAX, dmax=DMAX, qbar=QBAR, wmax=WMAX)
    kw[what] = val
    pr = Problem(kw["J"], kw["umax"], kw["dmax"], kw["qbar"], kw["wmax"], gyro=True)
    best, _ = pr.solve()
    if best is None:
        return dict(kind="design", what=what, val=val, feasible=False)
    Q = best["Q"]
    return dict(kind="design", what=what, val=val, feasible=True, logdetQ=float(best["logdetQ"]),
                lam=float(best["alpha"]),
                qv_reach=float(np.sqrt(np.linalg.eigvalsh(Q[:3, :3]).max())),
                w_reach=float(np.sqrt(np.linalg.eigvalsh(Q[3:, 3:]).max())),
                K_norm=float(np.linalg.norm(best["K"], 2)))

if __name__ == "__main__":
    import os
    jobs_mix = [("mix", a, b, sh, sc) for a in [0.05, 0.1, 0.3, 0.5, 0.7] for b in [0.8, 0.9, 0.95, 1.0]
                for sh in ["ramp", "smooth"] for sc in [2, 3] if a < b]
    jobs_kap = [("kappa", k, sc) for k in [0.148, 0.5, 1, 2, 5, 10, 20, 50, 100, 300, 1000] for sc in [1, 2, 3]]
    jobs_rate = [("rate", h, w, sc) for h in [0.01, 0.005, 0.002, 0.001] for w in ["blend", "qp"] for sc in [2, 3]]
    disp = {"mix": lambda j: run_mix(j[1:]), "kappa": lambda j: run_kappa(j[1:]), "rate": lambda j: run_rate(j[1:])}

    def run_job(j):
        return disp[j[0]](j)

    jobs = jobs_mix + jobs_kap + jobs_rate
    done = [json.loads(l) for l in open("results/sens_partial.jsonl")] if os.path.exists("results/sens_partial.jsonl") else []
    todo = jobs[len(done):]
    print("todo", len(todo), "of", len(jobs), flush=True)
    with Pool(2) as pool, open("results/sens_partial.jsonl", "a") as fh:
        for r in pool.imap(run_job, todo):
            fh.write(json.dumps(r) + "\n"); fh.flush(); done.append(r)
    r4 = [x for x in json.load(open("results/sensitivity_OLD_design_rows.json")) if x["kind"] == "design"]
    json.dump(done + r4, open("results/sensitivity.json", "w"), indent=0)
    print("done", len(done) + len(r4))
