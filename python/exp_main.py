"""Main comparison (Figs. 3-5, Tables 3-4) + disturbance-free run (R4-3 (i))
+ mismatched force gust (R6-1) + long-horizon convergence check."""
import numpy as np, json, pickle
from multiprocessing import Pool
from sim import *
des = dict(np.load("design_gyro.npz"))
KAPPA = 20.0
def methods():
    return {
        "nominal": (Filter(), None),
        "dob": (Filter(), "dob"),
        "hocbf_def": (HOCBF(k0=20, k1=5, kw=5, p=1e2), None),
        "hocbf_tuned": (HOCBF(k0=10, k1=1, kw=5, p=1e2), None),
        "blend": (Blend(des), None),
        "qp": (EllipsoidQP(des, kappa=KAPPA), None),
        "dob_blend": (Blend(des), "dob"),
    }
def run(args):
    scn, mname, don, gust, T = args[:5]
    outer = args[5] if len(args) > 5 else "pd"
    f, nom = methods()[mname]
    gf = None
    if gust:   # 0.1 N lateral gust (~37% of weight) between 2 s and 4 s, x-y plane
        gf = lambda t: np.array([0.07, -0.07, 0.0]) if 2.0 <= t <= 4.0 else np.zeros(3)
    lg = simulate(scn, f, dist_on=don, dob=(DOBController() if nom == "dob" else None), force_gust=gf, T=T, outer=outer)
    m = metrics(lg, des["P"])
    m = {k: (None if v is None else float(v)) for k, v in m.items()}
    return tuple(args), m, lg
if __name__ == "__main__":
    jobs = [(s, mn, d, False, None) for s in [1, 2, 3] for mn in methods() for d in [True, False]]
    jobs += [(s, mn, True, True, None) for s in [1, 3] for mn in ["nominal", "hocbf_tuned", "blend", "qp"]]
    jobs += [(2, mn, True, False, 40.0) for mn in ["nominal", "blend", "qp", "hocbf_tuned", "dob"]]
    with Pool(2) as pool:
        out = pool.map(run, jobs, chunksize=1)
    json.dump([dict(key=list(k), m=m) for k, m, _ in out], open("results/main.json", "w"), indent=0)
    pickle.dump({k: lg for k, _, lg in out if k[3] is False and k[4] is None and k[2] is True and len(k) == 5},
                open("results/main_logs.pkl", "wb"))
    pickle.dump({k: lg for k, _, lg in out if k[3] is True or k[2] is False or k[4] is not None or len(k) > 5},
                open("results/extra_logs.pkl", "wb"))
    print("done")
