"""R5-2 / R2-7: conservatism of the sector-bound synthesis over the design space.
Formulations (all with the same input/state constraints and d_max):
  proposed : Theorem 3 (quaternion + gyroscopic sector bounds), 1-D search in lambda
  nogyro   : sector bound on phi only (original submission; gyro NOT certified)
  linear   : both nonlinearities as state-independent norm-bounded terms (Remark 4)
  ideal    : phi = g = 0 (nonlinearity-free reference, not a certificate)
Coverage is normalised by the volume of the true constraint set, the product of
two 3-balls ||q_v|| <= qbar, ||w|| <= wmax (R2-7)."""
import numpy as np, json, itertools
from multiprocessing import Pool
from synthesis import Problem, LinearizedProblem
from design import J, TMAX, DMAX
TH = [10, 20, 30, 40, 50, 60]; OM = [1, 2, 4, 6, 8, 10]

class Ideal(Problem):
    def __init__(self, *a, **k):
        super().__init__(*a, gyro=False, **k); self.gam = 0.0

def job(args):
    th, om, kind = args
    qbar = np.sin(np.deg2rad(th) / 2)
    if kind == "proposed":
        pr = Problem(J, TMAX, DMAX, qbar, om, gyro=True)
    elif kind == "nogyro":
        pr = Problem(J, TMAX, DMAX, qbar, om, gyro=False)
    elif kind == "linear":
        pr = LinearizedProblem(J, TMAX, DMAX, qbar, om, gyro=True)
        best, _ = pr.solve(alphas=np.logspace(-3, 2, 11), nus=np.logspace(-3, 2, 11))
    else:
        pr = Ideal(J, TMAX, DMAX, qbar, om)
    if kind != "linear":
        best, _ = pr.solve()
    if best is None:
        return dict(th=th, om=om, kind=kind, feasible=False)
    ball = (4 / 3 * np.pi) ** 2 * qbar ** 3 * om ** 3
    vol = np.pi ** 3 / 6 * np.exp(0.5 * best["logdetQ"])      # unit 6-ball volume = pi^3/6
    return dict(th=th, om=om, kind=kind, feasible=True, logdetQ=float(best["logdetQ"]),
                coverage=float(vol / ball), lam=float(best["alpha"]))

if __name__ == "__main__":
    jobs = [(t, o, k) for t in TH for o in OM for k in ["proposed", "nogyro", "linear", "ideal"]]
    import os
    done = []
    if os.path.exists("results/conservatism_partial.jsonl"):
        done = [json.loads(l) for l in open("results/conservatism_partial.jsonl")]
    have = {(d["th"], d["om"], d["kind"]) for d in done}
    jobs = [j for j in jobs if j not in have]
    with Pool(2) as pool, open("results/conservatism_partial.jsonl", "a") as fh:
        for res in pool.imap_unordered(job, jobs):
            fh.write(json.dumps(res) + "\n"); fh.flush(); done.append(res)
    json.dump(done, open("results/conservatism.json", "w"), indent=0)
    print("done")
