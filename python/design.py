"""Nominal design used in all simulations; saves matrices to design.npz."""
import numpy as np, json
from synthesis import Problem, verify
J = np.diag([16.6e-6, 16.6e-6, 29.3e-6])
TMAX, DMAX, THMAX, WMAX = 1e-4, 1e-5, np.deg2rad(60), 5.0
if __name__ == "__main__":
    out = {}
    for gyro in [True, False]:
        pr = Problem(J, TMAX, DMAX, np.sin(THMAX / 2), WMAX, gyro=gyro)
        best, grid = pr.solve()
        v = verify(pr, best, n_samples=500000)
        tag = "gyro" if gyro else "nogyro"
        np.savez(f"design_{tag}.npz", P=best["P"], Q=best["Q"], K=best["K"], alpha=best["alpha"],
                 tau_phi=best["tau_phi"], tau_g=best["tau_g"], gam=pr.gam, gam_g=pr.gam_g,
                 logdetQ=best["logdetQ"], grid=np.array([(a, np.nan if l is None else l) for a, l in grid]))
        out[tag] = dict(alpha=best["alpha"], tau_phi=best["tau_phi"], tau_g=best["tau_g"],
                        gam=pr.gam, gam_g=pr.gam_g, logdetQ=best["logdetQ"], **{k: float(x) for k, x in v.items()})
        print(tag, json.dumps(out[tag], indent=1))
    json.dump(out, open("design_summary.json", "w"), indent=1)
