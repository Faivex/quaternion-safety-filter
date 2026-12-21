"""
Ellipsoidal RCI synthesis for the reduced quaternion attitude model

    z = [q_v; w],  z' = A z + B u + B_phi phi(z) + B_g g(w) + E_bar d_bar,

phi : quaternion kinematic nonlinearity,  ||phi|| <= gamma   ||w||  (Lemma 2)
g   : gyroscopic term -J^{-1}(w x Jw),    ||g||   <= gamma_g ||w||  (Lemma 3)
Both bounds hold on E(P) because E(P) is contained in the state box
||q_v|| <= qbar, ||w|| <= wmax (output constraints).

For a fixed decay rate alpha > 0 the synthesis is ONE convex MAXDET problem in
(Q, Y, mu_phi, mu_g) (mu = 1/tau are the reciprocal S-procedure multipliers);
alpha is found by a 1-D search.
"""
import numpy as np
from maxdet import Affine, barrier_solve, find_feasible

n, m = 6, 3
I3, Z3 = np.eye(3), np.zeros((3, 3))
A = np.block([[Z3, 0.5 * I3], [Z3, Z3]])
B_phi = np.vstack([I3, Z3])
B_g = np.vstack([Z3, I3])
E_s = np.hstack([Z3, I3])
C1 = np.hstack([I3, Z3])
C2 = np.hstack([Z3, I3])


def gamma_quat(qbar):
    """Lemma 2: exact (tight) sector gain of the quaternion kinematic term."""
    return np.sqrt(0.5 * (1.0 - np.sqrt(1.0 - qbar ** 2)))


def gamma_gyro(J, wmax):
    """Lemma 3: ||J^{-1}(w x Jw)|| <= (l_max - l_min)/(2 l_min) * wmax * ||w||."""
    lam = np.linalg.eigvalsh(J)
    return (lam[-1] - lam[0]) / (2.0 * lam[0]) * wmax


class Problem:
    def __init__(self, J, umax, dmax, qbar, wmax, gyro=True):
        self.J, self.umax, self.dmax = J, umax, dmax
        self.qbar, self.wmax, self.gyro = qbar, wmax, gyro
        Ji = np.linalg.inv(J)
        self.B = np.vstack([Z3, Ji])
        self.Bs = self.B * umax            # scaled input  u = umax * u_tilde
        self.E = np.vstack([Z3, dmax * Ji])
        self.gam = gamma_quat(qbar)
        self.gam_g = gamma_gyro(J, wmax) if gyro else 0.0
        self.N = 21 + 18 + 2

    # ---- decision vector x = [vech(Q) (21), vec(Yt) (18), mu_phi, mu_g] ----
    def unpack(self, x):
        Q = np.zeros((n, n))
        iu = np.triu_indices(n)
        Q[iu] = x[:21]
        Q = Q + Q.T - np.diag(np.diag(Q))
        Yt = x[21:39].reshape(m, n)
        return Q, Yt, x[39], x[40]

    def pack(self, Q, Yt, mu1, mu2):
        return np.concatenate([Q[np.triu_indices(n)], Yt.ravel(), [mu1, mu2]])

    def lmis(self, alpha):
        P = self
        out = []

        def inv_lmi(x):   # -M >= 0
            Q, Yt, mu1, mu2 = P.unpack(x)
            Psi = A @ Q + Q @ A.T + P.Bs @ Yt + Yt.T @ P.Bs.T + alpha * Q \
                + mu1 * B_phi @ B_phi.T
            blocks = [[None, P.E, P.gam * Q @ E_s.T]]
            if P.gyro:
                Psi = Psi + mu2 * B_g @ B_g.T
            M = np.block([
                [Psi, P.E, P.gam * Q @ E_s.T] + ([P.gam_g * Q @ E_s.T] if P.gyro else []),
                [P.E.T, -alpha * I3, Z3] + ([Z3] if P.gyro else []),
                [P.gam * E_s @ Q, Z3, -mu1 * I3] + ([Z3] if P.gyro else []),
            ] + ([[P.gam_g * E_s @ Q, Z3, Z3, -mu2 * I3]] if P.gyro else []))
            return -M
        out.append(Affine(inv_lmi, self.N))
        for i in range(m):   # |k_i z| <= umax on E(P)  <=>  [1 yt_i; yt_i' Q] >= 0
            out.append(Affine(lambda x, i=i: np.block(
                [[np.ones((1, 1)), P.unpack(x)[1][i:i + 1, :]],
                 [P.unpack(x)[1][i:i + 1, :].T, P.unpack(x)[0]]]), self.N))
        # ||q_v|| <= qbar, ||w|| <= wmax on E(P)
        out.append(Affine(lambda x: P.qbar ** 2 * I3 - C1 @ P.unpack(x)[0] @ C1.T, self.N))
        out.append(Affine(lambda x: P.wmax ** 2 * I3 - C2 @ P.unpack(x)[0] @ C2.T, self.N))
        if not self.gyro:   # pin mu_g (unused) to keep problem bounded
            out.append(Affine(lambda x: np.array([[1.0 - x[40]]]), self.N))
            out.append(Affine(lambda x: np.array([[x[40]]]), self.N))
        return out

    def solve_alpha(self, alpha, x0=None):
        lm = self.lmis(alpha)
        G = Affine(lambda x: self.unpack(x)[0], self.N)
        if x0 is None or not all(np.linalg.eigvalsh(F(x0)).min() > 0 for F in lm + [G]):
            x0 = self.pack(1e-3 * np.eye(n), np.zeros((m, n)), 1.0, 0.5)
            x0 = find_feasible(lm + [G], x0)
            if x0 is None:
                return None
        x = barrier_solve(np.zeros(self.N), G, lm, x0, tol=1e-7)
        Q, Yt, mu1, mu2 = self.unpack(x)
        return dict(alpha=alpha, x=x, Q=Q, P=np.linalg.inv(Q),
                    K=self.umax * Yt @ np.linalg.inv(Q),
                    logdetQ=np.linalg.slogdet(Q)[1],
                    tau_phi=1 / mu1, tau_g=(1 / mu2 if self.gyro else np.nan))

    def solve(self, alphas=None, refine=True, verbose=False):
        if alphas is None:
            alphas = np.logspace(-2, 2, 17)
        best, res_all = None, []
        for a in alphas:
            r = self.solve_alpha(a)
            res_all.append((a, None if r is None else r["logdetQ"]))
            if verbose:
                print(f"alpha={a:8.4f}  logdetQ={'infeas' if r is None else round(r['logdetQ'], 4)}")
            if r is not None and (best is None or r["logdetQ"] > best["logdetQ"]):
                best = r
        if best is None:
            return None, res_all
        if refine:   # golden-section in log(alpha) around the grid optimum
            la = np.log10(best["alpha"]); step = np.log10(alphas[1] / alphas[0])
            lo, hi = la - step, la + step
            gr = (np.sqrt(5) - 1) / 2
            f = lambda l: (lambda r: -np.inf if r is None else r["logdetQ"])(self.solve_alpha(10 ** l))
            c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
            fc, fd = f(c), f(d)
            for _ in range(12):
                if fc > fd:
                    hi, d, fd = d, c, fc; c = hi - gr * (hi - lo); fc = f(c)
                else:
                    lo, c, fc = c, d, fd; d = lo + gr * (hi - lo); fd = f(d)
            r = self.solve_alpha(10 ** ((lo + hi) / 2))
            if r is not None and r["logdetQ"] > best["logdetQ"]:
                best = r
        return best, res_all


def verify(prob, sol, n_samples=200000, seed=0):
    """Independent check: sample boundary points of E(P), evaluate the exact
    worst-case Lyapunov derivative with the TRUE nonlinearities, and the
    torque / state constraints."""
    rng = np.random.default_rng(seed)
    P, K, Q = sol["P"], sol["K"], sol["Q"]
    L = np.linalg.cholesky(Q)
    v = rng.standard_normal((n_samples, n)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    Z = v @ L.T                                  # z' P z = 1
    qv, w = Z[:, :3], Z[:, 3:]
    q0 = np.sqrt(1 - np.sum(qv ** 2, 1))
    phi = 0.5 * ((q0 - 1)[:, None] * w + np.cross(qv, w))
    Jw = w @ prob.J.T
    g = -np.cross(w, Jw) @ np.linalg.inv(prob.J).T
    f_nom = Z @ A.T + Z @ K.T @ prob.B.T + phi @ B_phi.T + (g @ B_g.T if prob.gyro else 0)
    PZ = Z @ P
    worst_d = np.linalg.norm(PZ @ prob.E, axis=1)   # max over ||d||<=1
    vdot = 2 * (np.sum(PZ * f_nom, 1) + worst_d)
    return dict(max_Vdot_on_boundary=vdot.max(),
                max_torque=np.abs(Z @ K.T).max(),
                max_qv=np.linalg.norm(qv, axis=1).max(),
                max_w=np.linalg.norm(w, axis=1).max())


class LinearizedProblem(Problem):
    """Norm-bounded (state-independent) treatment of BOTH nonlinearities
    (Remark 4 of the manuscript):  w = [phi; g],  ||w|| <= Delta,
    Delta^2 = (gamma wmax)^2 + (gamma_g wmax)^2.  Multipliers (lambda, nu)
    enter bilinearly with Q, so both are gridded (5 x 5 as in the original)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.Delta = np.hypot(self.gam * self.wmax, self.gam_g * self.wmax)
        self.Bw = np.hstack([B_phi, B_g]) if self.gyro else B_phi
        self.nu = 1.0

    def lmis(self, alpha):
        P, nu = self, self.nu
        k = self.Bw.shape[1]

        def inv_lmi(x):
            Q, Yt, _, _ = P.unpack(x)
            Psi = A @ Q + Q @ A.T + P.Bs @ Yt + Yt.T @ P.Bs.T + (alpha + nu) * Q
            M = np.block([[Psi, P.Bw, P.E],
                          [P.Bw.T, -(nu / P.Delta ** 2) * np.eye(k), np.zeros((k, 3))],
                          [P.E.T, np.zeros((3, k)), -alpha * I3]])
            return -M
        out = [Affine(inv_lmi, self.N)]
        for i in range(m):
            out.append(Affine(lambda x, i=i: np.block(
                [[np.ones((1, 1)), P.unpack(x)[1][i:i + 1, :]],
                 [P.unpack(x)[1][i:i + 1, :].T, P.unpack(x)[0]]]), self.N))
        out.append(Affine(lambda x: P.qbar ** 2 * I3 - C1 @ P.unpack(x)[0] @ C1.T, self.N))
        out.append(Affine(lambda x: P.wmax ** 2 * I3 - C2 @ P.unpack(x)[0] @ C2.T, self.N))
        # mu variables unused: pin them
        for j in (39, 40):
            out.append(Affine(lambda x, j=j: np.array([[1.0 - x[j]]]), self.N))
            out.append(Affine(lambda x, j=j: np.array([[x[j]]]), self.N))
        return out

    def solve(self, alphas=None, nus=None, **kw):
        alphas = np.logspace(-1, 2, 5) if alphas is None else alphas
        nus = np.logspace(-1, 2, 5) if nus is None else nus
        best = None
        for nu in nus:
            self.nu = nu
            for a in alphas:
                r = self.solve_alpha(a)
                if r is not None and (best is None or r["logdetQ"] > best["logdetQ"]):
                    best = dict(r, nu=nu)
        return best, None


def tolerated_dmax(prob, sol, n_samples=400000, seed=1):
    """Largest disturbance bound for which the synthesized (P, K) still satisfy
    the EXACT Nagumo condition on the boundary of E(P) (sampling estimate).
    Ratio to the design value quantifies the conservatism of sector bounds +
    S-procedure for this design."""
    rng = np.random.default_rng(seed)
    P, K, Q = sol["P"], sol["K"], sol["Q"]
    L = np.linalg.cholesky(Q)
    v = rng.standard_normal((n_samples, n)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    Z = v @ L.T
    qv, w = Z[:, :3], Z[:, 3:]
    q0 = np.sqrt(1 - np.sum(qv ** 2, 1))
    phi = 0.5 * ((q0 - 1)[:, None] * w + np.cross(qv, w))
    g = -np.cross(w, w @ prob.J.T) @ np.linalg.inv(prob.J).T
    f = Z @ A.T + Z @ K.T @ prob.B.T + phi @ B_phi.T + g @ B_g.T
    PZ = Z @ P
    drift = np.sum(PZ * f, 1)                     # < 0 needed margin
    E1 = np.vstack([Z3, np.linalg.inv(prob.J)])   # unit torque disturbance
    gain = np.linalg.norm(PZ @ E1, axis=1)
    return float(np.min(-drift / gain))
