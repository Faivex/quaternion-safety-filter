"""
Small dense MAXDET / SDP solver (barrier method, Boyd & Vandenberghe Ch. 11;
Vandenberghe, Boyd & Wu, SIAM J. Matrix Anal. Appl. 1998).

    maximize    c^T x + w * log det G(x)
    subject to  F_i(x) = F_i0 + sum_k x_k F_ik  >= 0   (i = 1..L)

Every F_i and G are affine symmetric-matrix functions of x in R^N.
Used here for ellipsoidal RCI synthesis (N ~ 40, LMIs of size <= 15),
because cvxpy/MOSEK are not available in this environment.  The MATLAB
CVX/MOSEK script in ../matlab/ solves the identical problem for cross-check.
"""
import numpy as np


class Affine:
    """Symmetric affine matrix map x -> F0 + sum_k x_k Fk, built by probing."""

    def __init__(self, fun, N):
        self.F0 = np.asarray(fun(np.zeros(N)), dtype=float)
        self.F0 = 0.5 * (self.F0 + self.F0.T)
        Fk = []
        for k in range(N):
            e = np.zeros(N)
            e[k] = 1.0
            M = np.asarray(fun(e), dtype=float) - self.F0
            Fk.append(0.5 * (M + M.T))
        self.Fk = np.array(Fk)  # (N, n, n)
        self.n = self.F0.shape[0]

    def __call__(self, x):
        return self.F0 + np.tensordot(x, self.Fk, axes=1)


def _chol(M):
    try:
        return np.linalg.cholesky(M)
    except np.linalg.LinAlgError:
        return None


def _barrier_terms(A, x, weight):
    """value, gradient, Hessian of  -weight * log det A(x)."""
    M = A(x)
    L = _chol(M)
    if L is None:
        return None
    val = -2.0 * weight * np.sum(np.log(np.diag(L)))
    Li = np.linalg.inv(L)
    G = np.einsum("ij,kjl,ml->kim", Li, A.Fk, Li)  # L^-1 Fk L^-T
    g = -weight * np.einsum("kii->k", G)
    Gf = G.reshape(G.shape[0], -1)
    H = weight * (Gf @ Gf.T)
    return val, g, H


def _feasible(x, lmis):
    return all(_chol(A(x)) is not None for A in lmis)


def barrier_solve(c, G, lmis, x0, w=1.0, tol=1e-8, mu=20.0, t0=1.0,
                  max_newton=200, verbose=False):
    """Maximize c'x + w logdet G(x) s.t. lmis >= 0, from strictly feasible x0."""
    x = x0.copy()
    if not _feasible(x, lmis + ([G] if G is not None else [])):
        raise ValueError("x0 not strictly feasible")
    m = sum(A.n for A in lmis)
    t = t0
    N = len(x)
    while True:
        for it in range(max_newton):
            # objective: t*(-c'x - w logdet G) - sum logdet F_i
            f = -t * (c @ x)
            g = -t * c.copy()
            H = np.zeros((N, N))
            if G is not None:
                v, gg, HH = _barrier_terms(G, x, t * w)
                f += v; g += gg; H += HH
            for A in lmis:
                v, gg, HH = _barrier_terms(A, x, 1.0)
                f += v; g += gg; H += HH
            H += 1e-12 * np.trace(H) / N * np.eye(N)
            dx = -np.linalg.solve(H, g)
            lam2 = -(g @ dx)
            if lam2 / 2.0 < 1e-10:
                break
            s = 1.0
            allm = lmis + ([G] if G is not None else [])
            while True:
                xn = x + s * dx
                if _feasible(xn, allm):
                    fn = -t * (c @ xn)
                    if G is not None:
                        fn += _barrier_terms(G, xn, t * w)[0]
                    for A in lmis:
                        fn += _barrier_terms(A, xn, 1.0)[0]
                    if fn <= f + 0.25 * s * (g @ dx):
                        break
                s *= 0.5
                if s < 1e-14:
                    break
            x = xn
        if verbose:
            print(f"  t={t:.1e}  gap<= {m / t:.2e}")
        if m / t < tol:
            return x
        t *= mu


def find_feasible(lmis, x0, margin=1e-9):
    """Phase I: minimize s s.t. F_i(x) + s I >= 0.  Returns x or None."""
    N = len(x0)
    s0 = max(0.0, max(-np.linalg.eigvalsh(A(x0)).min() for A in lmis)) + 1.0
    aug = []
    for A in lmis:
        def f(z, A=A):
            return A(z[:N]) + z[N] * np.eye(A.n) if z[N] != 0 or True else None
        aug.append(Affine(lambda z, A=A: A(z[:N]) + z[N] * np.eye(A.n), N + 1))
    # keep s bounded below so the problem is bounded
    aug.append(Affine(lambda z: np.array([[z[N] + 1.0]]), N + 1))
    c = np.zeros(N + 1); c[N] = -1.0          # maximize -s
    z0 = np.concatenate([x0, [s0]])
    xz = z0.copy()
    m = sum(A.n for A in aug)
    t = 1.0
    for _ in range(40):
        xz = barrier_solve(c, None, aug, xz, tol=m / (t * 20) , t0=t)
        t *= 20
        if xz[N] < -margin:
            return xz[:N]
        if m / t < 1e-10:
            break
    return None
