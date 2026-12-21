"""
Closed-loop simulation of the hierarchical quadrotor controller with the
inner-loop safety filters compared in the revised manuscript.

Plant (NED, z down), integrated with quaternion kinematics (singularity free):
    p' = v
    v' = g e3 - (F/m) R(q) e3 + f_d/m          (F = m g, altitude open loop)
    q' = 1/2 q (x) [0; w]
    w' = J^{-1}(-w x Jw + tau + d)
Control: 500 Hz zero-order hold, RK4 integration.
Applied torque = output of the filter, which always satisfies |tau_i|<=tau_max
(no separate gyroscopic compensation anywhere).
"""
import numpy as np
from synthesis import A as A_red, B_phi, B_g

G0, MASS = 9.81, 0.028
J = np.diag([16.6e-6, 16.6e-6, 29.3e-6])
Ji = np.linalg.inv(J)
TMAX, DMAX = 1e-4, 1e-5
QBAR, WMAX = np.sin(np.deg2rad(60) / 2), 5.0
E3 = np.array([0.0, 0.0, 1.0])

# nominal controller gains (Table 1)
KP_POS, KD_POS = 0.2, 0.2
VMAX_OUT, KP_OUT, KV_OUT = 6.0, 0.5, 0.4
ANG_SAT = np.deg2rad(60)
KP_ATT = np.array([-1e-3, -1e-3, -3e-4])
KD_ATT = np.array([2e-4, 2e-4, 1e-4])


# ---------------------------------------------------------------- helpers
def quat_mul(a, b):
    a0, av = a[0], a[1:]
    b0, bv = b[0], b[1:]
    return np.concatenate([[a0 * b0 - av @ bv], a0 * bv + b0 * av + np.cross(av, bv)])


def rotm(q):
    q0, q1, q2, q3 = q
    return np.array([
        [1 - 2 * (q2 * q2 + q3 * q3), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
        [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 * q1 + q3 * q3), 2 * (q2 * q3 - q0 * q1)],
        [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 * q1 + q2 * q2)]])


def quat2eul(q):
    q0, q1, q2, q3 = q
    phi = np.arctan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 * q1 + q2 * q2))
    th = np.arcsin(np.clip(2 * (q0 * q2 - q3 * q1), -1, 1))
    psi = np.arctan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2 * q2 + q3 * q3))
    return np.array([phi, th, psi])


def red_state(x):
    """z = [q_v; w] with the q0 >= 0 hemisphere representative."""
    q = x[6:10]
    if q[0] < 0:
        q = -q
    return np.concatenate([q[1:], x[10:13]])


def dyn(x, tau, d, fd):
    v, q, w = x[3:6], x[6:10], x[10:13]
    R = rotm(q)
    F_over_m = G0 / max(R[2, 2], 0.5)
    vdot = G0 * E3 - F_over_m * (R @ E3) + fd / MASS
    qdot = 0.5 * quat_mul(q, np.concatenate([[0.0], w]))
    wdot = Ji @ (-np.cross(w, J @ w) + tau + d)
    return np.concatenate([v, vdot, qdot, wdot])


def rk4(x, tau, d, fd, h):
    k1 = dyn(x, tau, d, fd)
    k2 = dyn(x + h / 2 * k1, tau, d, fd)
    k3 = dyn(x + h / 2 * k2, tau, d, fd)
    k4 = dyn(x + h * k3, tau, d, fd)
    xn = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    xn[6:10] /= np.linalg.norm(xn[6:10])
    return xn


# ---------------------------------------------------------------- nominal controller
def outer_loop_vsat(x, pd, vmax=VMAX_OUT, kp=KP_OUT, kv=KV_OUT, vff=None):
    vd = kp * (pd - x[:2]) + (np.zeros(2) if vff is None else vff)
    nv = np.linalg.norm(vd)
    if nv > vmax:
        vd *= vmax / nv
    return np.clip(np.array([kv * (vd[1] - x[4]), -kv * (vd[0] - x[3]), 0.0]), -ANG_SAT, ANG_SAT)


def outer_loop(x, pd):
    ex, ey = pd[0] - x[0], pd[1] - x[1]
    th_d = -KP_POS * ex + KD_POS * x[3]     # v_x' ~ -g theta
    ph_d = KP_POS * ey - KD_POS * x[4]      # v_y' ~ +g phi
    return np.clip(np.array([ph_d, th_d, 0.0]), -ANG_SAT, ANG_SAT)


def inner_pd(x, eta_d):
    eta = quat2eul(x[6:10])
    e = eta - eta_d
    e[2] = (e[2] + np.pi) % (2 * np.pi) - np.pi
    u = KP_ATT * e - KD_ATT * x[10:13]
    return np.clip(u, -TMAX, TMAX)


# ---------------------------------------------------------------- small QP helpers
def proj_box_halfspace(u0, a, b, lo, hi):
    """argmin ||u-u0|| s.t. a'u <= b, lo<=u<=hi  (exact, via monotone multiplier)."""
    u = np.clip(u0, lo, hi)
    if a @ u <= b:
        return u, True
    lam_hi = 1.0
    while a @ np.clip(u0 - lam_hi * a, lo, hi) > b:
        lam_hi *= 2
        if lam_hi > 1e30:
            return np.clip(u0 - lam_hi * a, lo, hi), False
    lam_lo = 0.0
    for _ in range(80):
        lm = 0.5 * (lam_lo + lam_hi)
        if a @ np.clip(u0 - lm * a, lo, hi) > b:
            lam_lo = lm
        else:
            lam_hi = lm
    return np.clip(u0 - lam_hi * a, lo, hi), True


def slack_qp(u0, As, bs, p, lo, hi, iters=60):
    """min 1/2||u-u0||^2 + sum_j p/2 xi_j^2  s.t. As_j u - xi_j <= bs_j, xi>=0, box.
    Dual coordinate ascent; each coordinate solved exactly by bisection."""
    k = len(bs)
    lam = np.zeros(k)
    for _ in range(iters):
        lam_old = lam.copy()
        for j in range(k):
            others = sum(lam[i] * As[i] for i in range(k) if i != j)
            base = u0 - others
            r = lambda l: As[j] @ np.clip(base - l * As[j], lo, hi) - l / p - bs[j]
            if r(0.0) <= 0:
                lam[j] = 0.0
                continue
            hi_l = 1.0
            while r(hi_l) > 0:
                hi_l *= 2
            lo_l = 0.0
            for _ in range(60):
                mid = 0.5 * (lo_l + hi_l)
                if r(mid) > 0:
                    lo_l = mid
                else:
                    hi_l = mid
            lam[j] = hi_l
        if np.max(np.abs(lam - lam_old)) <= 1e-10 * (1 + np.max(lam)):
            break
    u = np.clip(u0 - lam @ np.array(As), lo, hi)
    xi = lam / p
    return u, xi


# ---------------------------------------------------------------- safety filters
class Filter:
    name = "none"

    def __call__(self, z, u_nom):
        return u_nom, {}


class Blend(Filter):
    """Proposed mixing law (eq. 22-23)."""
    name = "blend"

    def __init__(self, des, hmin=0.1, hmax=0.9, shape="ramp"):
        self.P, self.K = des["P"], des["K"]
        self.hmin, self.hmax, self.shape = hmin, hmax, shape

    def mix(self, V):
        s = np.clip((V - self.hmin) / (self.hmax - self.hmin), 0, 1)
        if self.shape == "smooth":        # C^1 smoothstep
            s = s * s * (3 - 2 * s)
        return s

    def __call__(self, z, u_nom):
        V = z @ self.P @ z
        a = self.mix(V)
        ub = np.clip(self.K @ z, -TMAX, TMAX)   # clip inactive on E(P) by construction
        return (1 - a) * u_nom + a * ub, dict(V=V, a=a)


class EllipsoidQP(Filter):
    """Minimal-intervention variant: robust CBF built from the synthesized
    ellipsoid; feasible on E(P) by construction (u = Kz is always admissible)."""
    name = "qp"

    def __init__(self, des, kappa=None):
        self.P, self.K = des["P"], des["K"]
        self.gam, self.gam_g = float(des["gam"]), float(des["gam_g"])
        self.kappa = float(des["alpha"]) if kappa is None else kappa
        self.B = np.vstack([np.zeros((3, 3)), Ji])
        self.E = np.vstack([np.zeros((3, 3)), DMAX * Ji])

    def __call__(self, z, u_nom):
        P = self.P
        Pz = P @ z
        V = z @ Pz
        wn = np.linalg.norm(z[3:])
        rho = 2 * self.gam * wn * np.linalg.norm(B_phi.T @ Pz) \
            + 2 * self.gam_g * wn * np.linalg.norm(B_g.T @ Pz) \
            + 2 * np.linalg.norm(self.E.T @ Pz)
        a = 2 * self.B.T @ Pz                       # a'u
        b = self.kappa * (1 - V) - 2 * Pz @ (A_red @ z) - rho
        u, ok = proj_box_halfspace(u_nom, a, b, -TMAX, TMAX)
        return u, dict(V=V, feasible=ok, active=float(np.linalg.norm(u - u_nom) > 1e-12))


class HOCBF(Filter):
    """HOCBF baseline.  robust=True: worst-case disturbance margin, angular-rate
    barrier, gyroscopic term in the drift (fair comparison).  robust=False:
    attitude barrier only, disturbance-free model (original baseline)."""
    name = "hocbf"

    def __init__(self, k0=20.0, k1=5.0, kw=5.0, p=1e2, robust=True):
        self.k0, self.k1, self.kw, self.p, self.robust = k0, k1, kw, p, robust

    def __call__(self, z, u_nom):
        qv, w = z[:3], z[3:]
        q0 = np.sqrt(max(1 - qv @ qv, 0.0))
        gyro = -np.cross(w, J @ w)                    # torque-level drift
        h0 = QBAR ** 2 - qv @ qv
        h0d = -q0 * (qv @ w)
        h1 = h0d + self.k0 * h0
        drift = 0.5 * (qv @ w) ** 2 - 0.5 * q0 ** 2 * (w @ w) - q0 * qv @ Ji @ gyro
        Lg = -q0 * (qv @ Ji)                          # 1x3
        dm1 = DMAX * np.linalg.norm(Lg) if self.robust else 0.0
        # constraint:  Lg u + drift + k0 h0d + k1 h1 - dm1 + xi >= 0
        # in scaled input ut = u/TMAX :  -(Lg*TMAX) ut - xi <= drift + k0 h0d + k1 h1 - dm1
        As = [-(Lg * TMAX)]
        bs = [drift + self.k0 * h0d + self.k1 * h1 - dm1]
        hw = None
        if self.robust:
            hw = WMAX ** 2 - w @ w
            Lgw = -2 * (w @ Ji)
            driftw = -2 * w @ Ji @ gyro
            dm2 = DMAX * np.linalg.norm(Lgw)
            As.append(-(Lgw * TMAX))
            bs.append(driftw + self.kw * hw - dm2)
        # normalise each constraint row so the slack penalty is scale free
        sc = [max(np.linalg.norm(a), 1e-12) for a in As]
        As = [a / s for a, s in zip(As, sc)]
        bs = [b / s for b, s in zip(bs, sc)]
        ut, xi = slack_qp(u_nom / TMAX, As, bs, self.p, -1.0, 1.0)
        return ut * TMAX, dict(h0=h0, xi=float(np.max(xi)), slack=float(np.max(xi) > 1e-6))


class DOBController:
    """Representative robust anti-windup inner loop (R6-3): Euler PD +
    gyroscopic cancellation + nonlinear disturbance observer (Chen 2000);
    the observer is driven by the saturated (applied) torque (conditioning /
    anti-windup)."""
    name = "dob"

    def __init__(self, L=50.0):
        self.L = L
        self.zeta = None

    def __call__(self, x, eta_d, h):
        w = x[10:13]
        if self.zeta is None:
            self.zeta = -self.L * (J @ w)
        dhat = self.zeta + self.L * (J @ w)
        eta = quat2eul(x[6:10])
        e = eta - eta_d
        e[2] = (e[2] + np.pi) % (2 * np.pi) - np.pi
        u = KP_ATT * e - KD_ATT * w + np.cross(w, J @ w) - dhat
        u = np.clip(u, -TMAX, TMAX)
        # observer update with applied torque
        self.zeta = self.zeta + h * (-self.L * self.zeta
                                     - self.L * (-np.cross(w, J @ w) + u + self.L * (J @ w)))
        return u, dhat


# ---------------------------------------------------------------- scenarios
CIRC_R, CIRC_W = 5.0, 1.0


def ref_vel(scn, t):
    if scn == 3:
        return CIRC_R * CIRC_W * np.array([-np.sin(CIRC_W * t), np.cos(CIRC_W * t)])
    return np.zeros(2)


def reference(scn, t):
    if scn == 1:
        return np.array([2.0, 1.0])
    if scn == 2:
        return np.array([25.0, 15.0])
    return CIRC_R * np.array([np.cos(CIRC_W * t), np.sin(CIRC_W * t)])


T_END = {1: 8.0, 2: 20.0, 3: 15.0}


def dist(t, on=True, scale=1.0):
    if not on:
        return np.zeros(3)
    return scale * DMAX * np.array([np.sin(2 * t), np.cos(2 * t), 0.0])


def simulate(scn, flt, dist_on=True, h=0.002, x0=None, T=None, dob=None,
             force_gust=None, dist_fun=None, record=True, outer="vsat", ogains=None):
    T = T_END[scn] if T is None else T
    nstep = int(round(T / h))
    x = np.zeros(13); x[6] = 1.0
    if x0 is not None:
        x = x0.copy()
    log = {k: [] for k in ["t", "x", "u", "unom", "z", "V", "a", "xi", "pd"]}
    for k in range(nstep):
        t = k * h
        pd = reference(scn, t)
        if outer == "pd_legacy":
            eta_d = outer_loop(x, pd)
        else:
            vff = ref_vel(scn, t)
            eta_d = outer_loop_vsat(x, pd, vff=vff, **(ogains or {}))
        if dob is not None:
            u_nom, _ = dob(x, eta_d, h)
        else:
            u_nom = inner_pd(x, eta_d)
        z = red_state(x)
        u, info = flt(z, u_nom)
        u = np.clip(u, -TMAX, TMAX)            # actuator (never active for filters)
        d = dist_fun(t) if dist_fun is not None else dist(t, dist_on)
        fd = np.zeros(3) if force_gust is None else force_gust(t)
        if record:
            log["t"].append(t); log["x"].append(x.copy()); log["u"].append(u.copy())
            log["unom"].append(u_nom.copy()); log["z"].append(z); log["pd"].append(pd)
            log["V"].append(info.get("V", np.nan)); log["a"].append(info.get("a", np.nan))
            log["xi"].append(info.get("xi", np.nan))
        x = rk4(x, u, d, fd, h)
    for k in log:
        log[k] = np.array(log[k])
    return log


def metrics(log, P=None):
    z = log["z"]
    qn = np.linalg.norm(z[:, :3], axis=1)
    wn = np.linalg.norm(z[:, 3:], axis=1)
    viol = np.where(qn > QBAR + 1e-9)[0]
    wviol = np.where(wn > WMAX + 1e-9)[0]
    out = dict(
        max_qv=qn.max(), max_rot_deg=np.rad2deg(2 * np.arcsin(min(qn.max(), 1.0))),
        max_w=wn.max(), max_tau=np.abs(log["u"]).max(),
        t_viol=(log["t"][viol[0]] if len(viol) else None),
        t_wviol=(log["t"][wviol[0]] if len(wviol) else None),
        frac_viol=len(viol) / len(qn),
        mean_dev=np.mean(np.linalg.norm(log["u"] - log["unom"], axis=1)) / TMAX,
        tv_u=np.sum(np.abs(np.diff(log["u"], axis=0))) / TMAX / log["t"][-1],
        rmse_pos=np.sqrt(np.mean(np.sum((log["x"][:, :2] - log["pd"]) ** 2, axis=1))),
        final_err=np.linalg.norm(log["x"][-1, :2] - log["pd"][-1]),
    )
    if P is not None:
        V = np.einsum("ij,jk,ik->i", z, P, z)
        out["max_V"] = V.max()
        out["V0"] = V[0]
    xi = log["xi"]
    if np.any(np.isfinite(xi)):
        out["slack_frac"] = np.mean(xi[np.isfinite(xi)] > 1e-6)
    a = log["a"]
    if np.any(np.isfinite(a)):
        out["frac_active"] = np.mean(a[np.isfinite(a)] > 0)
    return out
