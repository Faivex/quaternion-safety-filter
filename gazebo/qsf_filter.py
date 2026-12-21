"""
Standalone quaternion safety filter (numpy only) for use in a Gazebo /
Crazyswarm2 / ROS 2 attitude loop.  Loads the synthesized certificate from
design_gyro.json (produced by design.py; same numbers as Table 3 of the
revised manuscript).

Usage (inside the attitude-rate callback, 500 Hz):

    f = QuaternionSafetyFilter("design_gyro.json", mode="blend")   # or "qp"
    tau = f(q_wxyz, omega_body, tau_nominal)

Conventions: q = [q0, q1, q2, q3] (scalar first, body->world, Hamilton),
omega in rad/s in the body frame, torques in N m.  The quaternion is
sign-normalised (q0 >= 0) internally.  The returned torque already satisfies
|tau_i| <= tau_max; do NOT add gyroscopic compensation afterwards.
"""
import json
import numpy as np


class QuaternionSafetyFilter:
    def __init__(self, design_file, J=np.diag([16.6e-6, 16.6e-6, 29.3e-6]),
                 tau_max=1e-4, d_max=1e-5, mode="blend", h_min=0.1, h_max=0.9,
                 kappa=20.0):
        d = json.load(open(design_file))
        self.P = np.array(d["P"]); self.K = np.array(d["K"])
        self.gam, self.gam_g, self.lam = d["gam"], d["gam_g"], d["alpha"]
        self.tau_max, self.mode = tau_max, mode
        self.h_min, self.h_max = h_min, h_max
        self.kappa = max(kappa, self.lam)
        Ji = np.linalg.inv(J)
        Z = np.zeros((3, 3))
        self.A = np.block([[Z, 0.5 * np.eye(3)], [Z, Z]])
        self.B = np.vstack([Z, Ji])
        self.E = np.vstack([Z, d_max * Ji])
        self.last = {}

    def V(self, z):
        return float(z @ self.P @ z)

    def __call__(self, q, omega, tau_nom):
        q = np.asarray(q, float)
        if q[0] < 0:
            q = -q
        z = np.concatenate([q[1:], np.asarray(omega, float)])
        tau_nom = np.clip(np.asarray(tau_nom, float), -self.tau_max, self.tau_max)
        Pz = self.P @ z
        V = float(z @ Pz)
        if self.mode == "blend":
            s = np.clip((V - self.h_min) / (self.h_max - self.h_min), 0.0, 1.0)
            tau = (1 - s) * tau_nom + s * np.clip(self.K @ z, -self.tau_max, self.tau_max)
            self.last = dict(V=V, sigma=s, inside=V <= 1.0)
            return tau
        # minimally invasive QP:  min ||tau - tau_nom||  s.t.  a' tau <= b, box
        wn = np.linalg.norm(z[3:])
        rho = 2 * self.gam * wn * np.linalg.norm(Pz[:3]) \
            + 2 * self.gam_g * wn * np.linalg.norm(Pz[3:]) \
            + 2 * np.linalg.norm(self.E.T @ Pz)
        a = 2 * self.B.T @ Pz
        b = self.kappa * (1 - V) - 2 * Pz @ (self.A @ z) - rho
        lo, hi = -self.tau_max, self.tau_max
        tau = np.clip(tau_nom, lo, hi)
        if a @ tau > b:
            l_hi = 1.0
            while a @ np.clip(tau_nom - l_hi * a, lo, hi) > b and l_hi < 1e30:
                l_hi *= 2
            l_lo = 0.0
            for _ in range(60):
                m = 0.5 * (l_lo + l_hi)
                if a @ np.clip(tau_nom - m * a, lo, hi) > b:
                    l_lo = m
                else:
                    l_hi = m
            tau = np.clip(tau_nom - l_hi * a, lo, hi)
        self.last = dict(V=V, active=bool(np.any(tau != tau_nom)), inside=V <= 1.0)
        return tau


if __name__ == "__main__":
    f = QuaternionSafetyFilter("design_gyro.json", mode="qp")
    print(f([np.cos(0.4), np.sin(0.4), 0, 0], [1.0, 0, 0], [1e-4, 0, 0]), f.last)
