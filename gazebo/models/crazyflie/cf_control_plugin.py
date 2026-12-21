"""
Gazebo Harmonic Python system plugin for Crazyflie control.

Runs the full control loop INSIDE the physics step (no ROS bridge needed).
Reads scenario/config/seed/t_end from env vars CF_SCENARIO, CF_CONFIG,
CF_SEED, CF_T_END.  Writes run_<scn>_<cfg>_<seed>.json to CF_RESULTS_DIR
(default /ws/results) on completion.

Control rate: 500 Hz sim-time (every 2 physics steps at 1ms step).
"""

import os
import sys
import json
import math
import time as _time
import signal
import numpy as np

# gz modules (available inside the Gazebo process)
import gz.sim8 as gz_sim
import gz.math7 as gz_math

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from qsf_filter import QuaternionSafetyFilter

# ───────────────────────── constants ─────────────────────────────
G0, MASS = 9.81, 0.028   # paper value
MASS_TOT = 0.028 + 4 * 7e-5  # actual SDF total (base + 4 rotors)
J = np.diag([16.6e-6, 16.6e-6, 29.3e-6])
Ji = np.linalg.inv(J)
TMAX, DMAX = 1e-4, 1e-5
QBAR = math.sin(math.radians(60) / 2)
WMAX = 5.0
ANG_SAT = math.radians(60)

VMAX_OUT, KP_OUT, KV_OUT = 6.0, 0.5, 0.4
KP_ATT = np.array([-1e-3, -1e-3, -3e-4])
KD_ATT = np.array([2e-4, 2e-4, 1e-4])

KT   = 5.19e-8
KM   = 8.3e-10
ARM  = 0.03253
OMEGA_MAX = 1700.0

_B = np.array([
    [KT,       KT,       KT,       KT      ],
    [-KT*ARM,  KT*ARM,   KT*ARM,  -KT*ARM  ],
    [-KT*ARM, -KT*ARM,   KT*ARM,   KT*ARM  ],
    [-KM,      KM,      -KM,       KM      ],
])
_Binv = np.linalg.pinv(_B)


def compute_rotor_speeds(F, tau):
    w2 = _Binv @ np.array([F, tau[0], tau[1], tau[2]])
    return np.sqrt(np.clip(w2, 0, OMEGA_MAX**2))


def rotm_from_quat(q):
    q0, q1, q2, q3 = q
    return np.array([
        [1-2*(q2**2+q3**2), 2*(q1*q2-q0*q3),   2*(q1*q3+q0*q2)],
        [2*(q1*q2+q0*q3),   1-2*(q1**2+q3**2), 2*(q2*q3-q0*q1)],
        [2*(q1*q3-q0*q2),   2*(q2*q3+q0*q1),   1-2*(q1**2+q2**2)]])


def quat2eul(q):
    q0, q1, q2, q3 = q
    phi = math.atan2(2*(q0*q1+q2*q3), 1-2*(q1**2+q2**2))
    th  = math.asin(max(-1.0, min(1.0, 2*(q0*q2-q3*q1))))
    psi = math.atan2(2*(q0*q3+q1*q2), 1-2*(q2**2+q3**2))
    return np.array([phi, th, psi])


def reference(scn, t):
    if scn == 2:
        return np.array([25.0, 15.0])
    return 5.0 * np.array([math.cos(t), math.sin(t)])


def ref_vel(scn, t):
    if scn == 3:
        return 5.0 * np.array([-math.sin(t), math.cos(t)])
    return np.zeros(2)


def disturbance(t):
    return DMAX * np.array([math.sin(2*t), math.cos(2*t), 0.0])


class CfControlPlugin:
    """Gazebo system plugin.  Required attribute: ``name``."""
    name = "CfControlPlugin"

    def __init__(self):
        # read config from env
        self._scn    = int(os.environ.get('CF_SCENARIO', '2'))
        self._cfg    = str(os.environ.get('CF_CONFIG',   'blend'))
        self._seed   = int(os.environ.get('CF_SEED',     '0'))
        _T_END_DEFAULTS = {2: 20.0, 3: 15.0}
        self._t_end  = float(os.environ.get('CF_T_END',
                             str(_T_END_DEFAULTS.get(int(os.environ.get('CF_SCENARIO', '2')), 20.0))))
        self._results_dir = str(os.environ.get('CF_RESULTS_DIR', '/ws/results'))
        dfile = os.path.join(_HERE, 'design_gyro.json')

        with open(dfile) as f:
            d = json.load(f)
        self._P_cert = np.array(d['P'])

        if self._cfg == 'blend':
            self._flt = QuaternionSafetyFilter(dfile, mode='blend',
                                               h_min=0.1, h_max=0.9)
        elif self._cfg == 'qp':
            self._flt = QuaternionSafetyFilter(dfile, mode='qp', kappa=20)
        else:
            self._flt = None

        self._k0 = float(os.environ.get('CF_K0', '10.0'))   # tuned baseline of the paper (kappa0=10, kappa1=1)
        self._k1 = float(os.environ.get('CF_K1', '1.0'))
        self._kw = float(os.environ.get('CF_KW', '5.0'))
        self._hp = float(os.environ.get('CF_P',  '1e4'))
        self._wind_gust = str(os.environ.get('CF_WIND_GUST', '0')) == '1'

        # log
        self._log = {k: [] for k in
                     ['t', 'x', 'u', 'unom', 'z', 'V', 'a', 'xi', 'pd']}
        self._rng = np.random.default_rng(self._seed)
        self._step_count = 0
        self._ctrl_step  = 0
        self._done       = False
        self._ctrl_period_steps = 2   # control every 2 physics steps = 2ms @ 1ms

        self._link            = None
        self._link_ready      = False
        # cached wrench (applied every physics step, updated at control rate)
        self._last_force  = gz_math.Vector3d(0, 0, MASS_TOT*G0)  # hover at startup
        self._last_torque = gz_math.Vector3d(0, 0, 0)

        print(f'[CfControl] scn={self._scn} cfg={self._cfg} '
              f'seed={self._seed} t_end={self._t_end}')

    def configure(self, entity, sdf, ecm, em):
        """Called once — entity is the WORLD entity for a world-level plugin.
        The crazyflie model may not be spawned yet, so defer link lookup."""
        pass   # setup deferred to first pre_update call

    def _init_link(self, ecm):
        """Find base_link after all entities are created."""
        world_ent  = gz_sim.world_entity(ecm)
        world      = gz_sim.World(world_ent)
        model_ent  = world.model_by_name(ecm, 'crazyflie')
        if model_ent == gz_sim.K_NULL_ENTITY:
            return False
        model      = gz_sim.Model(model_ent)
        link_ent   = model.link_by_name(ecm, 'base_link')
        if link_ent == gz_sim.K_NULL_ENTITY:
            return False
        self._link = gz_sim.Link(link_ent)
        self._link.enable_velocity_checks(ecm)
        self._link.enable_acceleration_checks(ecm)
        self._link_ready = self._link.valid(ecm)
        print(f'[CfControl] link ready={self._link_ready}')
        return self._link_ready

    def pre_update(self, info, ecm):
        """Called every physics step before physics is solved."""
        if self._done:
            return

        # deferred init: find link once entities are ready
        if not self._link_ready:
            if not self._init_link(ecm):
                return

        # always re-apply the last computed wrench (every 1ms step)
        self._link.add_world_wrench(ecm, self._last_force, self._last_torque)

        t_sim = info.sim_time.total_seconds()

        # run control at 500 Hz (every _ctrl_period_steps physics steps)
        self._step_count += 1
        if self._step_count % self._ctrl_period_steps != 0:
            return

        t = t_sim
        self._ctrl_step += 1

        if t >= self._t_end:
            self._done = True
            self._save()
            return

        # save early if drone is below 0.05 m (crash imminent — prevents DART abort)
        if self._link_ready:
            pose_early = self._link.world_pose(ecm)
            if pose_early is not None and pose_early.pos().z() < 0.05:
                self._done = True
                self._save()
                return

        # ── read state ────────────────────────────────────────────
        pose = self._link.world_pose(ecm)
        if pose is None:
            return

        p     = pose.pos()
        pos   = np.array([p.x(), p.y(), p.z()])

        q_gz  = pose.rot()
        # Gazebo Quaterniond: w,x,y,z  (Hamilton, body→world)
        q     = np.array([q_gz.w(), q_gz.x(), q_gz.y(), q_gz.z()])
        if q[0] < 0:
            q = -q

        lin_vel = self._link.world_linear_velocity(ecm)
        if lin_vel is None:
            return
        # world-frame linear velocity
        vel_w = np.array([lin_vel.x(), lin_vel.y(), lin_vel.z()])
        # rotate to get body-frame... actually use world for position control
        vel   = vel_w

        ang_vel = self._link.world_angular_velocity(ecm)
        if ang_vel is None:
            return
        # world-frame angular velocity → body frame
        R = rotm_from_quat(q)
        omega_w = np.array([ang_vel.x(), ang_vel.y(), ang_vel.z()])
        omega   = R.T @ omega_w   # body-frame angular velocity (ground truth)
        # noisy IMU measurement — same σ_gyro as model.sdf sensor (0.005 rad/s)
        omega_meas = omega + self._rng.normal(0, 0.005, 3)

        # ── outer loop — velocity-limited cascade (GAZEBO_UPDATE.md) ─────
        # ENU sign convention: phi_d from y-vel error (neg), theta_d from x-vel (pos)
        pd  = reference(self._scn, t)
        vff = ref_vel(self._scn, t)
        vd  = KP_OUT * (pd - pos[:2]) + vff
        nv  = math.sqrt(vd[0]**2 + vd[1]**2)
        if nv > VMAX_OUT:
            vd = vd * (VMAX_OUT / nv)
        phi_d   = -KV_OUT * (vd[1] - vel[1])
        theta_d =  KV_OUT * (vd[0] - vel[0])
        eta_d   = np.clip([phi_d, theta_d, 0.0], -ANG_SAT, ANG_SAT)

        # ── inner PD ──────────────────────────────────────────────
        eta     = quat2eul(q)
        e       = eta - eta_d
        e[2]    = (e[2] + math.pi) % (2*math.pi) - math.pi
        tau_nom = np.clip(KP_ATT*e - KD_ATT*omega_meas, -TMAX, TMAX)

        # ── filter ────────────────────────────────────────────────
        # filter sees noisy measurement; x log uses ground truth omega
        z   = np.concatenate([q[1:], omega_meas])
        tau, V_val, a_val, xi_val = self._apply_filter(z, tau_nom)
        tau = np.clip(tau, -TMAX, TMAX)

        # ── thrust ────────────────────────────────────────────────
        R33 = R[2, 2]
        F   = min(MASS_TOT*G0 / max(R33, 0.5), 2*MASS_TOT*G0)

        # ── compute wrench and cache it (applied every step at top of loop) ─
        # Disturbance torque as in the paper
        d_tau = disturbance(t)

        # Lateral wind gust (Scenario III, 0.07 N in +x for t in [3,5]s)
        wind_w = np.zeros(3)
        if self._wind_gust and 3.0 <= t <= 5.0:
            wind_w[0] = 0.07

        # Thrust in world frame (Gazebo adds gravity separately)
        thrust_w = R @ np.array([0, 0, F]) + wind_w
        # Torque: commanded tau (body frame) + disturbance → world frame
        tau_w = R @ (tau + d_tau)

        self._last_force  = gz_math.Vector3d(thrust_w[0], thrust_w[1], thrust_w[2])
        self._last_torque = gz_math.Vector3d(tau_w[0],    tau_w[1],    tau_w[2])

        # ── log ───────────────────────────────────────────────────
        x_full = np.concatenate([pos, vel, q, omega])  # ground truth
        self._log['t'].append(t)
        self._log['x'].append(x_full)
        self._log['u'].append(tau.copy())
        self._log['unom'].append(tau_nom.copy())
        self._log['z'].append(z.copy())
        self._log['V'].append(V_val)
        self._log['a'].append(a_val)
        self._log['xi'].append(xi_val)
        self._log['pd'].append(pd.copy())

    # ─────────────────────── filter dispatch ────────────────────────
    def _apply_filter(self, z, tau_nom):
        if self._cfg in ('blend', 'qp'):
            q_wxyz = np.concatenate(
                [[math.sqrt(max(1 - float(z[:3]@z[:3]), 0.0))], z[:3]])
            tau  = self._flt(q_wxyz, z[3:], tau_nom)
            info = self._flt.last
            return tau, info.get('V', float('nan')), \
                   info.get('sigma', float('nan')), float('nan')

        if self._cfg == 'hocbf':
            tau, info = self._hocbf(z, tau_nom)
            V = float(z @ self._P_cert @ z)
            return tau, V, float('nan'), info.get('xi', float('nan'))

        # nominal
        V = float(z @ self._P_cert @ z)
        return tau_nom.copy(), V, float('nan'), float('nan')

    def _hocbf(self, z, u_nom):
        qv, w = z[:3], z[3:]
        q0 = math.sqrt(max(1 - float(qv@qv), 0.0))
        gyro  = -np.cross(w, J@w)
        h0    = QBAR**2 - float(qv@qv)
        h0d   = -q0*float(qv@w)
        h1    = h0d + self._k0*h0
        drift = (0.5*(float(qv@w))**2 - 0.5*q0**2*float(w@w)
                 - q0*float(qv @ Ji @ gyro))
        Lg    = -q0*(qv@Ji)
        dm1   = DMAX*float(np.linalg.norm(Lg))
        As    = [-(Lg*TMAX)]
        bs    = [drift + self._k0*h0d + self._k1*h1 - dm1]
        hw    = WMAX**2 - float(w@w)
        Lgw   = -2*(w@Ji)
        driftw = -2*float(w @ Ji @ gyro)
        dm2   = DMAX*float(np.linalg.norm(Lgw))
        As.append(-(Lgw*TMAX))
        bs.append(driftw + self._kw*hw - dm2)
        sc = [max(float(np.linalg.norm(a)), 1e-12) for a in As]
        As = [a/s for a,s in zip(As,sc)]
        bs = [b/s for b,s in zip(bs,sc)]
        p = self._hp; k = len(bs); lam = np.zeros(k)
        lo, hi = -1.0, 1.0
        for _ in range(60):
            lam_old = lam.copy()
            for j in range(k):
                others = sum(lam[i]*As[i] for i in range(k) if i!=j)
                base   = u_nom/TMAX - others
                def r(l, j=j, base=base):
                    return float(As[j]@np.clip(base-l*As[j], lo, hi)) - l/p - bs[j]
                if r(0.0) <= 0: lam[j] = 0.0; continue
                hi_l = 1.0
                while r(hi_l) > 0: hi_l *= 2
                lo_l = 0.0
                for _ in range(60):
                    mid = 0.5*(lo_l+hi_l)
                    if r(mid) > 0: lo_l = mid
                    else: hi_l = mid
                lam[j] = hi_l
            if float(np.max(np.abs(lam-lam_old))) <= 1e-10*(1+float(np.max(lam))):
                break
        return np.clip(u_nom/TMAX - lam@np.array(As), lo, hi)*TMAX, \
               dict(xi=float(np.max(lam/p)))

    # ─────────────────────── save ────────────────────────────────
    def _save(self):
        log = {k: np.array(v) for k, v in self._log.items()}
        n = len(log['t'])
        print(f'[CfControl] saving {n} steps ...')

        out = {'scenario': self._scn, 'config': self._cfg, 'seed': self._seed,
               'wind_gust': self._wind_gust,
               'hocbf_gains': {'k0': self._k0, 'k1': self._k1,
                               'kw': self._kw, 'p': self._hp}}
        for k in ['t', 'x', 'u', 'unom', 'z', 'V', 'a', 'xi', 'pd']:
            out[k] = log[k].tolist()

        F_hov = MASS*G0/4
        out['mixer_authority'] = {
            'F_hover_per_rotor_N': float(F_hov),
            'kT': KT, 'kM': KM, 'arm_m': ARM,
            'roll_pitch_Nm': float(ARM*2*F_hov),
            'yaw_Nm':        float(KM/KT*2*F_hov),
            'roll_margin_x': float(ARM*2*F_hov/TMAX),
            'yaw_margin_x':  float(KM/KT*2*F_hov/TMAX),
        }

        u_arr  = log['u']
        max_tau = float(np.abs(u_arr).max()) if n > 0 else float('nan')
        out['max_applied_tau_Nm'] = max_tau
        out['tau_max_satisfied']  = bool(max_tau <= TMAX + 1e-9)

        V_arr    = log['V']
        V_finite = V_arr[np.isfinite(V_arr)]
        out['max_V'] = float(V_finite.max()) if len(V_finite) else float('nan')
        out['ctrl_steps'] = self._ctrl_step

        print(f'[CfControl] n={n} max|tau|={max_tau:.2e} max_V={out["max_V"]:.4f}')

        wind_sfx = '_wind' if self._wind_gust else ''
        fname    = f'run_{self._scn}_{self._cfg}_{self._seed}{wind_sfx}.json'
        out_path = os.path.join(self._results_dir, fname)
        os.makedirs(self._results_dir, exist_ok=True)
        with open(out_path, 'w') as f:
            json.dump(out, f)
        print(f'[CfControl] saved {out_path}')
        # stop gz sim so the container exits cleanly
        os.kill(1, signal.SIGTERM)


def get_system():
    return CfControlPlugin()
