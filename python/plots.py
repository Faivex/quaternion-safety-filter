"""Figures for the revised manuscript (vector PDF)."""
import numpy as np, json, pickle, matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from sim import QBAR, WMAX, TMAX

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.4,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#52514e", "pdf.fonttype": 42,
                     "text.usetex": True, "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
                     "pgf.preamble": r"\usepackage{mathptmx}\usepackage{amsmath}\usepackage{bm}",
                     "font.family": "serif"})
INK, INK2 = "#0b0b0b", "#52514e"
PAPER, RULE = "#ffffff", "#e4e3df"
BLUE3 = ["#9cc4f0", "#2a78d6", "#0b3d78"]      # blending filter, light -> dark
GREEN3 = ["#5cc9a0", "#1baf7a", "#0a5c3f"]     # QP filter, light -> dark
MKR = ["o", "s", "^"]
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm, ListedColormap
CMAP_BLUE = LinearSegmentedColormap.from_list("pb", ["#ffffff", "#9cc4f0", "#2a78d6", "#0b3d78"])
CMAP_WARM = LinearSegmentedColormap.from_list("pw", ["#ffffff", "#f6c6a8", "#eb6834", "#8c3208"])
NAN_FILL = "#eceae5"


def heat_axes(a, xt, xl, yt, yl, title):
    """Common look for every heatmap panel: closed box, cell separators, no ticks."""
    a.set_xticks(range(len(xt))); a.set_xticklabels(xl)
    a.set_yticks(range(len(yt))); a.set_yticklabels(yl)
    a.set_xticks(np.arange(-0.5, len(xt), 1), minor=True)
    a.set_yticks(np.arange(-0.5, len(yt), 1), minor=True)
    a.grid(False, which="major")
    a.grid(True, which="minor", color=PAPER, linewidth=0.9)
    a.tick_params(which="both", length=0, pad=3)
    for s in a.spines.values():
        s.set_visible(True); s.set_color(INK2); s.set_linewidth(0.8)
    a.set_title(title)
    a.set_axisbelow(False)


def cbar(fig, a, im, label, ticks=None, fmt=None):
    cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.03, ticks=ticks, format=fmt)
    cb.outline.set_linewidth(0.8); cb.outline.set_edgecolor(INK2)
    cb.ax.tick_params(length=2, width=0.6, color=INK2, labelsize=7)
    cb.set_label(label, fontsize=7.5)
    return cb
STY = {
    "nominal": dict(color=INK, ls=(0, (1.2, 1.4)), lw=1.2, label="Nominal (unfiltered)"),
    "hocbf_tuned": dict(color="#eb6834", ls="--", label=r"Robust HOCBF (tuned)"),
    "blend": dict(color="#2a78d6", ls="-", label="Proposed: blending"),
    "qp": dict(color="#1baf7a", ls="-.", label="Proposed: QP"),
}
ORDER = ["nominal", "hocbf_tuned", "blend", "qp"]
des = dict(np.load("design_gyro.npz"))
P = des["P"]


def V_of(z):
    return np.einsum("ij,jk,ik->i", z, P, z)


def scenario_fig(logs, scn, fname, title):
    fig, ax = plt.subplots(2, 3, figsize=(7.16, 4.3))
    ax = ax.ravel()
    for mn in ORDER:
        lg = logs[(scn, mn, True, False, None)]
        t, z, x, u = lg["t"], lg["z"], lg["x"], lg["u"]
        s = STY[mn]
        ax[0].plot(x[:, 1], x[:, 0], **s)
        ax[1].plot(t, np.linalg.norm(z[:, :3], axis=1), **{k: v for k, v in s.items() if k != "label"})
        ax[2].plot(t, np.linalg.norm(z[:, 3:], axis=1), **{k: v for k, v in s.items() if k != "label"})
        ax[3].plot(t, np.abs(u).max(axis=1) / TMAX, **{k: v for k, v in s.items() if k != "label"})
        ax[4].plot(t, V_of(z), **{k: v for k, v in s.items() if k != "label"})
        if mn == "blend":
            ax[5].plot(t, lg["a"], color=s["color"], ls="-", label=r"$\sigma(V)$, blending")
        if mn == "qp":
            dev = np.linalg.norm(lg["u"] - lg["unom"], axis=1) / TMAX
            ax[5].plot(t, np.minimum(dev, 1.0), color=s["color"], ls="-.", label=r"$\min(\|u-u_{\rm nom}\|/\tau_{\max},1)$, QP")
        if mn == "hocbf_tuned":
            ax[5].plot(t, (lg["xi"] > 1e-6).astype(float) * 0.5, color=s["color"], ls="--", lw=1.0,
                       label=r"HOCBF slack active ($\times0.5$)")
    pd = logs[(scn, "blend", True, False, None)]["pd"]
    if scn == 3:
        ax[0].plot(pd[:, 1], pd[:, 0], color=INK2, lw=1.4, ls="-", alpha=0.9, label="Reference")
    else:
        ax[0].plot(pd[-1, 1], pd[-1, 0], marker="*", ms=9, color=INK2, ls="none", label="Goal")
    ax[0].set_xlabel("$y$ [m]"); ax[0].set_ylabel("$x$ [m]"); ax[0].set_title("(a) Position")
    ax[0].set_aspect("equal", adjustable="box")
    if scn == 3:
        R = 1.5 * np.abs(pd).max()
        ax[0].set_xlim(-R, R); ax[0].set_ylim(-R, R)
    else:
        g = pd[-1]
        c = 0.5 * g
        half = 1.15 * max(np.abs(g).max(), 1.0)
        ax[0].set_xlim(c[1] - half, c[1] + half); ax[0].set_ylim(c[0] - half, c[0] + half)
    ax[1].axhline(QBAR, color=INK2, lw=0.9); 
    ax[1].set_ylabel(r"$\|q_v\|$"); ax[1].set_title(r"(b) Attitude, $\|q_v\|\leq\bar q_v$")
    ax[2].axhline(WMAX, color=INK2, lw=0.9); ax[2].set_ylabel(r"$\|\omega\|$ [rad/s]"); ax[2].set_title(r"(c) Rate, $\|\omega\|\leq\omega_{\max}$")
    ax[3].axhline(1.0, color=INK2, lw=0.9); ax[3].set_ylabel(r"$\max_i|\tau_i|/\tau_{\max}$"); ax[3].set_title("(d) Applied torque (total)")
    ax[3].set_ylim(0, 1.15)
    ax[4].axhline(1.0, color=INK2, lw=0.9); ax[4].set_yscale("log"); ax[4].set_ylim(1e-3, 50)
    ax[4].set_ylabel(r"$V(z)=z^\top P^* z$"); ax[4].set_title(r"(e) Ellipsoid level, $V\leq 1$")
    ax[5].set_ylim(-0.05, 1.75); ax[5].set_yticks([0, 0.5, 1]); ax[5].set_title("(f) Filter activity"); ax[5].legend(loc="upper center", frameon=False, fontsize=6, ncol=1, borderaxespad=0.1)
    for a in ax[1:]:
        a.set_xlabel("$t$ [s]")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(fname); plt.close(fig)


def hocbf_fig(fname):
    r = json.load(open("results/hocbf_sweep.json"))
    K0 = [1, 2, 5, 10, 20, 50]; K1 = [1, 2, 5, 10, 20, 50]
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.75), sharey=True)
    cmap = ListedColormap([CMAP_BLUE(v) for v in (0.04, 0.32, 0.62, 0.92)])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    for j, don in enumerate([True, False]):
        M = np.zeros((len(K1), len(K0)))
        for i1, k1 in enumerate(K1):
            for i0, k0 in enumerate(K0):
                M[i1, i0] = max(sum(x["safe"] for x in r if x["dist"] == don
                                    and x["k0"] == k0 and x["k1"] == k1 and x["p"] == p)
                                for p in [1.0, 1e2, 1e4])
        im = ax[j].imshow(M, origin="lower", cmap=cmap, norm=norm)
        for i1 in range(len(K1)):
            for i0 in range(len(K0)):
                v = int(M[i1, i0])
                ax[j].text(i0, i1, str(v), ha="center", va="center", fontsize=7.5,
                           color=PAPER if v >= 2 else INK)
        heat_axes(ax[j], K0, K0, K1, K1,
                  "(a) With disturbance" if don else r"(b) Disturbance-free, $d\equiv 0$")
        ax[j].set_xlabel(r"$\kappa_0$")
    ax[0].set_ylabel(r"$\kappa_1$")
    cb = cbar(fig, list(ax), im, "scenarios kept safe (of three)", ticks=[0, 1, 2, 3])
    fig.savefig(fname, bbox_inches="tight"); plt.close(fig)


def sens_fig(fname):
    r = json.load(open("results/sensitivity.json"))
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.5))
    SCN = {1: "Scenario I", 2: "Scenario II", 3: "Scenario III"}
    # (a) blending: transition band, in the blending filter's own colour
    for shape, ls in [("ramp", "-"), ("smooth", "--")]:
        for scn, c, mk in [(2, BLUE3[1], MKR[1]), (3, BLUE3[2], MKR[2])]:
            xs = sorted({x["hmin"] for x in r if x["kind"] == "mix" and x["hmax"] == 0.9})
            ys = [next(x["rmse_pos"] for x in r if x["kind"] == "mix" and x["hmax"] == 0.9
                       and x["hmin"] == h and x["shape"] == shape and x["scn"] == scn) for h in xs]
            ax[0].plot(xs, ys, ls=ls, color=c, marker=mk, ms=3.2, mew=0,
                       label=f"{SCN[scn]}, {shape}")
    ax[0].set_xlabel(r"$h_{\min}$ ($h_{\max}=0.9$)"); ax[0].set_ylabel("position RMSE [m]")
    ax[0].set_title("(a) Blending: transition band")
    ax[0].legend(frameon=False, fontsize=6.5, handlelength=2.2, labelspacing=0.3)
    # (b), (c) QP filter, in the QP filter's own colour
    ks = sorted({x["kappa"] for x in r if x["kind"] == "kappa"})
    for k_ax, key, ttl, ylab, logy in [
            (1, "rmse_pos", r"(b) QP filter: gain $\kappa$", "position RMSE [m]", False),
            (2, "tv_u", "(c) QP filter: chattering",
             r"torque variation [$\tau_{\max}$/s]", True)]:
        for n, scn in enumerate([1, 2, 3]):
            ys = [next(x[key] for x in r if x["kind"] == "kappa" and x["kappa"] == k
                       and x["scn"] == scn) for k in ks]
            ax[k_ax].plot(ks, ys, color=GREEN3[n], marker=MKR[n], ms=3.2, mew=0, label=SCN[scn])
        ax[k_ax].set_xscale("log"); ax[k_ax].set_xlabel(r"$\kappa$")
        ax[k_ax].set_ylabel(ylab); ax[k_ax].set_title(ttl)
        if logy:
            ax[k_ax].set_yscale("log")
    ax[1].legend(frameon=False, fontsize=6.5, labelspacing=0.3)
    fig.tight_layout(); fig.savefig(fname); plt.close(fig)


def cons_fig(fname):
    r = json.load(open("results/conservatism.json"))
    TH = sorted({x["th"] for x in r}); OM = sorted({x["om"] for x in r})

    def grid(kind, key):
        M = np.full((len(OM), len(TH)), np.nan)
        for x in r:
            if x["kind"] == kind and x["feasible"]:
                M[OM.index(x["om"]), TH.index(x["th"])] = x[key]
        return M

    cov = grid("proposed", "coverage")
    lp = grid("proposed", "logdetQ"); li = grid("ideal", "logdetQ")
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.9))

    def show(a, M, title, norm, cmap, fmt, cb_label):
        a.imshow(np.where(np.isnan(M), 1.0, np.nan), origin="lower", aspect="auto",
                 cmap=ListedColormap([NAN_FILL]), vmin=0, vmax=1)
        im = a.imshow(M, origin="lower", cmap=cmap, norm=norm, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    a.text(j, i, fmt(M[i, j]), ha="center", va="center", fontsize=6.3,
                           color=(PAPER if norm(M[i, j]) > 0.55 else INK))
                else:
                    a.text(j, i, "infeas.", ha="center", va="center", fontsize=5.6, color=INK2)
        heat_axes(a, TH, TH, OM, OM, title)
        a.set_xlabel(r"$\theta_{\max}$ [deg]")
        cbar(fig, a, im, cb_label)

    show(ax[0], cov * 100, r"(a) Coverage of $\mathcal{X}$",
         LogNorm(1e-2, 1e2), CMAP_BLUE, lambda v: f"{v:.2g}", r"\% of volume")
    ax[0].set_ylabel(r"$\omega_{\max}$ [rad/s]")
    show(ax[1], np.exp(0.5 * (li - lp)), "(b) Volume ratio, nonlinearity-free to proposed",
         LogNorm(1, 1e3), CMAP_WARM, lambda v: f"{v:.0f}" if v >= 10 else f"{v:.1f}",
         r"ratio $\left(\det\mathbf{Q}\right)^{1/2}$")
    fig.subplots_adjust(wspace=0.38)
    fig.savefig(fname, bbox_inches="tight"); plt.close(fig)


def ic_fig(fname):
    r = json.load(open("results/ic_outside.json"))
    fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.5))
    for name, c, mk, lab in [("blend", "#2a78d6", "o", "Proposed: blending"),
                             ("qp", "#1baf7a", "^", "Proposed: QP"),
                             ("none", INK, "x", "Nominal (unfiltered)")]:
        V0 = np.array([x[name]["V0"] for x in r])
        ok = np.array([not (x[name]["viol_q"] or x[name]["viol_w"]) for x in r])
        bins = [1, 2, 5, 10, 20, 50, 200]
        cen, frac = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = (V0 > lo) & (V0 <= hi)
            if sel.sum():
                cen.append(np.sqrt(lo * hi)); frac.append(100 * ok[sel].mean())
        ax.plot(cen, frac, color=c, marker=mk, ms=4, mew=1.0 if mk == "x" else 0, label=lab)
    ax.axhline(100, color=INK2, lw=0.9)
    ax.set_xscale("log"); ax.set_ylim(-4, 112); ax.set_xlim(1, 50)
    ax.set_xlabel(r"$V(\bm{z}(0))$ (log scale)")
    ax.set_ylabel(r"runs without violation [\%]")
    from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
    tk = [1, 2, 5, 10, 20, 50]
    ax.xaxis.set_major_locator(FixedLocator(tk))
    ax.xaxis.set_major_formatter(FixedFormatter([str(v) for v in tk]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.legend(frameon=False, fontsize=7, labelspacing=0.3)
    fig.tight_layout(); fig.savefig(fname); plt.close(fig)


if __name__ == "__main__":
    import sys, os
    os.makedirs("figs", exist_ok=True)
    logs = pickle.load(open("results/main_logs.pkl", "rb"))
    for s, nm in [(1, "Scenario I"), (2, "Scenario II"), (3, "Scenario III")]:
        scenario_fig(logs, s, f"figs/quadrotor_example_0{s}_results.pdf", nm)
    hocbf_fig("figs/hocbf_tuning.pdf")
    sens_fig("figs/sensitivity.pdf")
    cons_fig("figs/conservatism_2D.pdf")
    ic_fig("figs/ic_outside.pdf")
    print("figures written")
