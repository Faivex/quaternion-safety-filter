import json, numpy as np, matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.4,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#52514e", "pdf.fonttype": 42, "font.family": "serif",
                     "text.usetex": True, "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
                     "pgf.preamble": r"\usepackage{mathptmx}\usepackage{amsmath}\usepackage{bm}"})
INK, INK2 = "#0b0b0b", "#52514e"
STY = {"nominal": dict(color=INK, ls=(0, (1.2, 1.4)), lw=1.2, label="Nominal (unfiltered)"),
       "hocbf": dict(color="#eb6834", ls="--", label="Robust HOCBF (tuned)"),
       "blend": dict(color="#2a78d6", ls="-", label="Proposed: blending"),
       "qp": dict(color="#1baf7a", ls="-.", label="Proposed: QP")}
ORDER = ["nominal", "hocbf", "blend", "qp"]
import os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "results")                  # written by run_matrix.sh
QBAR, TMAX = np.sin(np.radians(60)/2), 1e-4
P = np.array(json.load(open("design_gyro.json"))["P"])
SRC_HOCBF = os.path.join(HERE, "results_hocbf_best")  # written by run_hocbf_best.sh (kappa0=10, kappa1=1)
def load(scn, cfg):
    src = SRC_HOCBF if cfg == "hocbf" else SRC
    d = json.load(open(f"{src}/run_{scn}_{cfg}_0.json")); x = np.array(d["x"])
    q = x[:, 6:10].copy(); q[q[:, 0] < 0] *= -1
    z = np.hstack([q[:, 1:], x[:, 10:13]])
    return dict(t=np.array(d["t"]), u=np.array(d["u"]), z=z,
                V=np.einsum("ij,jk,ik->i", z, P, z), Vlog=np.array(d["V"]))
fig, ax = plt.subplots(2, 3, figsize=(7.16, 4.0))
for row, scn in enumerate([2, 3]):
    runs = {c: load(scn, c) for c in ORDER}
    for c in ORDER:
        r, s = runs[c], {k: v for k, v in STY[c].items() if k != "label"}
        ax[row,0].plot(r["t"], np.linalg.norm(r["z"][:, :3], axis=1), **s)
        ax[row,1].plot(r["t"], r["V"], **s)
        ax[row,2].plot(r["t"], np.abs(r["u"]).max(axis=1)/TMAX, **s)
    ax[row,0].axhline(QBAR, color=INK2, lw=0.9); ax[row,0].set_ylabel(r"$\|q_v\|$"); ax[row,0].set_ylim(0, 1.05)
    ax[row,1].axhline(1.0, color=INK2, lw=0.9); ax[row,1].set_ylim(0, 8); ax[row,1].set_yticks([0,1,2,4,6,8])
    ax[row,1].set_ylabel(r"$V(z)=z^\top P^* z$")
    ax[row,1].annotate(r"nominal $\rightarrow$ $10^4$" if scn == 2 else r"nominal, robust HOCBF $\rightarrow$ $10^4$", xy=(0.26, 7.2),
                       xycoords=("axes fraction", "data"), fontsize=6.3, color=INK)
    ax[row,2].axhline(1.0, color=INK2, lw=0.9); ax[row,2].set_ylabel(r"$\max_i|\tau_i|/\tau_{\max}$"); ax[row,2].set_ylim(0, 1.15)
    T = runs["blend"]["t"][-1]
    for a in ax[row]: a.set_xlabel("$t$ [s]"); a.set_xlim(0, T)
    lab = "Scenario II" if scn == 2 else "Scenario III"
    ax[row,0].set_title(f"({'ad'[row]}) {lab}: attitude")
    ax[row,1].set_title(f"({'be'[row]}) {lab}: ellipsoid level")
    ax[row,2].set_title(f"({'cf'[row]}) {lab}: applied torque")
h=[plt.Line2D([], [], **STY[c]) for c in ORDER]
fig.legend(h, [STY[c]["label"] for c in ORDER], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.945))
os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figs", "gazebo_validation.pdf"))
for scn in [2,3]:
    for c in ORDER:
        r=load(scn,c); print(scn,c,'maxV=%.3f dV=%.4f'%(r["V"].max(), np.abs(r["Vlog"]-r["V"]).max()))
