"""Generate LaTeX tables and number macros for the revised manuscript from
the JSON result files (so that every number in the paper is traceable)."""
import json, numpy as np
from sim import QBAR, WMAX

main = json.load(open("results/main.json"))
M = {tuple(x["key"]): x["m"] for x in main}
sens = json.load(open("results/sensitivity.json"))
des = json.load(open("design_gyro.json"))
dsum = json.load(open("design_summary.json"))

NAMES = [("nominal", "Nominal (unfiltered)"), ("dob", "DOB anti-windup~\\cite{rev_chen2004dob}"),
         ("hocbf_def", "R-HOCBF, default gains"), ("hocbf_tuned", "R-HOCBF, tuned gains"),
         ("blend", "Proposed: blending"), ("qp", "Proposed: QP"), ("dob_blend", "DOB + proposed blending")]


def safe(m):
    return m["max_qv"] <= QBAR + 1e-9 and m["max_w"] <= WMAX + 1e-9


def cell_q(m):
    s = f"{m['max_qv']:.3f}"
    return s if safe(m) else f"\\textbf{{{s}}}"


def main_table(dist):
    rows = []
    for key, lab in NAMES:
        cells = []
        for s in [1, 2, 3]:
            m = M[(s, key, dist, False, None)]
            cells += [cell_q(m), f"{m['max_w']:.2f}", f"{m['max_V']:.2f}", f"{m['rmse_pos']:.1f}",
                      "\\checkmark" if safe(m) else "$\\times$"]
        rows.append(lab + " & " + " & ".join(cells) + " \\\\")
    hdr = ("\\begin{tabular}{l" + "ccccc" * 3 + "}\n\\toprule\n"
           " & \\multicolumn{5}{c}{Scenario I} & \\multicolumn{5}{c}{Scenario II} & \\multicolumn{5}{c}{Scenario III}\\\\\n"
           "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\\cmidrule(lr){12-16}\n"
           "Method" + " & $\\|\\bm{q}_v\\|_{\\max}$ & $\\|\\bm{\\omega}\\|_{\\max}$ & $V_{\\max}$ & RMSE & safe" * 3 + "\\\\\n\\midrule\n")
    return hdr + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}"


def design_table():
    ds = {x["val"]: x for x in sens if x["kind"] == "design" and x["what"] == "dmax"}
    us = {x["val"]: x for x in sens if x["kind"] == "design" and x["what"] == "umax"}
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "Varied bound & $\\lambda^*$ & $\\log\\det\\mathbf{Q}^*$ & $\\max_{\\mathcal{E}}\\|\\bm{q}_v\\|$ & $\\max_{\\mathcal{E}}\\|\\bm{\\omega}\\|$ [rad/s]\\\\", "\\midrule"]
    for v in sorted(ds):
        x = ds[v]
        lab = f"$d_{{\\max}}={v*1e5:.1f}\\times10^{{-5}}$\\,N$\\cdot$m"
        lam = "$\\to0^{\\dagger}$" if v == 0 else f"{x['lam']:.3f}"   # no interior optimum without disturbance
        lines.append(lab + (f" & {lam} & {x['logdetQ']:.2f} & {x['qv_reach']:.3f} & {x['w_reach']:.2f}\\\\" if x["feasible"] else " & \\multicolumn{4}{c}{infeasible}\\\\"))
    lines.append("\\midrule")
    for v in sorted(us):
        x = us[v]
        lab = f"$u_{{\\max}}={v*1e4:.2f}\\times10^{{-4}}$\\,N$\\cdot$m"
        lines.append(lab + (f" & {x['lam']:.3f} & {x['logdetQ']:.2f} & {x['qv_reach']:.3f} & {x['w_reach']:.2f}\\\\" if x["feasible"] else " & \\multicolumn{4}{c}{infeasible}\\\\"))
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def mat(Mx, fmt):
    rows = [" & ".join(fmt(v) for v in r) for r in Mx]
    return "\\begin{bmatrix}" + "\\\\".join(rows) + "\\end{bmatrix}"


def sci(v):
    if abs(v) < 1e-12:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    return f"{v/10**e:.3f}\\mathrm{{e}}{{{e}}}"


if __name__ == "__main__":
    import os; os.makedirs("paper", exist_ok=True)
    open("paper/tab_main_dist.tex", "w").write(main_table(True))
    open("paper/tab_main_nodist.tex", "w").write(main_table(False))
    open("paper/tab_design.tex", "w").write(design_table())
    P = np.array(des["P"]); K = np.array(des["K"])
    open("paper/mat_P.tex", "w").write(mat(P, lambda v: f"{v:.4f}" if abs(v) > 1e-12 else "0"))
    open("paper/mat_K.tex", "w").write("10^{-5}\\times" + mat(K * 1e5, lambda v: f"{v:.4f}" if abs(v) > 1e-12 else "0"))
    g = dsum["gyro"]; ng = dsum["nogyro"]
    Q = np.array(des["Q"])
    nums = {
        "lamstar": f"{g['alpha']:.4f}", "muphi": f"{1/g['tau_phi']:.4f}", "mug": f"{1/g['tau_g']:.4f}",
        "gammaval": f"{g['gam']:.4f}", "gammag": f"{g['gam_g']:.4f}", "logdetQ": f"{g['logdetQ']:.3f}",
        "logdetQnogyro": f"{ng['logdetQ']:.3f}",
        "wreach": f"{np.sqrt(np.linalg.eigvalsh(Q[3:,3:]).max()):.2f}",
        "wreachnogyro": f"{ng['max_w']:.2f}",
        "maxVdotcheck": f"{g['max_Vdot_on_boundary']:.3f}",
        "maxtaucheck": f"{g['max_torque']*1e4:.4f}",
    }
    with open("paper/numbers_auto.tex", "w") as f:
        for k, v in nums.items():
            f.write(f"\\newcommand{{\\num{k}}}{{{v}}}\n")
    print(nums)
