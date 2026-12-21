# Quaternion Safety Filter

Code for the paper

> **Robust Safety Filter Synthesis for Quaternion Attitude Dynamics via LMI-Based Ellipsoidal Invariant Sets**
> Reza Pordal, Alireza Sharifi, Ali BaniAsad
> Department of Aerospace Engineering, Sharif University of Technology

An ellipsoidal robust controlled invariant (RCI) set and a linear backup control law are synthesized jointly by LMIs for quaternion attitude dynamics with bounded disturbance torques and per-axis torque limits. The quaternion kinematic term and the gyroscopic term are both certified through closed-form sector bounds and the S-procedure, so no torque is added after the filter. Two safety filters are built on the certificate, a continuous blending law and a minimally invasive QP.

This repository contains the revised version of the study (December 2026). The MATLAB code of the first version is kept in `matlab_v1/`.

## Repository structure

| Folder | Content |
|---|---|
| `python/` | Synthesis, simulation study, figures and tables of the paper |
| `gazebo/` | Gazebo Harmonic validation (Crazyflie model, control plugin, Docker image, run scripts) |
| `matlab/` | CVX/MOSEK version of the revised synthesis, for cross-checking the Python design |
| `matlab_v1/` | MATLAB code of the first version of the paper (superseded) |

## Python study

Requirements: Python 3.10 or later with `numpy` and `matplotlib` (`pip install -r requirements.txt`). The figures are typeset with LaTeX through the matplotlib `pgf` backend, so `plots.py` needs a TeX installation with `pdflatex`. The synthesis uses a small dense MAXDET solver (`maxdet.py`, barrier method), so no commercial solver is needed.

Run everything from the `python/` folder.

| Step | Command | Produces | Paper |
|---|---|---|---|
| 1 | `python design.py` | `design_gyro.npz`, `design_gyro.json`, `design_summary.json` | Certified design, Section VI-B |
| 2 | `python lam_sweep.py` | `results/lam_sweep.json` | 41-point sweep of the scalar search, Section VI-B |
| 3 | `python exp_main.py` | `results/main.json`, `results/main_logs.pkl`, `results/extra_logs.pkl` | Figs. 2–4, Tables II–III, force gust (VI-E) |
| 4 | `python exp_hocbf_sweep.py` | `results/hocbf_sweep.json` | HOCBF tuning grid, Fig. 7 |
| 5 | `python exp_ic.py` | `results/ic_outside.json` | Initial states outside the ellipsoid, Fig. 5 |
| 6 | `python exp_sens.py` | `results/sensitivity.json` | Sensitivity study, Fig. 6 and Table IV |
| 7 | `python exp_conservatism.py` | `results/conservatism.json` | Conservatism analysis, Fig. 8 |
| 8 | `python make_tables.py` | `paper/*.tex` | Tables and matrices |
| 9 | `python plots.py` | `figs/*.pdf` | Figures |

The JSON summaries used in the paper are included in `python/results/`, so steps 8 and 9 can be run for the tables and the summary figures without repeating the studies. The scenario figures need the trajectory logs, which are not stored in the repository; run step 3 first.

Steps 1, 4, 6 and 7 solve many synthesis problems and take from tens of minutes to several hours on a laptop. The experiment scripts write partial results as they go and resume from them.

## Gazebo validation

Requirements: Docker. The image is based on `ros:jazzy-ros-base` with Gazebo Harmonic. The controllers and the filters run inside the physics loop as a Gazebo Python system plugin (`models/crazyflie/cf_control_plugin.py`) at 500 Hz with zero-order hold.

```bash
cd gazebo
./build.sh              # builds the image cf_qsf:latest
./run_matrix.sh         # 2 scenarios x 4 controllers x 5 seeds, plus the gust run  -> results/
./run_sweep.sh          # HOCBF gain sweep on Scenario II, seed 0                  -> results_sweep/
./run_hocbf_best.sh     # tuned HOCBF (kappa0=10, kappa1=1) on all seeds            -> results_hocbf_best/
python verify.py        # ground-truth checks of every run                          -> verify_summary.json
python fig_gazebo_validation.py   #                                                 -> figs/gazebo_validation.pdf
```

`./run_one.sh <scenario> <config> <seed>` runs a single case, with `config` one of `nominal`, `blend`, `qp`, `hocbf`. The robust HOCBF gains are set by the environment variables `CF_K0`, `CF_K1`, `CF_KW` and `CF_P`; the defaults are the tuned values of the paper with slack penalty `p = 1e4`. The run logs are large (about 5 MB each) and are not stored in the repository; `verify_summary.json` holds the summary of the runs reported in the paper.

## MATLAB cross-check

`matlab/synthesis_cvx.m` solves the revised synthesis with CVX and MOSEK, using the same scalar search as the Python code, for comparison with `python/design_gyro.json`.

## System parameters

| Parameter | Value |
|---|---|
| Mass | 0.028 kg |
| Inertia | diag(16.6, 16.6, 29.3) × 10⁻⁶ kg·m² |
| Rotation-angle bound | 60° |
| Rate bound | 5 rad/s |
| Torque limit per axis | 1 × 10⁻⁴ N·m |
| Disturbance bound | 1 × 10⁻⁵ N·m |

## Citation

```bibtex
@misc{pordal2026quaternion,
  title  = {Robust Safety Filter Synthesis for Quaternion Attitude Dynamics via {LMI}-Based Ellipsoidal Invariant Sets},
  author = {Pordal, Reza and Sharifi, Alireza and BaniAsad, Ali},
  year   = {2026},
  note   = {Preprint}
}
```

## License

MIT License, see [LICENSE](LICENSE).
