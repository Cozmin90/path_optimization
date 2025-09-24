# -*- coding: utf-8 -*-
"""
OPEN-path trajectory optimization, LENGTH-ONLY, NODE-BASED (annealing), MULTI-SEGMENT
Enhancements:
  - Separate densities: 
      * dens_eval       = sampling density for plotting (visualization)
      * dens_eval_cost  = sampling density for objective/metrics computation (more precise)
  - Global per-iteration trace: 'annealing_iteration_metrics.csv'
  - Per-iteration, per-segment trace (+ node positions): 'annealing_iteration_segments.csv'
  - Metrics per segment + total: 'trajectory_metrics.csv' (computed at dens_eval_cost)
  - Optional LENGTH CONVERGENCE table to ensure < 1 mm discretization error:
      * 'length_convergence.csv' with lengths at increasing densities for {optimized, cubic, quintic}
      * Logs a PASS/FAIL per method against length_tol_mm
  - Plot: optimized (green), cubic (tab:orange), quintic (tab:purple). Robot poses only at targets. Targets numbered.

Notes:
  - The optimized path is piecewise-linear in JOINT-space between internal nodes.
  - Length is measured in TCP by summing chord lengths between sampled TCP points.
  - For fair comparison, all methods are measured with the SAME dens_eval_cost.
"""
import os, sys, time, math, csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import CheckButtons
from scipy.interpolate import CubicSpline, make_interp_spline

# GUI
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# =============== Logging ===============
t0 = time.time()
def log(msg):
    print(f"[t+{time.time()-t0:6.2f}s] {msg}", flush=True)

# =============== Config ===============
CFG = {
    "csv_targets": "targets_irb140.csv",
    "n_points": 10,
    "n_internal_per_seg": 2,    # >=1
    "dens_eval": 40,            # for PLOT only
    "dens_eval_cost": 640,      # for COST/METRICS: use a larger value
    "iters": 1000,
    "sigma0_deg": 6.0,
    "sigma_min_deg": 0.3,
    "lambda_reg": 1e-6,
    "plot": {"robot_color": "k"},
    "rng_seed": 42,
    "log_every": 20,
    "csv_metrics": "trajectory_metrics.csv",
    "csv_iter_metrics": "annealing_iteration_metrics.csv",
    "csv_iter_segments": "annealing_iteration_segments.csv",
    "show_plot": True,
    # Convergence check
    "run_length_convergence": True,
    "length_tol_mm": 1.0,                 # tolerance vs previous density (absolute)
    "convergence_dens_list": [80,160,320,640]
}

# =============== Robot DH (ABB IRB 140; Craig) ===============
def dh(a, alpha, d, theta):
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st*ca,  st*sa, a*ct],
        [st,  ct*ca, -ct*sa, a*st],
        [0.0,    sa,     ca,    d],
        [0.0,   0.0,    0.0,  1.0]
    ])

def irb140_dh_params():
    ALPHA_deg = [   0,  -90,    0,  -90,   90,  -90]
    a_mm      = [   0,   70,  360,    0,    0,    0]
    d_mm      = [ 352,    0,    0,  380,    0,   65]
    th_off_deg= [   0,  -90,    0,    0,    0,  180]
    A = np.array(a_mm, dtype=float) / 1000.0
    D = np.array(d_mm, dtype=float) / 1000.0
    ALPHA = np.deg2rad(ALPHA_deg)
    TH_OFF = np.deg2rad(th_off_deg)
    return A, ALPHA, D, TH_OFF

def fk_frames(q):
    A, ALPHA, D, TH_OFF = irb140_dh_params()
    T = np.eye(4)
    pts = [T[:3, 3].copy()]
    for i in range(6):
        T = T @ dh(A[i], ALPHA[i], D[i], q[i] + TH_OFF[i])
        pts.append(T[:3, 3].copy())
    return np.array(pts)  # (7,3)

def tcp_pos(q):
    return fk_frames(q)[-1]

# =============== Targets CSV ===============
def load_or_make_targets(csv_path="targets_irb140.csv", n_points=10, seed=42):
    if os.path.exists(csv_path):
        log(f"Încarc țintele din {csv_path} ...")
        data = np.loadtxt(csv_path, delimiter=",", dtype=float)
        assert data.ndim == 2 and data.shape[1] == 6, "CSV trebuie 6 coloane (grade)."
        assert data.shape[0] >= n_points, f"CSV trebuie ≥ {n_points} rânduri."
        q_deg = data[:n_points, :]
        log(f"Ținte încărcate: {q_deg.shape[0]} puncte.")
    else:
        log("Nu am găsit CSV. Generez ținte random ...")
        rng = np.random.default_rng(seed)
        lims = np.array([
            [-165, 165],
            [-100, 100],
            [-110,  70],
            [-160, 160],
            [-120, 120],
            [-350, 350],
        ], dtype=float)
        q_deg = np.vstack([rng.uniform(lims[:,0], lims[:,1]) for _ in range(n_points)])
        np.savetxt(csv_path, q_deg, fmt="%.3f", delimiter=",")
        log(f"Am generat file CSV cu {n_points} ținte: {csv_path}")
    return np.deg2rad(q_deg), q_deg

# =============== Trajectories & metrics ===============
def tcp_path(Q):
    return np.array([tcp_pos(q) for q in Q])

def path_length(P):
    d = P[1:] - P[:-1]
    return float(np.sum(np.linalg.norm(d, axis=1)))

def curvature_metrics(P):
    """Returnează: kappa_mean, kappa_max, kappa_std, turn_sum (radiani)."""
    if len(P) < 3:
        return 0.0, 0.0, 0.0, 0.0
    v1 = P[1:-1] - P[:-2]
    v2 = P[2:]   - P[1:-1]
    num = np.linalg.norm(np.cross(v1, v2), axis=1)
    den = (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-12)
    kappa = num / den
    cosang = np.sum(v1*v2, axis=1) / (np.linalg.norm(v1,axis=1)*np.linalg.norm(v2,axis=1)+1e-12)
    cosang = np.clip(cosang, -1.0, 1.0)
    turn = float(np.sum(np.arccos(cosang)))
    return float(np.mean(kappa)), float(np.max(kappa)), float(np.std(kappa)), turn

def metrics_rows(kind, P_segments):
    rows = []
    total_len = 0.0
    total_turn = 0.0
    kappas = []
    for s, P in enumerate(P_segments):
        L = path_length(P)
        km, kx, ks, turn = curvature_metrics(P)
        rows.append([kind, s, L, km, kx, ks, turn, len(P)])
        total_len += L
        total_turn += turn
        kappas.append(km)
    rows.append([kind, -1, total_len, np.mean(kappas) if kappas else 0.0, np.nan, np.nan, total_turn, int(np.sum([len(P) for P in P_segments]))])
    return rows

def draw_robot(ax, q, color="k", alpha=0.9, lw=2.0):
    P = fk_frames(q)
    ax.plot(P[:,0], P[:,1], P[:,2], "-o", color=color, alpha=alpha, linewidth=lw, markersize=3)

def set_axes_equal(ax):
    x_limits = ax.get_xlim3d(); y_limits = ax.get_ylim3d(); z_limits = ax.get_zlim3d()
    x_range = abs(x_limits[1] - x_limits[0]); x_mid = np.mean(x_limits)
    y_range = abs(y_limits[1] - y_limits[0]); y_mid = np.mean(y_limits)
    z_range = abs(z_limits[1] - z_limits[0]); z_mid = np.mean(z_limits)
    plot_radius = 0.5 * max([x_range, y_range, z_range])
    ax.set_xlim3d([x_mid - plot_radius, x_mid + plot_radius])
    ax.set_ylim3d([y_mid - plot_radius, y_mid + plot_radius])
    ax.set_zlim3d([z_mid - plot_radius, z_mid + plot_radius])

# =============== Internal nodes ===============
def init_internal_nodes_per_segment(Q_knots, n_internal):
    assert n_internal >= 1
    S = Q_knots.shape[0] - 1
    inten = np.zeros((S, n_internal, 6), dtype=float)
    alphas = (np.arange(1, n_internal+1, dtype=float) / (n_internal+1.0))[:, None]  # (n_internal, 1)
    for s in range(S):
        q0, q1 = Q_knots[s], Q_knots[s+1]
        inten[s] = (1.0 - alphas)*q0 + alphas*q1
    return inten

def build_Q_full_from_segments(Q_knots, internal_nodes, dens_eval):
    S = Q_knots.shape[0] - 1
    parts = []
    for s in range(S):
        nodes = [Q_knots[s]] + [internal_nodes[s, i] for i in range(internal_nodes.shape[1])] + [Q_knots[s+1]]
        nodes = np.array(nodes)
        for i in range(nodes.shape[0]-1):
            q0, q1 = nodes[i], nodes[i+1]
            alphas = np.linspace(0.0, 1.0, dens_eval+1)[:-1][:, None]
            seg = (1.0 - alphas)*q0 + alphas*q1
            parts.append(seg)
    parts.append(Q_knots[-1][None,:])
    return np.vstack(parts)

def build_P_segments_from_nodes(Q_knots, internal_nodes, dens_eval):
    S = Q_knots.shape[0] - 1
    Psegs = []
    for s in range(S):
        nodes = [Q_knots[s]] + [internal_nodes[s, i] for i in range(internal_nodes.shape[1])] + [Q_knots[s+1]]
        nodes = np.array(nodes)
        parts = []
        for i in range(nodes.shape[0]-1):
            q0, q1 = nodes[i], nodes[i+1]
            alphas = np.linspace(0.0, 1.0, dens_eval+1)[:, None]  # include capătul
            segQ = (1.0 - alphas)*q0 + alphas*q1
            parts.append(segQ[:-1])  # evităm dubluri la îmbinări
        parts.append(nodes[-1][None,:])
        Qseg = np.vstack(parts)
        Psegs.append(tcp_path(Qseg))
    return Psegs

def build_P_segments_from_spline(Q_knots, kind='cubic', samples_per_seg=40):
    S = Q_knots.shape[0] - 1
    t_knots = np.arange(S+1, dtype=float)
    splines = []
    for j in range(6):
        if kind == 'cubic':
            spl = CubicSpline(t_knots, Q_knots[:, j], bc_type='natural')
        else:
            spl = make_interp_spline(t_knots, Q_knots[:, j], k=5,
                                     bc_type=([(3,0.0),(4,0.0)],[(3,0.0),(4,0.0)]))
        splines.append(spl)
    Psegs = []
    for s in range(S):
        ts = np.linspace(float(s), float(s+1), samples_per_seg+1)
        Qseg = np.stack([spl(ts) for spl in splines], axis=1)
        Psegs.append(tcp_path(Qseg))
    return Psegs

# =============== Cost & components (J, L, R) ===============
def objective_components_length_internal(Q_knots, internal_nodes, dens_eval_cost, lambda_reg=0.0):
    """Returnează (J, L, R) pentru traiectoria completă definită de 'internal_nodes' la dens_eval_cost."""
    Q = build_Q_full_from_segments(Q_knots, internal_nodes, dens_eval_cost)
    P = tcp_path(Q)
    L = path_length(P)
    R = 0.0
    if lambda_reg != 0.0:
        for s in range(internal_nodes.shape[0]):
            nodes = [Q_knots[s]] + [internal_nodes[s, i] for i in range(internal_nodes.shape[1])] + [Q_knots[s+1]]
            nodes = np.array(nodes)
            deltas = np.diff(nodes, axis=0)
            R += float(np.sum(deltas*deltas))
    J = L + lambda_reg * R
    return J, L, R

def per_segment_LR(Q_knots, internal_nodes, dens_eval_cost, lambda_reg=0.0):
    """Returnează (L_seg[S], R_seg[S]) la dens_eval_cost pentru starea dată de internal_nodes."""
    Psegs = build_P_segments_from_nodes(Q_knots, internal_nodes, dens_eval_cost)
    Ls = np.array([path_length(P) for P in Psegs], dtype=float)
    Rs = np.zeros_like(Ls)
    for s in range(internal_nodes.shape[0]):
        nodes = [Q_knots[s]] + [internal_nodes[s, i] for i in range(internal_nodes.shape[1])] + [Q_knots[s+1]]
        nodes = np.array(nodes)
        deltas = np.diff(nodes, axis=0)
        Rs[s] = float(np.sum(deltas*deltas)) if lambda_reg != 0.0 else 0.0
    return Ls, Rs

# =============== Optimizer (simulated annealing light) ===============
def anneal_internal_nodes(Q_knots, n_internal, dens_eval_cost, iters, sigma0, sigma_min, lambda_reg, rng,
                          log_every=20, trace_csv=None, seg_trace_csv=None):
    """
    Optimizează toate nodurile interne (pentru fiecare segment).
    Returnează: internal_nodes_best (S, n_internal, 6), (J_best, L_best, R_best), None
    """
    S = Q_knots.shape[0] - 1
    if S <= 0:
        raise ValueError("Ai nevoie de cel puțin două ținte în CSV.")
    if n_internal < 1:
        raise ValueError("n_internal_per_seg trebuie ≥ 1.")

    internal = init_internal_nodes_per_segment(Q_knots, n_internal)  # (S, n_internal, 6)
    J_curr, L_curr, R_curr = objective_components_length_internal(Q_knots, internal, dens_eval_cost, lambda_reg=lambda_reg)
    best = internal.copy()
    J_best, L_best, R_best = J_curr, L_curr, R_curr

    # Per-segment init
    L_prev_seg, R_prev_seg = per_segment_LR(Q_knots, internal, dens_eval_cost, lambda_reg=lambda_reg)

    # ---- CSV global trace
    if trace_csv is not None:
        with open(trace_csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow([
                "iter","sigma_deg","accepted",
                "J_prev","L_prev","R_prev","lambdaR_prev",
                "J_prop","L_prop","R_prop","lambdaR_prop",
                "J_new","L_new","R_new","lambdaR_new",
                "J_best","L_best","R_best","lambdaR_best"
            ])
            w.writerow([
                0, float(sigma0), 1,
                J_curr, L_curr, R_curr, lambda_reg*R_curr,
                J_curr, L_curr, R_curr, lambda_reg*R_curr,
                J_curr, L_curr, R_curr, lambda_reg*R_curr,
                J_best, L_best, R_best, lambda_reg*R_best
            ])
    # ---- CSV per-segment trace
    if seg_trace_csv is not None:
        node_cols = [f"node{k+1}_q{j+1}_deg" for k in range(n_internal) for j in range(6)]
        with open(seg_trace_csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(
                ["iter","sigma_deg","accepted","segment_idx",
                 "L_prev","R_prev","lambdaR_prev","J_prev",
                 "L_prop","R_prop","lambdaR_prop","J_prop",
                 "L_new","R_new","lambdaR_new","J_new"] + node_cols
            )
            for s in range(S):
                row = [
                    0, float(sigma0), 1, s,
                    L_prev_seg[s], R_prev_seg[s], lambda_reg*R_prev_seg[s], L_prev_seg[s] + lambda_reg*R_prev_seg[s],
                    L_prev_seg[s], R_prev_seg[s], lambda_reg*R_prev_seg[s], L_prev_seg[s] + lambda_reg*R_prev_seg[s],
                    L_prev_seg[s], R_prev_seg[s], lambda_reg*R_prev_seg[s], L_prev_seg[s] + lambda_reg*R_prev_seg[s],
                ]
                nodes_deg = np.rad2deg(internal[s].reshape(-1))
                row += list(nodes_deg)
                w.writerow(row)

    for it in range(1, iters+1):
        sigma = sigma0 + (sigma_min - sigma0) * (it / iters)
        prop = internal.copy()
        noise = rng.normal(0.0, sigma, size=prop.shape)  # degrees
        prop += np.deg2rad(noise)  # radians

        # proposed global
        J_prop, L_prop, R_prop = objective_components_length_internal(Q_knots, prop, dens_eval_cost, lambda_reg=lambda_reg)
        dJ = J_prop - J_curr

        # proposed per-segment
        L_prop_seg, R_prop_seg = per_segment_LR(Q_knots, prop, dens_eval_cost, lambda_reg=lambda_reg)

        if dJ <= 0:
            accept = True
        else:
            T_eff = max(np.deg2rad(sigma), 1e-6)
            p = math.exp(-dJ / T_eff)
            accept = (rng.random() < p)

        # save previous globals
        J_prev, L_prev, R_prev = J_curr, L_curr, R_curr
        L_new_seg, R_new_seg = L_prev_seg, R_prev_seg  # defaults if reject

        if accept:
            internal = prop
            J_curr, L_curr, R_curr = J_prop, L_prop, R_prop
            L_new_seg, R_new_seg = L_prop_seg, R_prop_seg
            if J_curr < J_best:
                J_best, L_best, R_best = J_curr, L_curr, R_curr
                best = internal.copy()  # keep best nodes too

        if it % log_every == 0:
            log(f"[anneal] it={it:5d}  J_curr={J_curr:.6f}  J_best={J_best:.6f}  sigma_deg={sigma:.3f}  accept={int(accept)}")

        # write global trace
        if trace_csv is not None:
            with open(trace_csv, 'a', newline='') as f:
                w = csv.writer(f)
                w.writerow([
                    it, float(sigma), int(accept),
                    J_prev, L_prev, R_prev, lambda_reg*R_prev,
                    J_prop, L_prop, R_prop, lambda_reg*R_prop,
                    J_curr, L_curr, R_curr, lambda_reg*R_curr,
                    J_best, L_best, R_best, lambda_reg*R_best
                ])

        # write per-segment trace
        if seg_trace_csv is not None:
            node_flat_deg_per_seg = np.rad2deg(internal.reshape(S, -1))  # each row: (n_internal*6,)
            with open(seg_trace_csv, 'a', newline='') as f:
                w = csv.writer(f)
                for s in range(S):
                    row = [
                        it, float(sigma), int(accept), s,
                        L_prev_seg[s], R_prev_seg[s], lambda_reg*R_prev_seg[s], L_prev_seg[s] + lambda_reg*R_prev_seg[s],
                        L_prop_seg[s], R_prop_seg[s], lambda_reg*R_prop_seg[s], L_prop_seg[s] + lambda_reg*R_prop_seg[s],
                        L_new_seg[s],  R_new_seg[s],  lambda_reg*R_new_seg[s],  L_new_seg[s]  + lambda_reg*R_new_seg[s],
                    ]
                    row += list(node_flat_deg_per_seg[s])
                    w.writerow(row)

        # update "prev" per-seg for next iteration
        L_prev_seg, R_prev_seg = L_new_seg, R_new_seg

    return best, (J_best, L_best, R_best), None

# =============== Convergence utilities ===============
def total_length_for_kind(kind, Q_knots, internal_nodes, dens):
    if kind == "optimized":
        Psegs = build_P_segments_from_nodes(Q_knots, internal_nodes, dens)
    elif kind == "cubic":
        Psegs = build_P_segments_from_spline(Q_knots, kind='cubic', samples_per_seg=dens)
    elif kind == "quintic":
        Psegs = build_P_segments_from_spline(Q_knots, kind='quintic', samples_per_seg=dens)
    else:
        raise ValueError("kind must be optimized/cubic/quintic")
    return float(sum(path_length(P) for P in Psegs))

def run_length_convergence_table(Q_knots, internal_nodes, dens_list, tol_mm, out_csv="length_convergence.csv"):
    dens_list = sorted(set(int(d) for d in dens_list))
    kinds = ["optimized","cubic","quintic"]
    rows = [["traj_kind","dens_eval","length_m","delta_vs_prev_mm","meets_tol"]]
    meets = {k: True for k in kinds}
    for kind in kinds:
        prev_L = None
        for d in dens_list:
            L = total_length_for_kind(kind, Q_knots, internal_nodes, d)
            if prev_L is None:
                delta_mm = ""
                ok = ""
            else:
                delta_mm = 1000.0 * abs(L - prev_L)
                ok = "YES" if delta_mm < tol_mm else "NO"
                if ok == "NO":
                    meets[kind] = False
            rows.append([kind, d, L, delta_mm, ok])
            prev_L = L
    np.savetxt(out_csv, np.array(rows, dtype=object), fmt="%s", delimiter=",", header=",,," , comments="")
    for kind in kinds:
        if meets[kind]:
            log(f"[convergence] {kind:9s}: PASS (ΔL < {tol_mm:.3f} mm between last two densities)")
        else:
            log(f"[convergence] {kind:9s}: FAIL  (increase dens_eval_cost or dens_list)")
    log(f"[OK] Convergence table written to {out_csv}")

# =============== Dialog (Tkinter) ===============
class ParamDialog(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Parametri optimizare — length-only, node-based (multi-segment) + convergence")
        self.geometry("780x610")
        self.resizable(False, False)

        pad = {'padx': 6, 'pady': 4}
        frm = ttk.Frame(self)
        frm.pack(fill='both', expand=True, padx=8, pady=8)

        # CSV + points
        ttk.Label(frm, text="CSV ținte (6 coloane în grade):").grid(row=0, column=0, sticky='w', **pad)
        self.csv_var = tk.StringVar(value=CFG["csv_targets"])
        ent_csv = ttk.Entry(frm, textvariable=self.csv_var, width=44)
        ent_csv.grid(row=0, column=1, sticky='we', **pad)
        def browse():
            p = filedialog.askopenfilename(title="Alege CSV ținte", filetypes=[("CSV","*.csv"), ("Toate","*.*")])
            if p:
                self.csv_var.set(p)
        ttk.Button(frm, text="Browse…", command=browse).grid(row=0, column=2, **pad)

        ttk.Label(frm, text="Număr rânduri folosite din CSV:").grid(row=1, column=0, sticky='w', **pad)
        self.npts_var = tk.IntVar(value=CFG["n_points"])
        ttk.Entry(frm, textvariable=self.npts_var, width=10).grid(row=1, column=1, sticky='w', **pad)

        # Nodes + densities
        ttk.Label(frm, text="Noduri interne pe segment (>=1):").grid(row=2, column=0, sticky='w', **pad)
        self.nint_var = tk.IntVar(value=CFG["n_internal_per_seg"])
        ttk.Entry(frm, textvariable=self.nint_var, width=10).grid(row=2, column=1, sticky='w', **pad)

        ttk.Label(frm, text="dens_eval (plot):").grid(row=3, column=0, sticky='w', **pad)
        self.dense_plot_var = tk.IntVar(value=CFG["dens_eval"])
        ttk.Entry(frm, textvariable=self.dense_plot_var, width=10).grid(row=3, column=1, sticky='w', **pad)

        ttk.Label(frm, text="dens_eval_cost (lungimi/cost):").grid(row=4, column=0, sticky='w', **pad)
        self.dense_cost_var = tk.IntVar(value=CFG["dens_eval_cost"])
        ttk.Entry(frm, textvariable=self.dense_cost_var, width=10).grid(row=4, column=1, sticky='w', **pad)

        # Optimization
        ttk.Label(frm, text="Iterații:").grid(row=5, column=0, sticky='w', **pad)
        self.iters_var = tk.IntVar(value=CFG["iters"])
        ttk.Entry(frm, textvariable=self.iters_var, width=10).grid(row=5, column=1, sticky='w', **pad)

        ttk.Label(frm, text="sigma0 [deg]:").grid(row=6, column=0, sticky='w', **pad)
        self.s0_var = tk.DoubleVar(value=CFG["sigma0_deg"])
        ttk.Entry(frm, textvariable=self.s0_var, width=10).grid(row=6, column=1, sticky='w', **pad)

        ttk.Label(frm, text="sigma_min [deg]:").grid(row=7, column=0, sticky='w', **pad)
        self.smin_var = tk.DoubleVar(value=CFG["sigma_min_deg"])
        ttk.Entry(frm, textvariable=self.smin_var, width=10).grid(row=7, column=1, sticky='w', **pad)

        ttk.Label(frm, text="λ_reg (regularizare Δnoduri):").grid(row=8, column=0, sticky='w', **pad)
        self.lreg_var = tk.DoubleVar(value=CFG["lambda_reg"])
        ttk.Entry(frm, textvariable=self.lreg_var, width=10).grid(row=8, column=1, sticky='w', **pad)

        # Convergence options
        self.run_conv_var = tk.BooleanVar(value=CFG["run_length_convergence"])
        self.tol_mm_var = tk.DoubleVar(value=CFG["length_tol_mm"])
        ttk.Checkbutton(frm, text="Generează length_convergence.csv și verifică < tol", variable=self.run_conv_var).grid(row=9, column=0, columnspan=2, sticky='w', **pad)
        ttk.Label(frm, text="Tol. lungime [mm] (Δ vs. densitatea precedentă):").grid(row=10, column=0, sticky='w', **pad)
        ttk.Entry(frm, textvariable=self.tol_mm_var, width=10).grid(row=10, column=1, sticky='w', **pad)

        self.show_plot_var = tk.BooleanVar(value=CFG["show_plot"])
        ttk.Checkbutton(frm, text="Afișează fereastra cu grafic (plt.show())", variable=self.show_plot_var)\
            .grid(row=12, column=0, columnspan=2, sticky='w', padx=6, pady=4)

        ttk.Label(frm, text="Densități pentru convergență (ex: 80,160,320,640):").grid(row=11, column=0, sticky='w', **pad)
        self.conv_list_var = tk.StringVar(value=",".join(str(x) for x in CFG["convergence_dens_list"]))
        ttk.Entry(frm, textvariable=self.conv_list_var, width=28).grid(row=11, column=1, sticky='we', **pad)

        # Buttons
        btns = ttk.Frame(frm); btns.grid(row=13, column=0, columnspan=3, pady=12)
        ttk.Button(btns, text="OK", command=self.ok).pack(side='left', padx=6)
        ttk.Button(btns, text="Anulează", command=self.cancel).pack(side='left', padx=6)

        for i in range(3):
            frm.columnconfigure(i, weight=1)

        self.result = None

    def ok(self):
        try:
            conv_list = [int(s.strip()) for s in self.conv_list_var.get().split(",") if s.strip()]
            self.result = {
                "csv_targets": self.csv_var.get(),
                "n_points": int(self.npts_var.get()),
                "n_internal_per_seg": int(self.nint_var.get()),
                "dens_eval": int(self.dense_plot_var.get()),
                "dens_eval_cost": int(self.dense_cost_var.get()),
                "iters": int(self.iters_var.get()),
                "sigma0_deg": float(self.s0_var.get()),
                "sigma_min_deg": float(self.smin_var.get()),
                "lambda_reg": float(self.lreg_var.get()),
                "run_length_convergence": bool(self.run_conv_var.get()),
                "length_tol_mm": float(self.tol_mm_var.get()),
                "show_plot": bool(self.show_plot_var.get()),
                "convergence_dens_list": conv_list,

            }
            if self.result["n_internal_per_seg"] < 1:
                raise ValueError("n_internal_per_seg trebuie ≥ 1.")
            if self.result["dens_eval"] < 10 or self.result["dens_eval_cost"] < 20:
                raise ValueError("dens_eval ≥ 10 și dens_eval_cost ≥ 20 recomandate.")
            self.destroy()
        except Exception as e:
            messagebox.showerror("Eroare parametri", str(e))

    def cancel(self):
        self.result = None
        self.destroy()

# =============== Main ===============
def main():
    # 0) Param dialog
    app = ParamDialog()
    app.mainloop()
    if app.result is None:
        log("Anulat din dialog. Ies.")
        return

    for k, v in app.result.items():
        CFG[k] = v

    log("Start (OPEN, NODE-based, MULTI-SEGMENT, length-only) + precise COST density + convergence table.")
    log(str(CFG))

    # 1) Load targets
    Q_knots, _ = load_or_make_targets(CFG["csv_targets"], n_points=CFG["n_points"], seed=CFG["rng_seed"])
    S = Q_knots.shape[0] - 1
    if S <= 0:
        log("Ai nevoie de cel puțin două rânduri în CSV.")
        return

    # 2) Optimize (with traces) at dens_eval_cost
    rng = np.random.default_rng(CFG["rng_seed"])
    internal_opt, (J_best, L_best, R_best), _ = anneal_internal_nodes(
        Q_knots,
        n_internal=CFG["n_internal_per_seg"],
        dens_eval_cost=CFG["dens_eval_cost"],
        iters=CFG["iters"],
        sigma0=CFG["sigma0_deg"],
        sigma_min=CFG["sigma_min_deg"],
        lambda_reg=CFG["lambda_reg"],
        rng=rng,
        log_every=CFG["log_every"],
        trace_csv=CFG["csv_iter_metrics"],
        seg_trace_csv=CFG["csv_iter_segments"]
    )
    log(f"[rezultat] J_best={J_best:.6f} (L_best={L_best:.6f}, lambda*R_best={CFG['lambda_reg']*R_best:.6e})")
    log(f"[OK] Trace global în {CFG['csv_iter_metrics']} și trace segmente în {CFG['csv_iter_segments']}")

    # 3) Rebuild optimized path for PLOT density (visualization only)
    Q_opt_plot = build_Q_full_from_segments(Q_knots, internal_opt, CFG["dens_eval"])
    P_opt_plot = tcp_path(Q_opt_plot)

    # 4) Reference splines for PLOT density
    Psegs_cub_plot = build_P_segments_from_spline(Q_knots, kind='cubic',  samples_per_seg=CFG["dens_eval"])
    Psegs_qui_plot = build_P_segments_from_spline(Q_knots, kind='quintic',samples_per_seg=CFG["dens_eval"])

    # 5) Metrics per segment + total at COST density (fair comparison)
    Psegs_opt_cost = build_P_segments_from_nodes(Q_knots, internal_opt, dens_eval=CFG["dens_eval_cost"])
    Psegs_cub_cost = build_P_segments_from_spline(Q_knots, kind='cubic',   samples_per_seg=CFG["dens_eval_cost"])
    Psegs_qui_cost = build_P_segments_from_spline(Q_knots, kind='quintic', samples_per_seg=CFG["dens_eval_cost"])

    rows = []
    rows += metrics_rows("optimized", Psegs_opt_cost)
    rows += metrics_rows("cubic",     Psegs_cub_cost)
    rows += metrics_rows("quintic",   Psegs_qui_cost)

    header = "traj_kind,segment_idx,length_m,kappa_mean,kappa_max,kappa_std,turn_sum_rad,n_samples"
    np.savetxt(CFG["csv_metrics"], np.array(rows, dtype=object), fmt="%s",
               delimiter=",", header=header, comments="")
    log(f"[OK] Metrici pe segmente/total (la dens_eval_cost) salvate în {CFG['csv_metrics']}")

    # 6) Plot (uses plot density)
    from mpl_toolkits.mplot3d import Axes3D  # noqa

    def concat_segments(Psegs):
        parts = []
        for i, P in enumerate(Psegs):
            if i == 0:
                parts.append(P)
            else:
                parts.append(P[1:])
        return np.vstack(parts)

    P_cub_plot = concat_segments(Psegs_cub_plot)
    P_qui_plot = concat_segments(Psegs_qui_plot)

    fig = plt.figure(figsize=(9.2,6.6))
    ax  = fig.add_subplot(111, projection='3d')

    l_o,  = ax.plot(P_opt_plot[:,0], P_opt_plot[:,1], P_opt_plot[:,2], label="Optimizată (nodes, min L)", linewidth=2.8, color="green")
    l_c,  = ax.plot(P_cub_plot[:,0], P_cub_plot[:,1], P_cub_plot[:,2], label="Spline cubică (din CSV)", linewidth=2.0, color="tab:orange")
    l_q,  = ax.plot(P_qui_plot[:,0], P_qui_plot[:,1], P_qui_plot[:,2], label="Spline quintică (din CSV)", linewidth=2.0, color="tab:purple")

    # Targets + numbers + robot poses only at targets
    P_targets = np.array([tcp_pos(q) for q in Q_knots])
    scat = ax.scatter(P_targets[:,0], P_targets[:,1], P_targets[:,2], s=40, marker="o", label="Ținte CSV", depthshade=False)
    for idx, p in enumerate(P_targets, start=1):
        ax.text(p[0], p[1], p[2], f"{idx}", fontsize=9, color="black", ha="center", va="bottom")
    for q in Q_knots:
        draw_robot(ax, q, color=CFG["plot"]["robot_color"], alpha=0.9, lw=2.0)

    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
    ax.set_title("Traiectorii: Optimized=VERDE; Cubică & Quintică — cost la dens_eval_cost; plot la dens_eval")
    plt.tight_layout(); set_axes_equal(ax)

    # toggle
    rax = fig.add_axes([0.02, 0.55, 0.26, 0.22])
    labels = ("Optimizată", "Spline cubică", "Spline quintică", "Ținte")
    visibility = [True, True, True, True]
    check = CheckButtons(rax, labels, visibility)
    artists = {"Optimizată":[l_o], "Spline cubică":[l_c], "Spline quintică":[l_q], "Ținte":[scat]}

    def func(label):
        for art in artists[label]:
            v = art.get_visible()
            art.set_visible(not v)
        fig.canvas.draw_idle()
    check.on_clicked(func)

    plt.savefig("traj_nodes_len_only_open_multiseg_metrics_trace_convergence.png", dpi=200)
    # plt.show()  # enable if running locally with a display
    if CFG.get("show_plot", True):
        try:
            plt.show()      # afișează fereastra interactivă
        except Exception as e:
            log(f"[plot] Nu pot afișa fereastra: {e}. Am salvat PNG-ul.")
    else:
         plt.close(fig)


    # 7) Export optimized internal nodes (deg)
    rows_nodes = []
    for s in range(internal_opt.shape[0]):
        for j in range(internal_opt.shape[1]):
            rows_nodes.append([s, j] + list(np.rad2deg(internal_opt[s, j])))
    rows_nodes = np.array(rows_nodes, dtype=float) if rows_nodes else np.zeros((0,8))
    header_nodes = "segment_idx,node_idx,q1_deg,q2_deg,q3_deg,q4_deg,q5_deg,q6_deg"
    np.savetxt("optimized_internal_nodes_deg.csv", rows_nodes, fmt="%.6f", delimiter=",", header=header_nodes, comments="")
    log("[OK] Noduri interne optimizate salvate în optimized_internal_nodes_deg.csv")

    # 8) Optional length convergence table
    if CFG["run_length_convergence"]:
        run_length_convergence_table(
            Q_knots=Q_knots,
            internal_nodes=internal_opt,
            dens_list=CFG["convergence_dens_list"],
            tol_mm=CFG["length_tol_mm"],
            out_csv="length_convergence.csv"
        )

    log("Gata.")

# =============== Entry ===============
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("Oprit de la tastatură (Ctrl+C).")
        sys.exit(1)
