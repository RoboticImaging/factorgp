#!/usr/bin/env python3
"""
Compare FactorGP's uncertainty calibration with noise_var fixed (the
original behaviour) vs. learned via a decoupled M-step (see
fgp.graph_learning.learn_graph_structure).

Fits FGP exactly twice on the identical fixed random dataset (reusing the
machinery from fixed_sampling_srtm.py) — noise_var held fixed at its init
value, and noise_var learned — and evaluates the particle-ensemble
predictive variance (the path actually used everywhere else in the
codebase, i.e. after FGPModel.finalize()) both ways.

Usage
-----
    python test_fgp_calibration.py --env N17E073 --samples 700
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree
from skimage import transform

from fixed_sampling_srtm import (
    _HERE, ENV_CONFIG, TASK_EXTENT, ENV_EXTENT, EVAL_GRID,
    NOISE_SCALE, SENSING_RATE, Sonar, Evaluator, _make_fgp,
)
from eval_utils import compute_nlpd, compute_standardized_mse


def load_sensor(env_name):
    img_path = os.path.join(_HERE, ".", "data", "srtm", f"{env_name}.jpg")
    image = Image.open(img_path).convert("L")
    arr   = np.array(image).astype(np.float64)
    env   = transform.resize(arr, (arr.shape[0] // 10, arr.shape[1] // 10))
    return Sonar(rate=SENSING_RATE, env=env, env_extent=ENV_EXTENT,
                 noise_scale=NOISE_SCALE)


RATIO_PERCENTILES = (10, 25, 50, 75, 90, 95, 99)

# Reference values from a fixed_sampling_srtm.py run (print_results_table
# output) — pasted in rather than re-fit here, so keep these matched to the
# --env/--samples you actually ran when reading the comparison bar chart.
BASELINE_RESULTS = {
    "Stationary": dict(rmse=7.7809, smse=0.0255, grmse=6.5130, ssim3=0.8387, nlpd=3.4174, vmse=0.9061),
    "DKL":        dict(rmse=7.1565, smse=0.0216, grmse=5.9301, ssim3=0.8680, nlpd=3.1622, vmse=0.9518),
    "AK":         dict(rmse=7.8459, smse=0.0259, grmse=6.4232, ssim3=0.8395, nlpd=3.3072, vmse=0.8328),
}


def calibration_row(label, mean, std, gt_2d):
    mean_2d = mean.reshape(EVAL_GRID)
    std_2d  = std.reshape(EVAL_GRID)
    rmse    = float(np.sqrt(np.mean((mean_2d - gt_2d) ** 2)))
    nlpd    = compute_nlpd(mean_2d, std_2d, gt_2d)
    vmse    = compute_standardized_mse(mean_2d, std_2d, gt_2d)

    # Per-pixel z^2 = error^2 / var — VMSE is just mean(z^2). Look at the full
    # distribution to tell "uniformly overconfident" apart from "a handful of
    # near-zero-variance pixels blowing up the mean".
    var    = np.square(std_2d)
    z2     = np.square(mean_2d - gt_2d) / var
    pcts   = np.percentile(z2.ravel(), RATIO_PERCENTILES)
    ratio_pcts = dict(zip(RATIO_PERCENTILES, pcts))

    return dict(label=label, rmse=rmse, nlpd=nlpd, vmse=vmse,
                mean_std=float(std_2d.mean()), min_std=float(std_2d.min()),
                max_std=float(std_2d.max()), median_z2=float(np.median(z2)),
                ratio_pcts=ratio_pcts)


def spatial_diagnostics(label, mean_2d, std_2d, gt_2d, xs, eval_inputs):
    """Check whether the worst-calibrated pixels (top-10% z^2) cluster in
    regions of sparse training coverage or of rough (high-gradient) terrain.
    """
    var = np.square(std_2d)
    z2  = (np.square(mean_2d - gt_2d) / var).ravel()

    tree = cKDTree(xs)
    nn_dist, _ = tree.query(eval_inputs, k=1)

    gx, gy   = np.gradient(gt_2d)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2).ravel()

    log_z2    = np.log1p(z2)
    corr_dist = float(np.corrcoef(log_z2, nn_dist)[0, 1])
    corr_grad = float(np.corrcoef(log_z2, grad_mag)[0, 1])

    thresh    = np.percentile(z2, 90)
    tail_mask = z2 >= thresh

    return dict(
        label=label, corr_dist=corr_dist, corr_grad=corr_grad,
        n_tail=int(tail_mask.sum()),
        tail_nn_dist=float(nn_dist[tail_mask].mean()),
        rest_nn_dist=float(nn_dist[~tail_mask].mean()),
        tail_grad=float(grad_mag[tail_mask].mean()),
        rest_grad=float(grad_mag[~tail_mask].mean()),
    )


def plot_calibration_heatmaps(env_name, rows, gt_2d, xs, out_path):
    """Presentation figure: for each (label, mean_2d, std_2d) in `rows`, plot
    terrain, local roughness |grad(gt)|, predictive std, and the per-pixel
    calibration ratio log(1+z^2) side by side — visualizes whether
    miscalibration tracks terrain roughness.
    """
    # Still used for the corr(log(1+z²), |∇gt|) annotation, just not plotted
    # as its own panel.
    gx, gy   = np.gradient(gt_2d)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)

    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 5 * n_rows),
                             constrained_layout=True, squeeze=False)
    fig.suptitle(f"{env_name}  —  calibration heatmaps  (N = {len(xs)})",
                 fontsize=13)

    for row_idx, (label, mean_2d, std_2d) in enumerate(rows):
        var = np.square(std_2d)
        z2  = np.square(mean_2d - gt_2d) / var
        log_z2 = np.log1p(z2)
        corr_grad = float(np.corrcoef(log_z2.ravel(), grad_mag.ravel())[0, 1])
        rmse = float(np.sqrt(np.mean((mean_2d - gt_2d) ** 2)))

        # The row label goes on the y-axis, not folded into any panel title.
        panels = [
            (mean_2d, "viridis", f"Predictive mean\nRMSE = {rmse:.3f}", "elevation"),
            (std_2d,  "viridis", "Predictive std",         "std"),
            (log_z2,  "inferno", "Calibration: log(1+z²)", "log(1+z²)"),
        ]
        for col_idx, (vals, cmap, title, cb_label) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            im = ax.imshow(vals, origin="lower", extent=TASK_EXTENT, cmap=cmap,
                           aspect="equal")
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.set_label(cb_label, fontsize=8)
            cb.ax.tick_params(labelsize=7)
            ax.scatter(xs[:, 0], xs[:, 1], c="white", s=4, alpha=0.5, linewidths=0)
            ax.tick_params(labelsize=7)
            ax.set_title(title, fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(label, fontsize=10, fontweight="bold")

        axes[row_idx, 2].text(
            0.02, 0.02, f"corr(log(1+z²), |∇gt|) = {corr_grad:.3f}",
            transform=axes[row_idx, 2].transAxes, fontsize=8, color="white",
            bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.6))

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Figure saved → {out_path}")
    plt.close(fig)


def run_ablation(logit_init, node_prior_lam, log_kappa_mean, seed,
                 xs, ys, evaluator, gt_2d):
    """Fit FGP exactly twice on the identical dataset — noise_var fixed vs.
    learned via the decoupled M-step — and return each run's
    particle-ensemble calibration_row, spatial_diagnostics, (mean_2d, std_2d)
    predictions, and noise_var trajectory (iteration, noise_var)."""
    results = {}
    for learn_noise in (False, True):
        tag = "learned" if learn_noise else "fixed"
        print(f"\n{'='*60}\nFitting FGP with noise_var {tag}\n{'='*60}")
        torch.manual_seed(seed)
        model = _make_fgp(logit_init, node_prior_lam, log_kappa_mean,
                          learn_noise=learn_noise)(xs, ys)
        model.optimize(verbose=True)
        model.finalize()
        mean, std = model(evaluator.eval_inputs)
        mean_2d, std_2d = mean.reshape(EVAL_GRID), std.reshape(EVAL_GRID)

        row     = calibration_row(tag, mean, std, gt_2d)
        spatial = spatial_diagnostics(tag, mean_2d, std_2d, gt_2d, xs, evaluator.eval_inputs)
        traj    = [(snap[0], snap[4]) for snap in model._last_snapshots]

        results[learn_noise] = dict(row=row, spatial=spatial,
                                    mean_2d=mean_2d, std_2d=std_2d, traj=traj)
    return results[False], results[True]


def plot_calibration_bars(env_name, fgp_label, fgp_row, fgp_color, out_path,
                          baseline_results=BASELINE_RESULTS):
    """Bar chart: NLPD and VMSE across the FITC baselines (reference values
    from a fixed_sampling_srtm.py run) plus one FGP condition
    (particle-ensemble path — the model actually used in the real pipeline).
    """
    entries = [(name, r["nlpd"], r["vmse"], color) for name, r, color in (
        ("Stationary", baseline_results["Stationary"], "tab:orange"),
        ("DKL",        baseline_results["DKL"],        "tab:green"),
        ("AK",         baseline_results["AK"],          "tab:purple"),
    )]
    entries.append((fgp_label, fgp_row["nlpd"], fgp_row["vmse"], fgp_color))

    labels     = [e[0] for e in entries]
    nlpd_vals  = [e[1] for e in entries]
    vmse_vals  = [e[2] for e in entries]
    bar_colors = [e[3] for e in entries]

    fig, axes = plt.subplots(1, 2, figsize=(2.6 * len(entries), 5),
                             constrained_layout=True)
    fig.suptitle(f"{env_name}  —  calibration: baselines vs. FGP  [{fgp_label}]",
                 fontsize=13)

    for ax, vals, title in zip(axes, (nlpd_vals, vmse_vals), ("NLPD", "VMSE")):
        bars = ax.bar(labels, vals, color=bar_colors, width=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}",
                   ha="center", va="bottom", fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, max(vals) * 1.2)
        ax.tick_params(labelsize=8, axis="x")
        ax.tick_params(labelsize=9, axis="y")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Figure saved → {out_path}")
    plt.close(fig)


def plot_noise_trajectory(env_name, traj, label, color, out_path):
    """Line plot of noise_var vs. SVGD iteration for one condition — shows
    whether the M-step has plateaued by the end of the run or was still
    moving (i.e. whether more iterations would likely help further)."""
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    fig.suptitle(f"{env_name}  —  noise_var trajectory during SVGD  [{label}]",
                 fontsize=13)

    its, vals = zip(*traj)
    ax.plot(its, vals, color=color, marker="o", markersize=4,
           linewidth=2, label=label)

    ax.set_xlabel("SVGD iteration", fontsize=10)
    ax.set_ylabel("noise_var (normalised y-space)", fontsize=10)
    ax.tick_params(labelsize=9)
    ax.legend(fontsize=9, frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Figure saved → {out_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="N17E073", choices=list(ENV_CONFIG))
    parser.add_argument("--samples", type=int, default=700)
    args = parser.parse_args()

    logit_init, node_prior_lam, log_kappa_mean, seed = ENV_CONFIG[args.env]

    print(f"Loading {args.env} (seed={seed}) …")
    sensor = load_sensor(args.env)

    sample_rng = np.random.RandomState(seed)
    xs = np.column_stack((
        sample_rng.uniform(TASK_EXTENT[0], TASK_EXTENT[1], args.samples),
        sample_rng.uniform(TASK_EXTENT[2], TASK_EXTENT[3], args.samples),
    ))
    ys = sensor.sense(states=xs, rng=sample_rng).reshape(-1, 1)

    evaluator = Evaluator(sensor=sensor, task_extent=TASK_EXTENT, eval_grid=EVAL_GRID)
    gt_2d     = evaluator.eval_outputs.reshape(EVAL_GRID)

    off, on = run_ablation(logit_init, node_prior_lam, log_kappa_mean, seed,
                           xs, ys, evaluator, gt_2d)

    cw = 10
    nw = 14
    hdr = (f"  {'Variance source':<{nw}} {'RMSE':>{cw}} {'NLPD':>{cw}} "
          f"{'VMSE(mean)':>{cw}} {'z^2 median':>{cw}} {'mean std':>{cw}}")
    bar = "=" * len(hdr)
    print(f"\n{bar}")
    print(f"  FGP calibration — {args.env}  (N = {args.samples})")
    print(bar)
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in (off['row'], on['row']):
        print(f"  {r['label']:<{nw}} {r['rmse']:>{cw}.4f} {r['nlpd']:>{cw}.4f} "
              f"{r['vmse']:>{cw}.4f} {r['median_z2']:>{cw}.4f} {r['mean_std']:>{cw}.4f}")
    print()
    print("  VMSE(mean) vs. z^2 median: if mean >> median, a small number of "
          "near-zero-variance pixels are dominating the mean rather than the "
          "model being uniformly overconfident everywhere.")

    print(f"\n  Per-pixel z^2 = error^2/var — percentile breakdown:")
    pw = 9
    pct_hdr = "  " + f"{'Variance source':<{nw}} " + " ".join(f"{'p'+str(p):>{pw}}" for p in RATIO_PERCENTILES)
    print(pct_hdr)
    print("  " + "-" * (len(pct_hdr) - 2))
    for r in (off['row'], on['row']):
        vals = " ".join(f"{r['ratio_pcts'][p]:>{pw}.3f}" for p in RATIO_PERCENTILES)
        print(f"  {r['label']:<{nw}} {vals}")

    print(f"\n  std range — fixed: [{off['row']['min_std']:.4f}, {off['row']['max_std']:.4f}]"
          f"   learned: [{on['row']['min_std']:.4f}, {on['row']['max_std']:.4f}]")

    print(f"\n{bar}")
    print(f"  Spatial correlates of miscalibration (top-10% z^2 tail vs. rest)")
    print(bar)
    print(f"  {'Variance source':<{nw}} {'corr(dist)':>{cw}} {'corr(grad)':>{cw}}")
    print("  " + "-" * (nw + 2 * cw + 3))
    for s in (off['spatial'], on['spatial']):
        print(f"  {s['label']:<{nw}} {s['corr_dist']:>{cw}.4f} {s['corr_grad']:>{cw}.4f}")
    print()
    print(f"  {'Variance source':<{nw}} {'tail NN-dist':>{cw}} {'rest NN-dist':>{cw}} "
          f"{'tail grad':>{cw}} {'rest grad':>{cw}}")
    print("  " + "-" * (nw + 4 * cw + 5))
    for s in (off['spatial'], on['spatial']):
        print(f"  {s['label']:<{nw}} {s['tail_nn_dist']:>{cw}.4f} {s['rest_nn_dist']:>{cw}.4f} "
              f"{s['tail_grad']:>{cw}.4f} {s['rest_grad']:>{cw}.4f}")
    print()
    print("  corr(dist)/corr(grad): correlation of log(1+z^2) with distance to the "
          "nearest training point / local |grad(gt)| (terrain roughness).")
    print("  tail = worst-calibrated 10% of pixels by z^2, rest = remaining 90%.")
    print("  tail NN-dist >> rest NN-dist  => miscalibration tracks sparse coverage.")
    print("  tail grad     >> rest grad     => miscalibration tracks rough terrain "
          "the grid can't represent.")

    # --- Presentation figures: separate before/after wherever the plot
    #     previously combined the two conditions into one figure ---
    conditions = [
        ("before", "Fixed noise (before)",  off, "tab:gray"),
        ("after",  "Learned noise (after)", on,  "tab:blue"),
    ]

    for tag, label, result, color in conditions:
        out_heatmap = os.path.join(
            _HERE, f"fgp_calibration_heatmaps_{args.env}_n{args.samples}_lambda_{tag}.png")
        plot_calibration_heatmaps(
            args.env, [(label, result['mean_2d'], result['std_2d'])],
            gt_2d, xs, out_heatmap,
        )

        out_bars = os.path.join(
            _HERE, f"fgp_noise_ablation_{args.env}_n{args.samples}_lambda_{tag}.png")
        plot_calibration_bars(args.env, label, result['row'], color, out_bars)

        out_traj = os.path.join(
            _HERE, f"fgp_noise_trajectory_{args.env}_n{args.samples}_lambda_{tag}.png")
        plot_noise_trajectory(args.env, result['traj'], label, color, out_traj)


if __name__ == "__main__":
    main()
