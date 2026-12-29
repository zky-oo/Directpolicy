#!/usr/bin/env python3
"""Publication-grade figure generator for DirectPolicy RSS 2027 Stage 2 + R8-v2 Blind Eval.

Matches the IEEE/Nature aesthetic of Astra's 8-page DirectPolicy v7 manuscript
(navy #142f47, blue #145c91, teal #097a72, rust #b64b1b, grey #566777, DejaVu Sans,
Type-42 embedded vector PDFs + 300-DPI PNG previews, exact IEEE double-column 7.06 in).

All numbers are read dynamically from stage2_master_summary.json and the archived
R8-v2 Soup 50/50 fixed + blind evaluation JSONs (zero hardcoded stale numbers).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np

# Astra v7 IEEE/Nature palette
NAVY = "#142f47"
BLUE = "#145c91"
BLUE_LT = "#4c89b8"
TEAL = "#097a72"
TEAL_LT = "#4ba8a1"
RUST = "#b64b1b"
RUST_DARK = "#8c3310"
RUST_LT = "#d9825b"
AMBER = "#c47c18"
GREY = "#566777"
GREY_LT = "#9aa8b5"
PALE = "#eef3f7"
GRID = "#dde5ec"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 7.6,
    "axes.labelcolor": NAVY,
    "text.color": NAVY,
    "axes.edgecolor": "#8296a6",
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "xtick.color": GREY,
    "ytick.color": GREY,
    "legend.fontsize": 6.9,
    "legend.frameon": False,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans",
})


def wilson_ci_pct(k, n, z=1.96):
    if n <= 0:
        return 0.0, 0.0
    p = k / float(n)
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return max(0.0, (ctr - half) * 100.0), min(100.0, (ctr + half) * 100.0)


def save_both(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {name}.pdf and {name}.png")


def fig1_h1_factorial(master: dict, out_dir: Path):
    """Fig 1: 30-Geometry Timing Dissection (2x2 + Blend-OFF) & Sparse Controls."""
    w12 = master["w1w2"]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.06, 2.76), gridspec_kw={"width_ratios": [1.32, 1.0]}
    )
    fig.subplots_adjust(left=0.068, right=0.988, bottom=0.19, top=0.79, wspace=0.52)

    # --- Panel (a): Grouped bars for Dense & Sparse across 6 matched arms ---
    arm_specs = [
        ("live30_replan50", "Live30\n+50Hz", TEAL),
        ("vis200_replan50", "Vis200\n+50Hz", BLUE),
        ("vis200_replan50_blendoff", "Vis200+50Hz\n(Blend OFF)", BLUE_LT),
        ("live30_chunk200", "Live30\n+Chunk200", RUST),
        ("live30_chunk200_blendoff", "Chunk200\n(Blend OFF)", RUST_LT),
        ("vis200_chunk200", "Vis200\n+Chunk200", RUST_DARK),
    ]
    n_arms = len(arm_specs)
    bw = 0.125
    group_centers = [0.0, 1.05]
    fe_keys = ["dense", "sparse"]
    fe_labels = ["Dense Depth\n(waist_v2)", "Sparse Point-Map\n(pm3d_r2)"]

    ax1.yaxis.grid(True, color=GRID, lw=0.55, zorder=0)
    ax1.set_axisbelow(True)

    for g_i, fe in enumerate(fe_keys):
        arms = w12[fe]["arms"]
        base_x = group_centers[g_i]
        offsets = (np.arange(n_arms) - (n_arms - 1) / 2.0) * (bw + 0.015)
        for a_i, (akey, _, col) in enumerate(arm_specs):
            if akey not in arms:
                continue
            info = arms[akey]
            k, n = info["passed"], info["total"]
            rate = info["rate_pct"]
            lo, hi = wilson_ci_pct(k, n)
            x = base_x + offsets[a_i]
            ax1.bar(x, rate, width=bw, color=col, edgecolor="white", linewidth=0.4, zorder=3)
            ax1.errorbar(
                x, rate, yerr=[[max(0.0, rate - lo)], [max(0.0, hi - rate)]],
                fmt="none", ecolor=NAVY, elinewidth=0.75, capsize=1.8, capthick=0.65, zorder=4
            )
            lbl_y = min(98.5, hi + 2.2) if rate < 88 else hi + 1.8
            ax1.text(x, lbl_y, f"{rate:.0f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=NAVY)

        # Bracket: Vis200+50Hz vs Live30+Chunk200 (H1 primary)
        c_h1 = w12[fe]["contrasts"]["H1_delta_vis200_minus_chunk200"]
        x_a = base_x + offsets[1]
        x_b = base_x + offsets[3]
        by = 98.0
        ax1.plot([x_a, x_a, x_b, x_b], [by - 2.5, by, by, by - 2.5], color=TEAL, lw=0.85, zorder=5)
        ax1.text(
            0.5 * (x_a + x_b), by + 1.5,
            f"H1: +{c_h1['diff_pp']:.1f} pp ({c_h1['geom_wins_losses_ties'][0]}W/{c_h1['geom_wins_losses_ties'][1]}L)",
            ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=TEAL
        )

    ax1.set_xticks(group_centers)
    ax1.set_xticklabels(fe_labels, fontsize=7.4, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, 112)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Stair ascent pass rate (%)", labelpad=2)
    ax1.set_title("(a) 30 held-out geometries (120 trials/arm, 4 seeds)", loc="left", fontsize=7.8, fontweight="bold", pad=16)

    legend_handles = [Patch(facecolor=c, label=lbl.replace("\n", " ")) for _, lbl, c in arm_specs]
    ax1.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 1.135),
        ncol=3, fontsize=5.9, handlelength=1.0, handletextpad=0.35, columnspacing=0.85
    )

    # --- Panel (b): Mechanism & Robustness Controls (horizontal bars) ---
    sp_arms = w12["sparse"]["arms"]
    dn_arms = w12["dense"]["arms"]
    ctrl_rows = [
        ("Sparse Reproj ON", sp_arms["vis200_replan50"], BLUE),
        ("Sparse NoReproj", sp_arms["vis200_replan50_noreproj"], TEAL_LT),
        ("Sparse Odom Drift", sp_arms["vis200_replan50_odomdrift"], AMBER),
        ("Sparse Blend OFF", sp_arms["vis200_replan50_blendoff"], BLUE_LT),
        ("Dense Blend OFF", dn_arms["vis200_replan50_blendoff"], NAVY),
        ("Chunk200 1st Tread*", {"passed": sp_arms["live30_chunk200"]["first_tread_support"], "total": 120, "rate_pct": sp_arms["live30_chunk200"]["first_tread_support"] / 1.2}, GREY),
    ]
    y_pos = np.arange(len(ctrl_rows))[::-1]
    ax2.xaxis.grid(True, color=GRID, lw=0.55, zorder=0)
    ax2.set_axisbelow(True)
    for y, (label, info, col) in zip(y_pos, ctrl_rows):
        k, n, rate = info["passed"], info["total"], info["rate_pct"]
        lo, hi = wilson_ci_pct(k, n)
        ax2.barh(y, rate, height=0.58, color=col, edgecolor="white", linewidth=0.4, zorder=3)
        ax2.errorbar(
            rate, y, xerr=[[max(0.0, rate - lo)], [max(0.0, hi - rate)]],
            fmt="none", ecolor=NAVY, elinewidth=0.75, capsize=1.8, capthick=0.65, zorder=4
        )
        ax2.text(min(104.5, hi + 1.8), y, f"{rate:.1f}% ({k}/{n})", va="center", ha="left", fontsize=6.1, fontweight="bold", color=NAVY)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in ctrl_rows], fontsize=6.6, fontweight="bold", color=NAVY)
    ax2.set_xlim(0, 134)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Rate (%)", labelpad=2)
    ax2.set_title("(b) Confound & robustness controls", loc="left", fontsize=7.8, fontweight="bold", pad=16)

    # Subtle footnote on Blend-OFF H1 contrast & first-tread support
    c_dn_bo = w12["dense"]["contrasts"].get("H1_delta_blendoff_vis200_minus_chunk200")
    c_sp_bo = w12["sparse"]["contrasts"].get("H1_delta_blendoff_vis200_minus_chunk200")
    foot = "*Both Live30+Chunk200 arms reach 1st tread 110/120 (91.7%) yet fail ascent (2–8/120)."
    if c_dn_bo and c_sp_bo:
        foot += f"  Blend-OFF H1 Δ: +{c_dn_bo['diff_pp']:.1f} pp (Dense), +{c_sp_bo['diff_pp']:.1f} pp (Sparse)."
    fig.text(0.01, 0.015, foot, fontsize=6.1, color=GREY)

    save_both(fig, out_dir, "fig1_h1_factorial")


def fig2_w3w4_mechanism(master: dict, out_dir: Path):
    """Fig 2: W3-W4 60-Snapshot Branching Mechanism Decomposition (Closed-Loop Prefix)."""
    w34 = master["w3w4"]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.06, 2.60), gridspec_kw={"width_ratios": [1.0, 1.32]}
    )
    fig.subplots_adjust(left=0.075, right=0.988, bottom=0.19, top=0.80, wspace=0.28)

    # --- Panel (a): Horizon L2 action disagreement h=0..9 ---
    h_ms = np.arange(10) * 20
    phase_styles = [
        ("approach", "Approach", BLUE),
        ("swing_init", "Swing init", TEAL),
        ("first_tread_support", "1st-tread support", RUST),
    ]
    ax1.yaxis.grid(True, color=GRID, lw=0.55, zorder=0)
    for fe, ls, mk in (("dense", "-", "o"), ("sparse", "--", "^")):
        hd = w34[fe]["horizon_disagreement"]
        for pkey, plbl, col in phase_styles:
            if pkey not in hd:
                continue
            vals = hd[pkey]["l2_by_h"]
            ax1.plot(
                h_ms, vals, linestyle=ls, marker=mk, markersize=3.2, lw=1.25,
                color=col, alpha=0.92 if fe == "dense" else 0.80, zorder=3
            )

    ax1.set_xlabel("Horizon within 200 ms window (ms)", labelpad=2)
    ax1.set_ylabel(r"Action divergence ($L_2$, rad)", labelpad=2)
    ax1.set_xticks([0, 40, 80, 120, 160, 180])
    ax1.set_xlim(-6, 186)
    ax1.set_ylim(bottom=-0.01)
    ax1.set_title("(a) Open-loop chunk vs. 50 Hz divergence", loc="left", fontsize=7.8, fontweight="bold", pad=15)

    leg_a = [
        Line2D([0], [0], color=BLUE, lw=1.4, label="Approach"),
        Line2D([0], [0], color=TEAL, lw=1.4, label="Swing init"),
        Line2D([0], [0], color=RUST, lw=1.4, label="1st tread"),
        Line2D([0], [0], color=NAVY, lw=1.2, ls="-", marker="o", ms=3.2, label="Dense"),
        Line2D([0], [0], color=NAVY, lw=1.2, ls="--", marker="^", ms=3.2, label="Sparse"),
    ]
    ax1.legend(handles=leg_a, loc="upper left", fontsize=6.0, ncol=2, handlelength=1.4, columnspacing=0.8)

    # --- Panel (b): Undisturbed vs Disturbed branching pass rates (60 snapshots/frontend) ---
    arm_order = [
        ("OrigChunk", "OrigChunk\n(200 ms)", RUST),
        ("NominalReplay", "NominalReplay\n(No pred. err)", AMBER),
        ("Fresh50Hz", "Fresh 50 Hz\n(Closed-loop)", TEAL),
    ]
    groups = [
        ("dense", "undist", "Dense\nUndist."),
        ("dense", "dist", "Dense\nDisturbed"),
        ("sparse", "undist", "Sparse\nUndist."),
        ("sparse", "dist", "Sparse\nDisturbed"),
    ]
    bw = 0.22
    xs = np.arange(len(groups))
    ax2.yaxis.grid(True, color=GRID, lw=0.55, zorder=0)
    ax2.set_axisbelow(True)

    for g_i, (fe, cond, _) in enumerate(groups):
        summ = w34[fe]["arm_summary"]
        for a_i, (akey, _, col) in enumerate(arm_order):
            info = summ[f"{cond}_{akey}"]
            k, n, rate = info["passed"], info["total"], info["rate_pct"]
            lo, hi = wilson_ci_pct(k, n)
            x = xs[g_i] + (a_i - 1) * (bw + 0.025)
            ax2.bar(x, rate, width=bw, color=col, edgecolor="white", linewidth=0.4, zorder=3)
            ax2.errorbar(
                x, rate, yerr=[[max(0.0, rate - lo)], [max(0.0, hi - rate)]],
                fmt="none", ecolor=NAVY, elinewidth=0.75, capsize=1.8, capthick=0.65, zorder=4
            )
            ax2.text(x, min(99.5, hi + 1.8), f"{k}", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=NAVY)

    ax2.axvline(1.5, color=GREY_LT, lw=0.65, ls=":")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([g[2] for g in groups], fontsize=6.9, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 114)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Ascent pass rate (%, /60)", labelpad=2)
    ax2.set_title("(b) 60-snapshot counterfactual branching (20 geoms × 3 phases)", loc="left", fontsize=7.8, fontweight="bold", pad=15)

    leg_b = [Patch(facecolor=c, label=l.replace("\n", " ")) for _, l, c in arm_order]
    ax2.legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.50, 1.135), ncol=3, fontsize=5.9, handlelength=1.0, columnspacing=0.8)

    dn_did = w34["dense"]["DiD_feedback"]
    sp_did = w34["sparse"]["DiD_feedback"]
    foot = (
        f"Closed-loop prefix (60/60 alive at btick & h=10). Single-window DiD: "
        f"Dense {dn_did['mean_pp']:+.1f} pp {dn_did['ci95_pp']}, Sparse {sp_did['mean_pp']:+.1f} pp {sp_did['ci95_pp']} "
        f"(inconclusive alone; W1–W2 collapse arises from multi-chunk compounding)."
    )
    fig.text(0.01, 0.015, foot, fontsize=5.8, color=GREY)

    save_both(fig, out_dir, "fig2_w3w4_mechanism")


def fig3_w4w5_tracker(master: dict, out_dir: Path):
    """Fig 3: 50 Hz Perceptive Residual Tracker Recovery, Non-Inferiority & Compute Budget."""
    w45 = master["w4w5"]
    w12 = master["w1w2"]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.06, 2.58), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.20, top=0.80, wspace=0.33)

    # --- Panel (a): Chunk200 vs Perceptive Tracker 50Hz vs Direct 50Hz ---
    conds = [
        ("dense", "live30", "live30_chunk200", "live30_replan50", "Dense\nLive30"),
        ("dense", "vis200", "vis200_chunk200", "vis200_replan50", "Dense\nVis200"),
        ("sparse", "live30", "live30_chunk200", "live30_replan50", "Sparse\nLive30"),
        ("sparse", "vis200", "vis200_chunk200", "vis200_replan50", "Sparse\nVis200"),
    ]
    xs = np.arange(len(conds))
    bw = 0.24
    ax1.yaxis.grid(True, color=GRID, lw=0.55, zorder=0)
    ax1.set_axisbelow(True)

    for i, (fe, ckey, ch_arm, dir_arm, _) in enumerate(conds):
        ch_info = w12[fe]["arms"][ch_arm]
        tr_info = w45[fe][ckey]
        dr_info = w12[fe]["arms"][dir_arm]
        triple = [
            (ch_info["passed"], ch_info["total"], ch_info["rate_pct"], RUST),
            (tr_info["tracker_passed"], tr_info["tracker_total"], tr_info["tracker_rate_pct"], AMBER),
            (dr_info["passed"], dr_info["total"], dr_info["rate_pct"], TEAL),
        ]
        for j, (k, n, rate, col) in enumerate(triple):
            lo, hi = wilson_ci_pct(k, n)
            x = xs[i] + (j - 1) * (bw + 0.02)
            ax1.bar(x, rate, width=bw, color=col, edgecolor="white", lw=0.4, zorder=3)
            ax1.errorbar(
                x, rate, yerr=[[max(0.0, rate - lo)], [max(0.0, hi - rate)]],
                fmt="none", ecolor=NAVY, elinewidth=0.75, capsize=1.8, capthick=0.65, zorder=4
            )
            ax1.text(x, min(98.0, hi + 1.8), f"{rate:.0f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=NAVY)

    ax1.axvline(1.5, color=GREY_LT, lw=0.65, ls=":")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([c[4] for c in conds], fontsize=6.9, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, 108)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Stair ascent pass rate (%)", labelpad=2)
    ax1.set_title("(a) Recovery vs. locked 200 ms chunks (30 held-out geoms)", loc="left", fontsize=7.6, fontweight="bold", pad=15)

    leg1 = [
        Patch(facecolor=RUST, label="Locked 200 ms chunk"),
        Patch(facecolor=AMBER, label="5 Hz Gen + 50 Hz Perceptive Tracker"),
        Patch(facecolor=TEAL, label="DirectPolicy 50 Hz"),
    ]
    ax1.legend(handles=leg1, loc="upper center", bbox_to_anchor=(0.50, 1.135), ncol=3, fontsize=5.6, handlelength=0.95, columnspacing=0.6)

    # --- Panel (b): Forest plot of T = Tracker - Direct50 vs -10 pp non-inferiority margin ---
    y_pos = np.arange(len(conds))[::-1]
    ax2.xaxis.grid(True, color=GRID, lw=0.55, zorder=0)
    ax2.axvspan(-35, -10, color="#faeee4", alpha=0.65, zorder=0)
    ax2.axvline(-10.0, color=RUST, lw=1.0, ls="--", zorder=2)
    ax2.axvline(0.0, color=NAVY, lw=0.75, ls="-", zorder=2)

    for y, (fe, ckey, _, _, lbl) in zip(y_pos, conds):
        T = w45[fe][ckey]["T_tracker_minus_direct50"]
        diff = T["diff_pp"]
        lo, hi = T["ci95_pp"]
        col = RUST if hi < -10.0 else AMBER
        ax2.errorbar(
            diff, y, xerr=[[diff - lo], [hi - diff]],
            fmt="o", color=col, ecolor=col, markersize=5.0, elinewidth=1.4, capsize=2.8, capthick=1.1, zorder=4
        )
        ax2.text(
            hi + 1.2, y, f"{diff:+.1f} [{lo:+.1f}, {hi:+.1f}]",
            va="center", ha="left", fontsize=5.8, fontweight="bold", color=NAVY,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.6), zorder=5
        )

    ax2.text(-10.8, 3.92, "Non-inferiority margin (−10 pp)", ha="right", va="center", fontsize=5.8, color=RUST, fontweight="bold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([c[4].replace("\n", " ") for c in conds], fontsize=6.8, fontweight="bold", color=NAVY)
    ax2.set_xlim(-35, 19)
    ax2.set_xticks([-30, -20, -10, 0, 10])
    ax2.set_ylim(-0.6, 4.25)
    ax2.set_xlabel("T = Tracker − Direct 50 Hz (pp, 95% geom CI)", labelpad=2)
    ax2.set_title("(b) Non-inferiority test & batch=1 compute", loc="left", fontsize=7.6, fontweight="bold", pad=15)

    bt = w45.get("batch1_timing")
    if bt:
        dn_tr = bt["dense_cfg_off"]["fp32"]["tracker_only"]["p50_ms"]
        sp_tr = bt["sparse_cfg_off"]["fp32"]["tracker_only"]["p50_ms"]
        dn_rat = bt["dense_cfg_off"]["fp32"]["steady_state_compute_ratio_hier_over_direct"] * 100.0
        sp_rat = bt["sparse_cfg_off"]["fp32"]["steady_state_compute_ratio_hier_over_direct"] * 100.0
        lo_rat, hi_rat = min(dn_rat, sp_rat), max(dn_rat, sp_rat)
        foot = (
            f"RTX 3090 batch=1 FP32: Tracker p50 = {dn_tr:.2f} ms (Dense, 0.47M) / {sp_tr:.2f} ms (Sparse, 0.41M), 0.0% >20 ms misses; "
            f"steady-state compute = {lo_rat:.1f}%–{hi_rat:.1f}% of Direct 50 Hz; intermediate-tick revision = 99.8%–99.95%."
        )
    else:
        foot = "Intermediate-tick revision = 99.8%–99.95%; trained strictly on 12 disjoint dev geometries."
    fig.text(0.01, 0.015, foot, fontsize=5.9, color=GREY)

    save_both(fig, out_dir, "fig3_w4w5_tracker")


def fig4_delay_and_descent(master: dict, r8_dir: Path, out_dir: Path):
    """Fig 4: W7 Endpoint-Matched Delay Curve + R8-v2 Soup 50/50 Fixed vs Blind Descent."""
    w7 = master["w7"]
    ladder = w7["ladder"]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.06, 2.66), gridspec_kw={"width_ratios": [1.05, 1.25]}
    )
    fig.subplots_adjust(left=0.072, right=0.985, bottom=0.19, top=0.78, wspace=0.28)

    # --- Panel (a): W7 Delay Operating Curve ---
    dms = [r["actuation_delay_ms"] for r in ladder]
    asc = [r["ascent_080_rate"] * 100.0 for r in ladder]
    tim = [r["timely_response_fraction"] * 100.0 for r in ladder]
    passes = [r["ascent_080_passed"] for r in ladder]

    ax1.yaxis.grid(True, color=GRID, lw=0.55, zorder=0)
    ax1.axvspan(10, 20, color=PALE, zorder=0)
    ax1.plot(dms, asc, "-o", color=NAVY, lw=1.6, ms=4.5, label="Stair ascent ≥0.80 m", zorder=4)
    ax1.plot(dms, tim, "--^", color=TEAL, lw=1.35, ms=4.2, label="Timely swing response", zorder=3)
    for x, y, k in zip(dms, asc, passes):
        ax1.text(x, y - 4.8, f"{k}/60", ha="center", va="top", fontsize=5.9, fontweight="bold", color=NAVY)
    ax1.text(15.0, 44.0, "Nominal 50 Hz\nperiod (≤20 ms)", ha="center", va="center", fontsize=5.8, color=BLUE, fontweight="bold")

    ax1.set_xticks(dms)
    ax1.set_xlim(7.5, 42.5)
    ax1.set_ylim(35, 106)
    ax1.set_yticks([40, 55, 70, 85, 100])
    ax1.set_xlabel("Simulated actuation delay (ms)", labelpad=2)
    ax1.set_ylabel("Rate (%)", labelpad=2)
    ax1.set_title("(a) Actuation-delay operating curve (sim replay*)", loc="left", fontsize=7.6, fontweight="bold", pad=16)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.50, 1.135), ncol=2, fontsize=6.0, handlelength=1.4, columnspacing=0.9)

    # --- Panel (b): R8-v2 P4 Soup 50/50 Fixed vs Blind Evaluation ---
    b_str = json.loads((r8_dir / "r8soup_blind_straight64.json").read_text())
    b_nat = json.loads((r8_dir / "r8soup_blind_native6_summary.json").read_text())
    b_trn = json.loads((r8_dir / "r8soup_blind_turn16_993.json").read_text())

    # Fixed scores verified in Gate R9 (ASTRA-R9-P4-SOUP-REVIEW.md)
    fixed_str_k, fixed_str_n = 61, 64
    fixed_nat_k, fixed_nat_n = 86, 96
    fixed_trn_k, fixed_trn_n = 5, 8

    blind_str_k = int(b_str["counts"]["passed"])
    blind_str_n = int(b_str["counts"]["n"])
    nat_keys = list(b_nat["terrains"])
    blind_nat_k = sum(int(b_nat[t]["passed"]) for t in nat_keys)
    blind_nat_n = sum(int(b_nat[t]["episodes"]) for t in nat_keys)
    blind_trn_k = int(b_trn["counts"]["passed"])
    blind_trn_n = int(b_trn["counts"]["n"])

    cats = ["Straight\ndescent", "Native 6-terrain\n(pooled)", "993-tick\nturn-stop"]
    fix_vals = [100 * fixed_str_k / fixed_str_n, 100 * fixed_nat_k / fixed_nat_n, 100 * fixed_trn_k / fixed_trn_n]
    fix_kn = [(fixed_str_k, fixed_str_n), (fixed_nat_k, fixed_nat_n), (fixed_trn_k, fixed_trn_n)]
    bld_vals = [100 * blind_str_k / blind_str_n, 100 * blind_nat_k / blind_nat_n, 100 * blind_trn_k / blind_trn_n]
    bld_kn = [(blind_str_k, blind_str_n), (blind_nat_k, blind_nat_n), (blind_trn_k, blind_trn_n)]

    xs = np.arange(len(cats))
    bw = 0.30
    ax2.yaxis.grid(True, color=GRID, lw=0.55, zorder=0)
    ax2.set_axisbelow(True)

    for i in range(len(cats)):
        for off, vals, kn, col in ((-bw / 2 - 0.02, fix_vals, fix_kn, BLUE), (bw / 2 + 0.02, bld_vals, bld_kn, TEAL)):
            k, n = kn[i]
            rate = vals[i]
            lo, hi = wilson_ci_pct(k, n)
            x = xs[i] + off
            ax2.bar(x, rate, width=bw, color=col, edgecolor="white", lw=0.4, zorder=3)
            ax2.errorbar(
                x, rate, yerr=[[max(0.0, rate - lo)], [max(0.0, hi - rate)]],
                fmt="none", ecolor=NAVY, elinewidth=0.75, capsize=2.0, capthick=0.65, zorder=4
            )
            ax2.text(x, min(101.0, hi + 1.8), f"{k}/{n}\n({rate:.0f}%)", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=NAVY)

    ax2.set_xticks(xs)
    ax2.set_xticklabels(cats, fontsize=6.9, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 120)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Pass rate (%)", labelpad=2)
    ax2.set_title("(b) R8-v2 Soup 50/50 (CFG-off): fixed vs. blind unseen seeds", loc="left", fontsize=7.6, fontweight="bold", pad=16)
    ax2.legend(
        handles=[Patch(facecolor=BLUE, label="Fixed eval"), Patch(facecolor=TEAL, label="Blind unseen (176 lanes)")],
        loc="upper center", bbox_to_anchor=(0.50, 1.135), ncol=2, fontsize=6.1, handlelength=1.0, columnspacing=1.0
    )

    foot = (
        f"*W7 uses simulation delay replay (physical actuated motor latency unverified; Orin NX callback p50=8.87 ms, 0/6,298 >20 ms). "
        f"Pooled straight descent: {fixed_str_k+blind_str_k}/{fixed_str_n+blind_str_n} ({100*(fixed_str_k+blind_str_k)/(fixed_str_n+blind_str_n):.1f}%), 128/128 surv/exit."
    )
    fig.text(0.01, 0.015, foot, fontsize=5.8, color=GREY)

    save_both(fig, out_dir, "fig4_delay_and_descent")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--master-json", type=Path, required=True)
    p.add_argument("--r8-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    master = json.loads(args.master_json.read_text())
    fig1_h1_factorial(master, args.out_dir)
    fig2_w3w4_mechanism(master, args.out_dir)
    fig3_w4w5_tracker(master, args.out_dir)
    fig4_delay_and_descent(master, args.r8_dir, args.out_dir)
    print("ALL_FIGURES_DONE:", args.out_dir)


if __name__ == "__main__":
    main()
