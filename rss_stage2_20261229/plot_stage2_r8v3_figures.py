#!/usr/bin/env python3
"""Publication figures for unified single-model DirectPolicy-R8 (R8-v3).

All experimental values are read dynamically from --master-json and either
--r8-summary-json (r8v3_paper_numbers.json) or --r8-eval-dir (per-eval JSONs).
The script emits Type-42 vector PDFs and 300-DPI PNG previews at exact IEEE
double-column width (7.06 in), without bottom-footnote or tight-bbox trimming.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# Required IEEE/Nature palette.
NAVY = "#142f47"
BLUE = "#145c91"
TEAL = "#097a72"
RUST = "#b64b1b"
AMBER = "#c47c18"
GREY = "#566777"
PALE = "#eef3f7"
GRID = "#dde5ec"

FIG_WIDTH_IN = 7.06
MODEL_LABEL = "DirectPolicy-R8"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 7.4,
    "axes.labelcolor": NAVY,
    "text.color": NAVY,
    "axes.edgecolor": "#8296a6",
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "xtick.color": GREY,
    "ytick.color": GREY,
    "legend.fontsize": 6.1,
    "legend.frameon": False,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def wilson_ci_pct(k, n, z=1.96):
    if n <= 0:
        return 0.0, 0.0
    p = k / float(n)
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return max(0.0, (ctr - half) * 100.0), min(100.0, (ctr + half) * 100.0)


def rate_kn(k, n):
    return 100.0 * float(k) / float(n) if n > 0 else 0.0


def save_both(fig, out_dir: Path, name: str):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # No bbox_inches='tight': keep the media box at exactly 7.06 in and avoid
    # accidentally trimming bottom labels.
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {name}.pdf and {name}.png")


# ---------------------------------------------------------------------------
# Dynamic data adapters
# ---------------------------------------------------------------------------

def _num(v):
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return float(v)
    return None


def _int(v):
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return int(v)
    if isinstance(v, float) and math.isfinite(v) and abs(v - round(v)) < 1e-9:
        return int(round(v))
    return None


def _direct_counts(d):
    if not isinstance(d, dict):
        return None

    def get_int(keys):
        for key in keys:
            if key in d:
                value = _int(d[key])
                if value is not None:
                    return value
        return None

    passed = get_int(("passed", "pass", "success", "successes", "official_passed",
                      "n_passed", "ascent_080_passed", "passed_count"))
    total = get_int(("n", "total", "total_trials", "episodes", "trials", "count",
                     "lanes", "num_trials", "expected_n", "n_available"))
    if passed is not None and total is not None and total > 0 and 0 <= passed <= total:
        return passed, total
    return None


def _counts_from_obj(obj, category=None):
    if isinstance(obj, str):
        m = re.search(r"(\d+)\s*/\s*(\d+)", obj)
        if m:
            k, n = int(m.group(1)), int(m.group(2))
            if n > 0 and 0 <= k <= n:
                return k, n
        return None
    if isinstance(obj, (list, tuple)) and len(obj) == 2:
        k, n = _int(obj[0]), _int(obj[1])
        if k is not None and n is not None and n > 0 and 0 <= k <= n:
            return k, n
        return None
    if not isinstance(obj, dict):
        return None
    if category == "native6":
        terrains = obj.get("terrains")
        if isinstance(terrains, dict) and terrains:
            k_sum = n_sum = 0
            found = False
            for entry in terrains.values():
                c = _counts_from_obj(entry)
                if c:
                    found = True
                    k_sum += c[0]
                    n_sum += c[1]
            if found and n_sum > 0:
                return k_sum, n_sum
        if isinstance(terrains, list) and terrains:
            k_sum = n_sum = 0
            found = False
            for entry in terrains:
                c = _counts_from_obj(entry)
                if c:
                    found = True
                    k_sum += c[0]
                    n_sum += c[1]
            if found and n_sum > 0:
                return k_sum, n_sum
    for container_key in ("counts", "count", "summary_counts", "pooled"):
        c = obj.get(container_key)
        if isinstance(c, dict):
            count = _direct_counts(c)
            if count:
                return count
    return _direct_counts(obj)


def _arr_kn(info, what="arm"):
    if not isinstance(info, dict):
        raise ValueError(f"missing {what} data")
    c = _counts_from_obj(info)
    if c is None and "counts" in info:
        c = _counts_from_obj(info["counts"])
    if c is None:
        raise ValueError(f"{what} has no dynamic passed/total counts")
    return c


def _classify_category(text):
    s = str(text).lower()
    if "793" in s and "993" not in s:
        return None
    if any(tok in s for tok in ("native6", "native_6", "native 6", "six_terrain",
                                 "6_terrain", "native")):
        return "native6"
    if "straight" in s or "descent" in s:
        return "straight"
    if "turn" in s or "993" in s:
        return "turn993"
    return None


def _mode_from_tokens(tokens):
    for tok in reversed([str(t) for t in tokens]):
        s = tok.lower()
        if "blind" in s or "unseen" in s:
            return "blind"
        if "fixed" in s:
            return "fixed"
    return None


def _empty_metrics():
    return {
        "straight": {"fixed": None, "blind": None},
        "native6": {"fixed": None, "blind": None},
        "turn993": {"fixed": None, "blind": None},
    }


def _set_metrics(metrics, category, mode, count):
    if category in metrics and mode in ("fixed", "blind") and count:
        metrics[category][mode] = count


def _walk_r8_summary(node, path, metrics):
    if isinstance(node, dict):
        for key, value in node.items():
            if key in ("rows", "ladder", "records", "spectra", "horizon_disagreement"):
                continue
            toks = path + (str(key),)
            text = " ".join(toks)
            cat = _classify_category(text)
            mode = _mode_from_tokens(toks)
            if isinstance(value, (dict, str, list, tuple)):
                if cat and mode:
                    count = _counts_from_obj(value, cat)
                    if count:
                        _set_metrics(metrics, cat, mode, count)
                        continue
                if isinstance(value, dict):
                    _walk_r8_summary(value, toks, metrics)
                elif isinstance(value, list):
                    for item in value:
                        if isinstance(item, dict):
                            item_text = " ".join(
                                [text] + [str(item.get(k, "")) for k in
                                          ("name", "protocol", "suite", "scenario",
                                           "terrain", "split", "mode")]
                            )
                            item_cat = _classify_category(item_text)
                            item_mode = _mode_from_tokens(
                                toks + tuple(str(item.get(k, "")) for k in
                                             ("name", "protocol", "suite", "mode", "split"))
                            ) or mode
                            if item_cat and item_mode:
                                count = _counts_from_obj(item, item_cat)
                                if count:
                                    _set_metrics(metrics, item_cat, item_mode, count)
                                    continue
                            _walk_r8_summary(item, toks, metrics)
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, dict):
                _walk_r8_summary(item, path, metrics)


def _find_delay_ms(node):
    if isinstance(node, dict):
        for key in ("delay_ms", "eval_delay_ms"):
            if key in node:
                val = _num(node[key])
                if val is not None:
                    return val
        for key, value in node.items():
            if key in ("rows", "ladder", "delay_ladder", "records"):
                continue
            if isinstance(value, (dict, list)):
                val = _find_delay_ms(value)
                if val is not None:
                    return val
    elif isinstance(node, list):
        for item in node:
            val = _find_delay_ms(item)
            if val is not None:
                return val
    return None


def _eval_record_text(path: Path, obj: dict):
    parts = [path.stem] + [p.name for p in list(path.parents)[:5]]
    for key in ("name", "protocol", "suite", "scenario", "terrain", "split", "mode"):
        val = obj.get(key)
        if isinstance(val, str):
            parts.append(val)
    return " ".join(parts)


def _counts_from_eval_record(path: Path, obj: dict, category):
    if category == "native6":
        return _counts_from_obj(obj, "native6")
    return _counts_from_obj(obj, category)


def _load_eval_dir(eval_dir: Path):
    metrics = _empty_metrics()
    chosen = {}
    native_parts = {"fixed": {}, "blind": {}}
    delays = []
    for path in sorted(Path(eval_dir).rglob("*.json")):
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(obj, dict):
            continue
        text = _eval_record_text(path, obj)
        terrains = obj.get("terrains")
        pooled_native = isinstance(terrains, dict) and any(
            t in terrains for t in ("flat", "stairs_up", "slopes", "gap",
                                   "low_platforms", "stepping_stones_columns")
        )
        if pooled_native:
            category = "native6"
        else:
            category = _classify_category(text)
        if category is None:
            continue
        mode = _mode_from_tokens(tuple(p.name for p in list(path.parents)[:5])
                                 + (path.stem,))
        if mode is None and obj.get("blind_evaluation") is True:
            mode = "blind"
        elif mode is None and obj.get("fixed_evaluation") is True:
            mode = "fixed"
        elif mode is None:
            mode = "fixed" if "fixed" in path.stem.lower() else None
        if mode is None:
            continue
        count = _counts_from_eval_record(path, obj, category)
        if count:
            if category == "native6" and not pooled_native:
                terrain_key = str(obj.get("terrain") or path.parent.name)
                bucket = native_parts[mode]
                if terrain_key not in bucket or count[1] > bucket[terrain_key][1]:
                    bucket[terrain_key] = count
            else:
                key = (category, mode)
                previous = chosen.get(key)
                if previous is None or count[1] > previous[1][1]:
                    chosen[key] = (path, count)
            delay = _find_delay_ms(obj)
            if delay is not None:
                delays.append(delay)
    for mode in ("fixed", "blind"):
        if ("native6", mode) in chosen:
            _set_metrics(metrics, "native6", mode, chosen[("native6", mode)][1])
        elif native_parts[mode]:
            parts = list(native_parts[mode].values())
            _set_metrics(metrics, "native6", mode,
                         (sum(c[0] for c in parts), sum(c[1] for c in parts)))
    for (category, mode), (_path, count) in chosen.items():
        if category != "native6":
            _set_metrics(metrics, category, mode, count)
    delay_ms = delays[0] if delays else None
    if delays:
        unique = {round(v, 6) for v in delays}
        if len(unique) == 1:
            delay_ms = delays[0]
    return {"metrics": metrics, "delay_ms": delay_ms}


def load_r8_data(summary_json=None, eval_dir=None):
    if summary_json is not None:
        obj = json.loads(Path(summary_json).read_text(encoding="utf-8"))
        metrics = _empty_metrics()
        _walk_r8_summary(obj, (), metrics)
        delay_ms = None
        for section_key in ("fixed", "blind"):
            section = obj.get(section_key) if isinstance(obj, dict) else None
            if isinstance(section, dict):
                delay_ms = _find_delay_ms(section)
                if delay_ms is not None:
                    break
        if delay_ms is None:
            delay_ms = _find_delay_ms(obj)
        return {"metrics": metrics, "delay_ms": delay_ms}
    if eval_dir is not None:
        return _load_eval_dir(Path(eval_dir))
    raise ValueError("one of --r8-summary-json or --r8-eval-dir is required")


def _model_block(node, required_keys, name, frontend="sparse"):
    if not isinstance(node, dict):
        raise ValueError(f"{name} must be an object")
    if all(k in node for k in required_keys):
        return node
    preferred = ("r8", "r8v3", "directpolicy_r8", "direct_policy_r8",
                 "directpolicy-r8", "direct_policy-r8", "model")
    for key in preferred:
        child = node.get(key)
        if isinstance(child, dict) and all(k in child for k in required_keys):
            return child
    norm_preferred = {re.sub(r"[^a-z0-9]", "", k) for k in preferred}
    for key, child in node.items():
        if isinstance(child, dict) and re.sub(r"[^a-z0-9]", "", str(key).lower()) in norm_preferred:
            if all(k in child for k in required_keys):
                return child
    # Explicit frontend selection: handles paired legacy frontends (dense/sparse)
    # when --frontend is supplied, while still allowing a single frontend through.
    norm_frontend = re.sub(r"[^a-z0-9]", "", str(frontend).lower())
    for key, child in node.items():
        if not isinstance(child, dict) or not all(k in child for k in required_keys):
            continue
        if re.sub(r"[^a-z0-9]", "", str(key).lower()) == norm_frontend:
            return child
    candidates = [
        (str(k), v) for k, v in node.items()
        if isinstance(v, dict) and all(k2 in v for k2 in required_keys)
    ]
    if len(candidates) == 1:
        return candidates[0][1]
    raise ValueError(
        f"{name}: expected one unified single-model block with keys {required_keys}, "
        f"or a matching --frontend={frontend!r}; found {len(candidates)} candidates: "
        f"{[k for k, _ in candidates]}"
    )


def _timing_from_node(node):
    if not isinstance(node, dict):
        return None
    if "fp32" in node and isinstance(node["fp32"], dict):
        return node
    for key in ("r8_cfg_off", "r8v3_cfg_off", "directpolicy_r8_cfg_off",
                "direct_policy_r8_cfg_off", "sparse_cfg_off", "cfg_off"):
        child = node.get(key)
        if isinstance(child, dict) and isinstance(child.get("fp32"), dict):
            return child
    candidates = [
        v for v in node.values()
        if isinstance(v, dict) and isinstance(v.get("fp32"), dict)
    ]
    if len(candidates) == 1:
        return candidates[0]
    return None


def _find_timing(master, w45_node, w45_model):
    for container in (w45_model, w45_node, master):
        if isinstance(container, dict):
            direct = _timing_from_node(container)
            if direct is not None:
                return direct
            bt = container.get("batch1_timing")
            if isinstance(bt, dict):
                direct = _timing_from_node(bt)
                if direct is not None:
                    return direct
    return None


# ---------------------------------------------------------------------------
# Figure 1: timing factorial + mechanism controls
# ---------------------------------------------------------------------------

def fig1_h1_factorial(master, out_dir: Path, frontend="sparse"):
    w12 = _model_block(master["w1w2"], ["arms"], "w1w2", frontend=frontend)
    arms = w12["arms"]
    contrasts = w12.get("contrasts", {})

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(FIG_WIDTH_IN, 2.95),
        gridspec_kw={"width_ratios": [1.25, 1.0]},
    )
    fig.subplots_adjust(left=0.150, right=0.985, bottom=0.17, top=0.80,
                        wspace=0.46)

    arm_specs = [
        ("live30_replan50", "Live30\n+50 Hz", TEAL, None, 1.0),
        ("vis200_replan50", "Vis200\n+50 Hz", BLUE, None, 1.0),
        ("vis200_replan50_blendoff", "Vis200+50 Hz\n(Blend OFF)", BLUE, "//", 0.62),
        ("live30_chunk200", "Live30\n+Chunk200", RUST, None, 1.0),
        ("live30_chunk200_blendoff", "Live30+Chunk200\n(Blend OFF)", RUST, "//", 0.62),
        ("vis200_chunk200", "Vis200\n+Chunk200", NAVY, None, 1.0),
    ]
    y_pos = np.arange(len(arm_specs))[::-1]
    ax1.xaxis.grid(True, color=GRID, lw=0.55, zorder=0)
    ax1.set_axisbelow(True)
    max_hi = 100.0
    for y, (key, _label, color, hatch, alpha) in zip(y_pos, arm_specs):
        if key not in arms:
            raise KeyError(f"w1w2 arms missing {key}")
        k, n = _arr_kn(arms[key], f"w1w2 arm {key}")
        rate = rate_kn(k, n)
        lo, hi = wilson_ci_pct(k, n)
        max_hi = max(max_hi, hi)
        ax1.barh(y, rate, height=0.58, color=color, alpha=alpha, hatch=hatch,
                 edgecolor="white", linewidth=0.45, zorder=3)
        ax1.errorbar(rate, y, xerr=[[max(0.0, rate - lo)], [max(0.0, hi - rate)]],
                     fmt="none", ecolor=NAVY, elinewidth=0.75, capsize=1.8,
                     capthick=0.65, zorder=4)
        ax1.text(hi + 1.5, y, f"{rate:.1f}%\n{k}/{n}", va="center", ha="left",
                 fontsize=5.9, fontweight="bold", color=NAVY)

    h1 = contrasts.get("H1_delta_vis200_minus_chunk200")
    if h1 is None:
        raise KeyError("w1w2 contrasts missing H1_delta_vis200_minus_chunk200")
    diff_pp = float(h1["diff_pp"])
    wins, losses, ties = [int(v) for v in h1["geom_wins_losses_ties"]]
    # Vertical paired contrast bracket between Vis200+50Hz and Live30+Chunk200.
    y_a = float(y_pos[1])
    y_b = float(y_pos[3])
    x_br = 129.0
    ax1.plot([x_br - 1.5, x_br, x_br, x_br - 1.5],
             [y_a - 0.16, y_a - 0.16, y_b + 0.16, y_b + 0.16],
             color=TEAL, lw=0.85, zorder=5)
    ax1.text(x_br + 2.0, 0.5 * (y_a + y_b),
             f"H1 Δ\n+{diff_pp:.1f} pp\n{wins}W/{losses}L/{ties}T",
             ha="left", va="center", fontsize=5.9, fontweight="bold",
             color=TEAL, linespacing=1.12)
    n_geom = h1.get("n_geometries")
    ax1.set_xlim(0, 175)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_ylim(-0.65, len(arm_specs) - 0.35)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([s[1] for s in arm_specs], fontsize=6.1,
                        fontweight="bold", color=NAVY)
    ax1.set_xlabel("Ascent pass rate (%)", labelpad=2)
    title_a = "(a) H1 timing factorial"
    if n_geom is not None:
        title_a += f" ({int(n_geom)} held-out geometries)"
    ax1.set_title(title_a, loc="left", fontsize=7.7, fontweight="bold", pad=11)

    # --- Panel (b): mechanism and robustness controls ---
    ctrl_specs = [
        ("Vis200 Reproj ON", "vis200_replan50", BLUE),
        ("Vis200 NoReproj", "vis200_replan50_noreproj", TEAL),
        ("Vis200 Odom Drift", "vis200_replan50_odomdrift", AMBER),
        ("Vis200 Blend OFF", "vis200_replan50_blendoff", NAVY),
    ]
    ctrl_rows = []
    for label, key, color in ctrl_specs:
        if key not in arms:
            raise KeyError(f"w1w2 arms missing control {key}")
        k, n = _arr_kn(arms[key], f"w1w2 control {key}")
        ctrl_rows.append((label, k, n, color, None))
    chunk = arms.get("live30_chunk200")
    if chunk is None:
        raise KeyError("w1w2 arms missing live30_chunk200")
    chunk_total = int(chunk.get("total", 0))
    if "first_tread_support" not in chunk or chunk_total <= 0:
        raise KeyError("w1w2 live30_chunk200 missing first_tread_support/total")
    ft_k = int(chunk["first_tread_support"])
    ft_n = chunk_total
    chunk_k, chunk_n = _arr_kn(chunk, "live30_chunk200")
    ctrl_rows.append(("Chunk200 1st tread", ft_k, ft_n, RUST, "//"))
    ctrl_rows.append(("Chunk200 ascent", chunk_k, chunk_n, RUST, None))

    y_ctrl = np.arange(len(ctrl_rows))[::-1]
    ax2.xaxis.grid(True, color=GRID, lw=0.55, zorder=0)
    ax2.set_axisbelow(True)
    for y, (label, k, n, color, hatch) in zip(y_ctrl, ctrl_rows):
        rate = rate_kn(k, n)
        lo, hi = wilson_ci_pct(k, n)
        ax2.barh(y, rate, height=0.58, color=color, alpha=0.62 if hatch else 1.0,
                 hatch=hatch, edgecolor="white", linewidth=0.45, zorder=3)
        ax2.errorbar(rate, y, xerr=[[max(0.0, rate - lo)], [max(0.0, hi - rate)]],
                     fmt="none", ecolor=NAVY, elinewidth=0.75, capsize=1.8,
                     capthick=0.65, zorder=4)
        ax2.text(hi + 1.5, y, f"{rate:.1f}% ({k}/{n})", va="center", ha="left",
                 fontsize=5.8, fontweight="bold", color=NAVY)

    ax2.set_yticks(y_ctrl)
    ax2.set_yticklabels([r[0] for r in ctrl_rows], fontsize=6.1,
                        fontweight="bold", color=NAVY)
    ax2.set_xlim(0, 160)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_ylim(-0.65, len(ctrl_rows) - 0.35)
    ax2.set_xlabel("Rate (%)", labelpad=2)
    ax2.set_title("(b) Mechanism & robustness\ncontrols", loc="left",
                  fontsize=7.6, fontweight="bold", pad=8,
                  linespacing=1.10)

    save_both(fig, out_dir, "fig1_h1_factorial")


# ---------------------------------------------------------------------------
# Figure 2: W3-W4 branching mechanism
# ---------------------------------------------------------------------------

def _w34_arm(arm_summary, cond, arm):
    exact = f"{cond}_{arm}"
    if exact in arm_summary:
        return arm_summary[exact]
    cond_aliases = {
        "undist": ("undist", "undisturbed", "clean"),
        "dist": ("dist", "disturbed"),
    }[cond]
    for key, value in arm_summary.items():
        low = key.lower()
        if arm.lower() in low and any(a in low for a in cond_aliases):
            return value
    raise KeyError(f"w3w4 arm_summary missing {cond}/{arm}")


def fig2_w3w4_mechanism(master, out_dir: Path, frontend="sparse"):
    w34 = _model_block(master["w3w4"], ["horizon_disagreement", "arm_summary"], "w3w4",
                       frontend=frontend)
    hd = w34["horizon_disagreement"]
    arm_summary = w34["arm_summary"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(FIG_WIDTH_IN, 2.78),
        gridspec_kw={"width_ratios": [1.0, 1.28]},
    )
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.19, top=0.79,
                        wspace=0.34)

    phase_styles = [
        ("approach", "Approach", BLUE, "o"),
        ("swing_init", "Swing init", TEAL, "^"),
        ("first_tread_support", "1st-tread support", RUST, "s"),
    ]
    ax1.yaxis.grid(True, color=GRID, lw=0.55, zorder=0)
    ax1.set_axisbelow(True)
    n_h = None
    for pkey, label, color, marker in phase_styles:
        if pkey not in hd:
            raise KeyError(f"w3w4 horizon_disagreement missing phase {pkey}")
        vals = np.asarray(hd[pkey]["l2_by_h"], dtype=float)
        n_h = len(vals) if n_h is None else n_h
        if len(vals) != n_h:
            raise ValueError("w3w4 phases have different horizon lengths")
        h_ms = np.arange(len(vals)) * 20.0
        ax1.plot(h_ms, vals, linestyle="-", marker=marker, markersize=3.2,
                 lw=1.25, color=color, zorder=3, label=label)

    ax1.set_xlabel("Horizon within 200 ms window (ms)", labelpad=2)
    ax1.set_ylabel(r"Action divergence ($L_2$, rad)", labelpad=2)
    if n_h:
        ticks = [0, 40, 80, 120, 160, 180]
        ticks = [t for t in ticks if t <= (n_h - 1) * 20.0]
        ax1.set_xticks(ticks)
        ax1.set_xlim(-5, (n_h - 1) * 20.0 + 5)
    ax1.set_ylim(bottom=0.0)
    ax1.set_title("(a) Horizon action divergence", loc="left",
                  fontsize=7.7, fontweight="bold", pad=12)
    ax1.legend(loc="upper left", fontsize=6.0, handlelength=1.5,
               borderaxespad=0.35, labelspacing=0.3)

    # Panel (b): undisturbed vs disturbed branch pass rates.
    arm_order = [
        ("OrigChunk", "OrigChunk", RUST),
        ("NominalReplay", "NominalReplay", AMBER),
        ("Fresh50Hz", "Fresh 50 Hz", TEAL),
    ]
    groups = [("undist", "Undisturbed"), ("dist", "Disturbed")]
    bw = 0.24
    xs = np.arange(len(groups))
    ax2.yaxis.grid(True, color=GRID, lw=0.55, zorder=0)
    ax2.set_axisbelow(True)
    max_hi = 100.0
    snap_total = None
    for g_i, (cond, _glabel) in enumerate(groups):
        for a_i, (akey, _alabel, color) in enumerate(arm_order):
            info = _w34_arm(arm_summary, cond, akey)
            k, n = _arr_kn(info, f"w3w4 {cond} {akey}")
            snap_total = n if snap_total is None else snap_total
            rate = rate_kn(k, n)
            lo, hi = wilson_ci_pct(k, n)
            max_hi = max(max_hi, hi)
            x = xs[g_i] + (a_i - 1) * (bw + 0.025)
            ax2.bar(x, rate, width=bw, color=color, edgecolor="white",
                    linewidth=0.4, zorder=3)
            ax2.errorbar(x, rate,
                         yerr=[[max(0.0, rate - lo)], [max(0.0, hi - rate)]],
                         fmt="none", ecolor=NAVY, elinewidth=0.75,
                         capsize=1.8, capthick=0.65, zorder=4)
            ax2.text(x, min(110.0, hi + 2.0), f"{k}/{n}",
                     ha="center", va="bottom", fontsize=6.0,
                     fontweight="bold", color=NAVY)

    ax2.set_xticks(xs)
    ax2.set_xticklabels([g[1] for g in groups], fontsize=7.0,
                        fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 122)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Ascent pass rate (%)", labelpad=2)
    ax2.set_title(f"(b) {snap_total}-snapshot counterfactual branching" if snap_total
                  else "(b) Snapshot counterfactual branching", loc="left",
                  fontsize=7.7, fontweight="bold", pad=12)
    leg_b = [Patch(facecolor=c, label=l)
             for _, l, c in arm_order]
    ax2.legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.50, 1.035),
               ncol=3, fontsize=5.8, handlelength=0.85, columnspacing=0.60)

    save_both(fig, out_dir, "fig2_w3w4_mechanism")


# ---------------------------------------------------------------------------
# Figure 3: W4-W5 tracker non-inferiority and batch=1 timing
# ---------------------------------------------------------------------------

def fig3_w4w5_tracker(master, out_dir: Path, frontend="sparse"):
    w12 = _model_block(master["w1w2"], ["arms"], "w1w2", frontend=frontend)
    arms = w12["arms"]
    w45_node = master["w4w5"]
    w45 = _model_block(w45_node, ["live30", "vis200"], "w4w5", frontend=frontend)
    bt = _find_timing(master, w45_node, w45)

    fig = plt.figure(figsize=(FIG_WIDTH_IN, 3.15))
    gs = fig.add_gridspec(
        2, 2, width_ratios=[1.10, 1.0], height_ratios=[2.55, 0.85],
        left=0.070, right=0.965, bottom=0.135, top=0.805,
        wspace=0.40, hspace=0.58,
    )
    ax1 = fig.add_subplot(gs[:, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax_t = fig.add_subplot(gs[1, 1])

    # --- Panel (a): Live30 / Vis200 tracker vs locked chunk vs direct ---
    conds = [
        ("live30", "Live30", "live30_chunk200", "live30_replan50", "Live30"),
        ("vis200", "Vis200", "vis200_chunk200", "vis200_replan50", "Vis200"),
    ]
    xs = np.arange(len(conds))
    bw = 0.24
    ax1.yaxis.grid(True, color=GRID, lw=0.55, zorder=0)
    ax1.set_axisbelow(True)
    for i, (ckey, _clabel, ch_arm, dir_arm, _xlabel) in enumerate(conds):
        if ckey not in w45:
            raise KeyError(f"w4w5 missing condition {ckey}")
        tr = w45[ckey]
        if ch_arm not in arms or dir_arm not in arms:
            raise KeyError(f"w1w2 arms missing {ch_arm} or {dir_arm}")
        ch_k, ch_n = _arr_kn(arms[ch_arm], ch_arm)
        dr_k, dr_n = _arr_kn(arms[dir_arm], dir_arm)
        tr_k = tr.get("tracker_passed", tr.get("passed"))
        tr_n = tr.get("tracker_total", tr.get("total", tr.get("n")))
        tr_k, tr_n = _int(tr_k), _int(tr_n)
        if tr_k is None or tr_n is None or tr_n <= 0:
            raise ValueError(f"w4w5 {ckey} missing tracker passed/total")
        triple = [
            (ch_k, ch_n, RUST),
            (tr_k, tr_n, AMBER),
            (dr_k, dr_n, TEAL),
        ]
        for j, (k, n, color) in enumerate(triple):
            rate = rate_kn(k, n)
            lo, hi = wilson_ci_pct(k, n)
            x = xs[i] + (j - 1) * (bw + 0.02)
            ax1.bar(x, rate, width=bw, color=color, edgecolor="white",
                    lw=0.4, zorder=3)
            ax1.errorbar(x, rate,
                         yerr=[[max(0.0, rate - lo)], [max(0.0, hi - rate)]],
                         fmt="none", ecolor=NAVY, elinewidth=0.75,
                         capsize=1.8, capthick=0.65, zorder=4)
            ax1.text(x, min(108.0, hi + 1.8), f"{rate:.1f}%",
                     ha="center", va="bottom", fontsize=5.8,
                     fontweight="bold", color=NAVY)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([c[4] for c in conds], fontsize=7.0,
                        fontweight="bold", color=NAVY)
    ax1.set_ylim(0, 118)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Ascent pass rate (%)", labelpad=2)
    ax1.set_title("(a) Tracker vs. locked 200 ms chunks", loc="left",
                  fontsize=7.6, fontweight="bold", pad=18)
    leg1 = [
        Patch(facecolor=RUST, label="Locked chunk"),
        Patch(facecolor=AMBER, label="Tracker"),
        Patch(facecolor=TEAL, label="R8 50 Hz"),
    ]
    ax1.legend(handles=leg1, loc="lower center", bbox_to_anchor=(0.50, 1.01),
               ncol=3, fontsize=5.9, handlelength=0.9, columnspacing=0.65,
               borderaxespad=0.0)

    # --- Panel (b): paired non-inferiority forest ---
    y_pos = np.arange(len(conds))[::-1]
    rows = []
    for ckey, _clabel, _ch, _dir, label in conds:
        tr = w45[ckey]
        T = tr.get("T_tracker_minus_direct50")
        if T is None:
            raise KeyError(f"w4w5 {ckey} missing T_tracker_minus_direct50")
        rows.append((label, float(T["diff_pp"]), [float(v) for v in T["ci95_pp"]]))
    all_lo = min([r[2][0] for r in rows] + [-10.0])
    all_hi = max([r[2][1] for r in rows] + [0.0])
    x_left = min(-35.0, math.floor((all_lo - 8.0) / 5.0) * 5.0)
    x_right = max(20.0, math.ceil((all_hi + 24.0) / 5.0) * 5.0)
    ax2.xaxis.grid(True, color=GRID, lw=0.55, zorder=0)
    ax2.set_axisbelow(True)
    ax2.axvspan(x_left, -10.0, color=PALE, zorder=0)
    ax2.axvline(-10.0, color=RUST, lw=1.0, ls="--", zorder=2)
    ax2.axvline(0.0, color=NAVY, lw=0.75, ls="-", zorder=2)
    for y, (label, diff, (lo, hi)) in zip(y_pos, rows):
        color = RUST if hi < -10.0 else (TEAL if lo > -10.0 else AMBER)
        ax2.errorbar(diff, y, xerr=[[diff - lo], [hi - diff]], fmt="o",
                     color=color, ecolor=color, markersize=5.0, elinewidth=1.4,
                     capsize=2.8, capthick=1.1, zorder=4)
        ax2.text(hi + 1.2, y, f"{diff:+.1f} [{lo:+.1f}, {hi:+.1f}]",
                 va="center", ha="left", fontsize=5.7, fontweight="bold",
                 color=NAVY, bbox=dict(facecolor="white", edgecolor="none",
                                       alpha=0.85, pad=0.5), zorder=5)
    ax2.text(-10.8, len(rows) - 0.28, "−10 pp margin", ha="right", va="center",
             fontsize=5.8, color=RUST, fontweight="bold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=6.7,
                        fontweight="bold", color=NAVY)
    ax2.set_xlim(x_left, x_right)
    ax2.set_ylim(-0.55, len(rows) + 0.15)
    ax2.set_xlabel("T = Tracker − Direct 50 Hz (pp)", labelpad=2)
    ax2.set_title("(b) Non-inferiority & batch=1 timing", loc="left",
                  fontsize=7.6, fontweight="bold", pad=11)

    # --- Compact RTX 3090 batch=1 FP32 timing box ---
    ax_t.axis("off")
    if bt is None:
        ax_t.text(0.0, 0.5, "batch=1 timing unavailable", fontsize=6.0,
                  color=GREY, va="center")
    else:
        fp32 = bt.get("fp32")
        if not isinstance(fp32, dict):
            raise KeyError("batch1_timing missing fp32 timing block")
        direct = fp32.get("direct50_generator", {})
        tracker = fp32.get("tracker_only", {})
        direct_p50 = _num(direct.get("p50_ms"))
        tracker_p50 = _num(tracker.get("p50_ms"))
        if direct_p50 is None or tracker_p50 is None:
            raise KeyError("batch1_timing missing generator/tracker p50_ms")
        ratio = _num(fp32.get("steady_state_compute_ratio_hier_over_direct"))
        if ratio is None:
            ratio = tracker_p50 / direct_p50 if direct_p50 > 0 else None
        gpu = bt.get("gpu_name", "GPU")
        bs = bt.get("batch_size", "")
        lines = [f"{gpu} · batch={bs} · FP32",
                 f"Generator p50: {direct_p50 + 1e-9:.2f} ms",
                 f"Tracker p50: {tracker_p50 + 1e-9:.2f} ms"]
        if ratio is not None:
            lines.append(f"Steady-state compute: {100.0 * ratio:.1f}% of Direct 50 Hz")
        ax_t.text(0.0, 1.0, "\n".join(lines), transform=ax_t.transAxes,
                  ha="left", va="top", fontsize=6.1, color=NAVY,
                  linespacing=1.28,
                  bbox=dict(facecolor=PALE, edgecolor=GRID, linewidth=0.55,
                            boxstyle="round,pad=0.42"))

    save_both(fig, out_dir, "fig3_w4w5_tracker")


# ---------------------------------------------------------------------------
# Figure 4: delay operating curve + fixed vs blind descent
# ---------------------------------------------------------------------------

def fig4_delay_and_descent(master, r8_data, out_dir: Path, frontend="sparse"):
    w7 = _model_block(master["w7"], ["ladder"], "w7", frontend=frontend)
    ladder = sorted(w7["ladder"], key=lambda r: float(r["actuation_delay_ms"]))
    if not ladder:
        raise ValueError("w7 ladder is empty")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(FIG_WIDTH_IN, 2.80),
        gridspec_kw={"width_ratios": [1.05, 1.25]},
    )
    fig.subplots_adjust(left=0.072, right=0.985, bottom=0.19, top=0.80,
                        wspace=0.30)

    dms = np.asarray([float(r["actuation_delay_ms"]) for r in ladder])
    asc = np.asarray([rate_kn(r["ascent_080_passed"], r["total_trials"])
                      for r in ladder])
    tim = np.asarray([100.0 * float(r["timely_response_fraction"])
                      for r in ladder])
    passes = [int(r["ascent_080_passed"]) for r in ladder]
    totals = [int(r["total_trials"]) for r in ladder]

    ax1.yaxis.grid(True, color=GRID, lw=0.55, zorder=0)
    ax1.set_axisbelow(True)
    ax1.axvspan(float(dms.min()), min(20.0, float(dms.max())), color=PALE, zorder=0)
    ax1.plot(dms, asc, "-o", color=NAVY, lw=1.55, ms=4.2,
             label="Stair ascent ≥0.80 m", zorder=4)
    ax1.plot(dms, tim, "--^", color=TEAL, lw=1.30, ms=4.0,
             label="Timely swing response", zorder=3)
    for x, y, yt, k, n in zip(dms, asc, tim, passes, totals):
        if y > yt + 1.5:
            ax1.text(x, y + 2.2, f"{k}/{n}", ha="center", va="bottom",
                     fontsize=5.8, fontweight="bold", color=NAVY)
        else:
            ax1.text(x, y - 2.8, f"{k}/{n}", ha="center", va="top",
                     fontsize=5.8, fontweight="bold", color=NAVY)
    if 10.0 <= 20.0 <= 40.0:
        ax1.text(15.0, float(asc.min()) - 4.5,
                 "≤20 ms", ha="center", va="top", fontsize=5.8,
                 color=BLUE, fontweight="bold")

    ax1.set_xticks(dms)
    ax1.set_xlim(float(dms.min()) - 2.5, float(dms.max()) + 2.5)
    y_lo = max(0.0, floor_to_5(min(float(asc.min()), float(tim.min())) - 14.0))
    y_hi = min(105.0, math.ceil((max(float(asc.max()), float(tim.max())) + 8.0) / 5.0) * 5.0)
    ax1.set_ylim(y_lo, y_hi)
    ax1.set_xlabel("Simulated actuation delay (ms)", labelpad=2)
    ax1.set_ylabel("Rate (%)", labelpad=2)
    ax1.set_title("(a) W7 delay operating curve (sim replay)", loc="left",
                  fontsize=7.6, fontweight="bold", pad=14)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.50, 1.04), ncol=2,
               fontsize=5.9, handlelength=1.4, columnspacing=0.85)

    # --- Panel (b): fixed vs blind unseen for the three protocol families ---
    metrics = r8_data["metrics"]
    cats = [
        ("straight", "Straight\ndescent"),
        ("native6", "Native 6-terrain\n(pooled)"),
        ("turn993", "Turn-stop\n993-tick"),
    ]
    xs = np.arange(len(cats))
    bw = 0.30
    ax2.yaxis.grid(True, color=GRID, lw=0.55, zorder=0)
    ax2.set_axisbelow(True)
    max_rate = 100.0
    for i, (cat, _label) in enumerate(cats):
        for mode, color, off in (("fixed", BLUE, -bw / 2 - 0.02),
                                 ("blind", TEAL, bw / 2 + 0.02)):
            count = metrics[cat].get(mode)
            if count is None:
                continue
            k, n = count
            rate = rate_kn(k, n)
            lo, hi = wilson_ci_pct(k, n)
            max_rate = max(max_rate, hi)
            x = xs[i] + off
            ax2.bar(x, rate, width=bw, color=color, edgecolor="white",
                    lw=0.4, zorder=3)
            ax2.errorbar(x, rate,
                         yerr=[[max(0.0, rate - lo)], [max(0.0, hi - rate)]],
                         fmt="none", ecolor=NAVY, elinewidth=0.75,
                         capsize=2.0, capthick=0.65, zorder=4)
            ax2.text(x, min(112.0, hi + 1.8), f"{k}/{n}",
                     ha="center", va="bottom", fontsize=5.8,
                     fontweight="bold", color=NAVY)

    tick_labels = []
    for cat, label in cats:
        if cat == "turn993" and metrics[cat].get("fixed") is None:
            tick_labels.append(label + "\n(fixed turn-8 n/a)")
        else:
            tick_labels.append(label)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(tick_labels, fontsize=6.8,
                        fontweight="bold", color=NAVY)
    ax2.set_ylim(0, max(138.0, max_rate + 28.0))
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Pass rate (%)", labelpad=2)
    blind_total = sum(v["blind"][1] for v in metrics.values() if v.get("blind"))
    delay_ms = r8_data.get("delay_ms")
    title_b = f"(b) {MODEL_LABEL} (CFG off"
    if delay_ms is not None:
        title_b += f", {delay_ms:g} ms"
    title_b += ")\nFixed vs. blind unseen"
    ax2.set_title(title_b, loc="left", fontsize=7.1, fontweight="bold",
                  pad=10, linespacing=1.12)
    blind_label = "Blind unseen"
    if blind_total:
        blind_label += f" ({blind_total} lanes)"
    ax2.legend(
        handles=[Patch(facecolor=BLUE, label="Fixed eval"),
                 Patch(facecolor=TEAL, label=blind_label)],
        loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=1,
        fontsize=5.8, handlelength=0.9, labelspacing=0.25, borderaxespad=0.0,
    )

    save_both(fig, out_dir, "fig4_delay_and_descent")


def floor_to_5(v):
    return math.floor(float(v) / 5.0) * 5.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--master-json", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--r8-summary-json", type=Path)
    group.add_argument("--r8-eval-dir", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--frontend", default="sparse",
                   help="frontend key to use when the master contains both dense and sparse blocks")
    args = p.parse_args()

    raw_master = json.loads(args.master_json.read_text(encoding="utf-8"))
    stage2 = raw_master.get("stage2") if isinstance(raw_master, dict) else None
    if isinstance(stage2, dict) and all(k in stage2 for k in ("w1w2", "w3w4", "w4w5", "w7")):
        master = stage2
    elif isinstance(raw_master, dict) and all(k in raw_master for k in ("w1w2", "w3w4", "w4w5", "w7")):
        master = raw_master
    else:
        raise ValueError(
            "--master-json must contain stage2 sections w1w2/w3w4/w4w5/w7 directly, "
            "or wrap them under a 'stage2' object (aggregate_r8v3_all.py output)"
        )
    r8_data = load_r8_data(args.r8_summary_json, args.r8_eval_dir)
    fig1_h1_factorial(master, args.out_dir, frontend=args.frontend)
    fig2_w3w4_mechanism(master, args.out_dir, frontend=args.frontend)
    fig3_w4w5_tracker(master, args.out_dir, frontend=args.frontend)
    fig4_delay_and_descent(master, r8_data, args.out_dir, frontend=args.frontend)
    print("ALL_FIGURES_DONE:", args.out_dir)


if __name__ == "__main__":
    main()
