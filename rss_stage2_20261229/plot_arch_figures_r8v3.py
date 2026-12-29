#!/usr/bin/env python3
"""Rebuild the DirectPolicy-R8 architecture figures (interface.pdf / overview.pdf).

Strict visual match to the IEEE double-column DirectPolicy_v8 figures:
7.06 in width, DejaVu Sans, Type-42 embedded vector PDF and 300-DPI PNG.
The R8 simulation counts are never hard-coded: pass --stones-pass and
--stairs-up-pass, or --r8-summary-json.  The old R5-specific labels are
replaced by the unified DirectPolicy-R8 training/closed-loop labels.

Run example:
    python plot_arch_figures_r8v3.py --stones-pass 28 --stairs-up-pass 32 \
        --out-dir figures_r8v3_preview
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

# IEEE / DirectPolicy palette.
NAVY = "#142f47"
BLUE = "#145c91"
TEAL = "#097a72"
RUST = "#b64b1b"
GREY = "#566777"
PALE = "#eef3f7"
PALE_ORANGE = "#fdf1e7"
PALE_GREEN = "#e9f6f3"
TRACK = "#e6eef3"
RULE_GREY = "#b8cad5"
RULE_BLUE = "#b4c8dc"
RULE_TEAL = "#9bc2bf"
DIVIDER = "#cbd7e0"

PT_PER_IN = 72.0
FIG_WIDTH_PT = 7.06 * PT_PER_IN  # 508.32 pt
INTERFACE_H_PT = 151.92          # 2.11 in
OVERVIEW_H_PT = 174.24           # 2.42 in
MAX_TRIALS = 32

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 7.4,
    "text.color": NAVY,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


# ---------------------------------------------------------------------------
# Drawing helpers (coordinates are PDF points, origin at top-left)
# ---------------------------------------------------------------------------

def new_page(width_pt, height_pt):
    fig = plt.figure(figsize=(width_pt / PT_PER_IN, height_pt / PT_PER_IN), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, width_pt)
    ax.set_ylim(height_pt, 0.0)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")
    return fig, ax


def rounded(ax, x, y, w, h, color, radius=3.0, zorder=1):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=0.0,
        facecolor=color,
        edgecolor="none",
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def label(ax, x, y, text, size, color, weight="normal", ha="center", va="center", zorder=6):
    return ax.text(
        x, y, text,
        fontsize=size,
        color=color,
        fontweight=weight,
        fontfamily="DejaVu Sans",
        ha=ha,
        va=va,
        zorder=zorder,
    )


def line(ax, x0, y0, x1, y1, color, lw=0.6, zorder=3, dashes=None):
    kwargs = {}
    if dashes is not None:
        kwargs["dashes"] = dashes
    ax.plot([x0, x1], [y0, y1], color=color, lw=lw,
            solid_capstyle="butt", solid_joinstyle="miter",
            zorder=zorder, **kwargs)


def arrow(ax, x0, y0, x1, y1, color, lw=0.9, head_len=3.2, head_half=1.5, zorder=4):
    dx, dy = x1 - x0, y1 - y0
    dist = (dx * dx + dy * dy) ** 0.5
    if dist <= 0:
        return
    ux, uy = dx / dist, dy / dist
    px, py = -uy, ux
    bx, by = x1 - head_len * ux, y1 - head_len * uy
    ax.plot([x0, bx], [y0, by], color=color, lw=lw,
            solid_capstyle="butt", zorder=zorder)
    ax.add_patch(Polygon(
        [(x1, y1), (bx + head_half * px, by + head_half * py),
         (bx - head_half * px, by - head_half * py)],
        closed=True, facecolor=color, edgecolor=color, linewidth=0.0, zorder=zorder + 0.1,
    ))


def square_marker(ax, cx, cy, size, color, zorder=5):
    ax.add_patch(Rectangle(
        (cx - size / 2.0, cy - size / 2.0), size, size,
        facecolor=color, edgecolor=color, linewidth=1.0, zorder=zorder,
    ))


def save_both(fig, out_dir: Path, name: str):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {out_dir / (name + '.pdf')} and {name}.png")


# ---------------------------------------------------------------------------
# Interface figure
# ---------------------------------------------------------------------------

def build_interface(out_dir: Path, stones_pass: int, stairs_up_pass: int):
    fig, ax = new_page(FIG_WIDTH_PT, INTERFACE_H_PT)

    # Panel (a) heading and input/target labels.
    label(ax, 2.016, 8.6, "(a)  How the controller produces joint targets",
          8.4, NAVY, "bold", ha="left")
    label(ax, 2.016, 29.6, "Depth, body state and velocity command",
          7.3, GREY, ha="left")
    label(ax, 270.5, 29.65, "Targets", 7.3, GREY, ha="right")
    line(ax, 4.32, 40.32, 274.32, 40.32, RULE_GREY, lw=0.6)
    line(ax, 285.12, 5.76, 285.12, 143.28, DIVIDER, lw=0.65)

    # Upper route: Generator -> Blind tracker -> target marker.
    rounded(ax, 2.016, 50.976, 90.288, 35.568, PALE_ORANGE, radius=3.0)
    rounded(ax, 146.016, 50.976, 100.368, 35.568, PALE_ORANGE, radius=3.0)
    label(ax, 47.16, 61.75, "Generator", 7.4, RUST, "bold")
    label(ax, 47.16, 75.6, "5 or 50 Hz", 7.1, RUST)
    label(ax, 196.2, 61.75, "Blind tracker", 7.4, RUST, "bold")
    label(ax, 196.2, 75.6, "50 Hz + body state", 7.1, RUST)
    arrow(ax, 92.16, 78.48, 143.96, 78.48, RUST, lw=0.88, head_len=3.2, head_half=1.6)
    label(ax, 119.15, 58.45, "Motion", 6.9, GREY)
    label(ax, 119.15, 67.8, "reference", 6.9, GREY)
    arrow(ax, 246.24, 69.12, 262.03, 69.12, RUST, lw=0.88, head_len=3.2, head_half=1.6)
    square_marker(ax, 266.4, 69.12, 4.5826, RUST)

    # Lower route: DirectPolicy-R8.
    rounded(ax, 2.016, 99.936, 244.368, 38.448, NAVY, radius=3.0)
    label(ax, 124.2, 111.65, "DirectPolicy-R8  /  50 Hz", 7.4, "white", "bold")
    label(ax, 124.2, 126.6,
          "Joint targets and future states in two denoising steps (CFG off)",
          7.1, "white")
    arrow(ax, 246.24, 119.52, 262.03, 119.52, NAVY, lw=0.88, head_len=3.2, head_half=1.6)
    square_marker(ax, 266.4, 119.52, 4.5826, NAVY)

    # Panel (b): horizontal bars out of 32 trials.
    label(ax, 295.92, 8.6, "(b)  Simulation passes per 32 trials",
          8.4, NAVY, "bold", ha="left")
    label(ax, 391.7, 31.0, "Stones", 7.7, GREY, "bold")
    label(ax, 462.95, 31.0, "Stairs up", 7.7, GREY, "bold")

    rows = [
        ("B1   /   5 Hz", RUST, "normal", 0, 26),
        ("B2   /   50 Hz", RUST, "normal", 0, 4),
        ("B0   /   Replay", GREY, "normal", 5, 28),
        ("DirectPolicy-R8", NAVY, "bold", stones_pass, stairs_up_pass),
    ]
    track_x0 = 367.20
    track_x1 = 409.68
    track_w = track_x1 - track_x0
    trial_h = 9.648
    row_y0 = [49.176, 74.376, 99.576, 124.776]
    count_x = [423.4, 494.7]

    for idx, (row_label, row_color, weight, pass_s, pass_u) in enumerate(rows):
        y0 = row_y0[idx]
        cy = y0 + trial_h / 2.0
        label(ax, 295.92, cy, row_label, 7.3, row_color, weight, ha="left")
        for col, x0, x1, k, cx in (
            (0, track_x0, track_x1, pass_s, count_x[0]),
            (1, 438.48, 480.96, pass_u, count_x[1]),
        ):
            w = x1 - x0
            ax.add_patch(Rectangle((x0, y0), w, trial_h,
                                   facecolor=TRACK, edgecolor="none", zorder=2))
            if k > 0:
                ax.add_patch(Rectangle((x0, y0), w * (float(k) / MAX_TRIALS), trial_h,
                                       facecolor=row_color, edgecolor="none", zorder=3))
            label(ax, cx, cy, str(k), 7.6, row_color, "bold", ha="right")

    save_both(fig, out_dir, "interface")


# ---------------------------------------------------------------------------
# Overview figure
# ---------------------------------------------------------------------------

def draw_depth_vector(ax, x0, y0, w, h):
    """Clean vector depth thumbnail: blocky robot silhouette on the pale field."""
    bg = PALE
    tan = "#b7a782"
    taupe = "#8f8c7c"
    olive = "#a59c82"
    grey = "#6f746f"
    blue = "#246a90"
    deep_blue = "#2f6b92"
    navy = "#102c46"
    dark = "#16304a"
    yellow = "#d8c98c"

    ax.add_patch(Rectangle((x0, y0), w, h, facecolor=bg, edgecolor="none", zorder=2))
    cols, rows = 22, 12
    cw, ch = w / cols, h / rows
    cells = {}

    def put(row, col_list, color):
        for c in col_list:
            cells[(row, c)] = color

    put(3, range(10, 12), tan)
    put(4, range(9, 13), taupe)
    put(5, range(9, 13), taupe)
    cells[(5, 11)] = grey
    put(6, range(8, 14), taupe)
    cells[(6, 10)] = grey
    cells[(6, 12)] = olive
    put(7, range(8, 14), olive)
    cells[(7, 9)] = grey
    cells[(7, 11)] = taupe
    put(8, range(8, 13), blue)
    put(8, range(13, 15), navy)
    put(9, range(7, 12), blue)
    put(9, range(12, 16), navy)
    put(10, range(8, 11), dark)
    put(10, range(2, 4), deep_blue)
    put(10, range(17, 19), yellow)

    for (r, c), color in cells.items():
        ax.add_patch(Rectangle(
            (x0 + c * cw, y0 + r * ch), cw + 0.02, ch + 0.02,
            facecolor=color, edgecolor="none", zorder=3,
        ))


def build_overview(out_dir: Path):
    fig, ax = new_page(FIG_WIDTH_PT, OVERVIEW_H_PT)

    # TRAINING band.
    label(ax, 2.016, 7.25, "TRAINING", 7.6, TEAL, "bold", ha="left")
    line(ax, 57.6, 7.92, 505.44, 7.92, RULE_TEAL, lw=0.6)

    train_boxes = [
        (2.016, 102.528, "Privileged policies", "Height scans and full state"),
        (118.656, 115.488, "Balanced BC + DAgger", "7 terrains & rescue rollouts"),
        (248.256, 111.888, "Joint supervision", "Targets, state and contact"),
        (374.256, 131.328, "Model-soup EMA", "Single frozen weights, CFG off"),
    ]
    for x, w, title, sub in train_boxes:
        rounded(ax, x, 16.416, w, 27.648, PALE_GREEN, radius=3.0)
        label(ax, x + w / 2.0, 24.65, title, 7.5, TEAL, "bold")
        label(ax, x + w / 2.0, 35.1, sub, 6.8, TEAL)

    for x0, x1 in ((105.84, 115.95), (235.44, 245.55), (361.44, 371.55)):
        arrow(ax, x0, 30.24, x1, 30.24, TEAL, lw=0.9, head_len=2.8, head_half=1.4)

    # Dashed Model-soup EMA -> DirectPolicy-R8 connection.
    ax.plot([439.92, 439.92, 338.40, 338.40], [44.06, 49.68, 49.68, 59.88],
            color=TEAL, lw=0.85, dashes=(3.2, 1.4), solid_capstyle="butt", zorder=3)
    ax.add_patch(Polygon(
        [(338.40, 62.68), (337.00, 59.88), (339.80, 59.88)],
        closed=True, facecolor=TEAL, edgecolor=TEAL, linewidth=0.0, zorder=3.1,
    ))

    # CLOSED LOOP band.
    label(ax, 2.016, 55.5, "CLOSED LOOP", 7.6, BLUE, "bold", ha="left")
    line(ax, 74.16, 56.16, 505.44, 56.16, RULE_BLUE, lw=0.6)

    # Simulated depth box + vector thumbnail.
    rounded(ax, 2.016, 64.656, 88.848, 63.648, PALE, radius=3.0)
    label(ax, 46.44, 72.05, "Simulated depth", 7.5, NAVY, "bold")
    draw_depth_vector(ax, 10.8, 79.92, 71.28, 40.32)

    # Observation history boxes.
    rounded(ax, 103.536, 64.656, 105.408, 29.808, PALE, radius=3.0)
    label(ax, 156.24, 73.6, "Depth history", 7.5, NAVY, "bold")
    label(ax, 156.24, 84.9, "4 aligned views + ages", 6.8, NAVY)
    rounded(ax, 103.536, 102.096, 105.408, 29.808, PALE, radius=3.0)
    label(ax, 156.24, 111.05, "Body and command", 7.5, NAVY, "bold")
    label(ax, 156.24, 122.3, "4 ticks + upper-body pose", 6.8, NAVY)

    # Observation arrows into DirectPolicy-R8.
    arrow(ax, 90.864, 88.56, 102.48, 81.37, GREY, lw=0.9, head_len=3.1, head_half=1.4)
    arrow(ax, 208.80, 79.92, 224.05, 85.80, GREY, lw=0.9, head_len=3.1, head_half=1.4)
    arrow(ax, 208.80, 117.25, 224.05, 110.80, GREY, lw=0.9, head_len=3.1, head_half=1.4)

    # DirectPolicy-R8 block.
    rounded(ax, 225.936, 63.936, 131.328, 68.688, NAVY, radius=3.0)
    label(ax, 291.6, 73.35, "DirectPolicy-R8", 9.0, "white", "bold")
    rounded(ax, 234.576, 85.536, 46.368, 21.168, BLUE, radius=3.0, zorder=2)
    rounded(ax, 302.256, 85.536, 46.368, 21.168, BLUE, radius=3.0, zorder=2)
    label(ax, 257.76, 96.1, "Level 99", 7.4, "white", "bold")
    label(ax, 325.44, 96.1, "Level 49", 7.4, "white", "bold")
    arrow(ax, 281.52, 96.48, 299.55, 96.48, "white", lw=0.9, head_len=2.8, head_half=1.4)
    label(ax, 291.6, 120.35, "20 steps of targets and states", 7.0, "white")

    # Fuse and G1 model blocks.
    arrow(ax, 357.12, 96.48, 369.40, 96.48, GREY, lw=0.9, head_len=2.8, head_half=1.4)
    rounded(ax, 371.376, 69.696, 62.928, 56.448, PALE, radius=3.0)
    label(ax, 402.84, 87.15, "Fuse", 7.5, NAVY, "bold")
    label(ax, 402.84, 104.45, "Send first", 6.8, NAVY)
    label(ax, 402.84, 112.7, "of 4 slots", 6.8, NAVY)
    arrow(ax, 434.16, 96.48, 444.27, 96.48, GREY, lw=0.9, head_len=2.8, head_half=1.4)
    rounded(ax, 446.256, 69.696, 59.328, 56.448, PALE, radius=3.0)
    label(ax, 475.92, 87.15, "G1 model", 7.5, NAVY, "bold")
    label(ax, 475.92, 104.45, "Delay, slew", 6.8, NAVY)
    label(ax, 475.92, 112.7, "and PD", 6.8, NAVY)

    # Feedback path: G1 model -> simulated depth + body/command.
    ax.plot([475.92, 475.92, 46.08, 46.08],
            [126.144, 148.32, 148.32, 132.365],
            color=GREY, lw=0.9, solid_capstyle="butt", solid_joinstyle="miter", zorder=3)
    ax.add_patch(Polygon(
        [(46.08, 129.565), (44.68, 132.365), (47.48, 132.365)],
        closed=True, facecolor=GREY, edgecolor=GREY, linewidth=0.0, zorder=3.1,
    ))
    ax.plot([156.24, 156.24], [148.32, 135.966], color=GREY, lw=0.9,
            solid_capstyle="butt", zorder=3)
    ax.add_patch(Polygon(
        [(156.24, 133.166), (154.84, 135.966), (157.64, 135.966)],
        closed=True, facecolor=GREY, edgecolor=GREY, linewidth=0.0, zorder=3.1,
    ))
    label(ax, 291.8, 161.35,
          "Replan every 20 ms from new observations and the previous issued target",
          7.4, GREY)

    save_both(fig, out_dir, "overview")


# ---------------------------------------------------------------------------
# CLI and dynamic R8 summary parsing
# ---------------------------------------------------------------------------

R8_TERRAINS = {
    "stones": "stepping_stones_columns",
    "stairs_up": "stairs_up",
}


def _count_pair(item, source):
    if not isinstance(item, dict):
        raise ValueError(f"{source}: expected dict with 'passed' and 'n'")
    if "passed" not in item or "n" not in item:
        raise ValueError(f"{source}: missing required 'passed' or 'n'")
    raw_passed, raw_n = item["passed"], item["n"]
    for name, value in (("passed", raw_passed), ("n", raw_n)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not float(value).is_integer():
            raise ValueError(f"{source}: {name} must be an integer, got {value!r}")
    passed, n = int(raw_passed), int(raw_n)
    if n <= 0 or passed < 0 or passed > n:
        raise ValueError(f"{source}: invalid counts passed={passed}, n={n}")
    return passed, n


def _from_combined_256(node, terrain, source):
    if not isinstance(node, dict):
        return None
    items = node.get("items")
    if isinstance(items, dict) and terrain in items:
        return items[terrain], f"{source}.items[{terrain!r}]"
    if terrain in node:
        return node[terrain], f"{source}[{terrain!r}]"
    return None


def _combined_item(data, terrain):
    combined = data.get("eval_8task_combined")
    if isinstance(combined, dict):
        items = combined.get("items")
        if isinstance(items, dict) and terrain in items:
            return items[terrain], f"eval_8task_combined.items[{terrain!r}]"
        got = _from_combined_256(combined.get("combined_256"), terrain,
                                 "eval_8task_combined.combined_256")
        if got is not None:
            return got
    got = _from_combined_256(data.get("combined_256"), terrain, "combined_256")
    if got is not None:
        return got
    return None, None


def _terrain_pass_count(data, terrain, summary_path):
    item, source = _combined_item(data, terrain)
    if item is not None:
        passed, n = _count_pair(item, source)
        if n != MAX_TRIALS:
            raise ValueError(
                f"{source}: 32-trial denominator required, got n={n} in {summary_path}"
            )
        return passed

    counts = []
    for suite in ("eval_8task_20ms", "eval_8task_30ms"):
        suite_obj = data.get(suite)
        items = suite_obj.get("items") if isinstance(suite_obj, dict) else None
        if not isinstance(items, dict) or terrain not in items:
            raise ValueError(
                f"missing {suite}.items[{terrain!r}] and no combined 32-trial item "
                f"in {summary_path}"
            )
        passed, n = _count_pair(items[terrain], f"{suite}.items[{terrain!r}]")
        counts.append((passed, n, suite))
    total_passed = sum(c[0] for c in counts)
    total_n = sum(c[1] for c in counts)
    if total_n != MAX_TRIALS:
        detail = ", ".join(f"{suite}: passed={passed}/n={n}" for passed, n, suite in counts)
        raise ValueError(
            f"combined denominator for {terrain!r} is n={total_n}, expected {MAX_TRIALS} "
            f"({detail}) in {summary_path}"
        )
    if not (0 <= total_passed <= total_n):
        raise ValueError(
            f"combined counts for {terrain!r} invalid: passed={total_passed}, n={total_n}"
        )
    return total_passed


def load_r8_summary(path: Path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level JSON must be an object")
    stones = _terrain_pass_count(data, R8_TERRAINS["stones"], path)
    stairs = _terrain_pass_count(data, R8_TERRAINS["stairs_up"], path)
    return stones, stairs


def parse_cli(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--stones-pass", type=int, default=None,
                   help="DirectPolicy-R8 Stones passes (0..32)")
    p.add_argument("--stairs-up-pass", type=int, default=None,
                   help="DirectPolicy-R8 Stairs up passes (0..32)")
    p.add_argument("--r8-summary-json", type=Path, default=None,
                   help="aggregate_r8v3_all.py JSON (uses combined 20+30 ms, n=32)")
    p.add_argument("--out-dir", type=Path,
                   default=Path(__file__).resolve().parent / "figures_r8v3_preview",
                   help="output directory (default: figures_r8v3_preview)")
    args = p.parse_args(argv)

    stones = stairs = None
    if args.r8_summary_json is not None:
        stones, stairs = load_r8_summary(args.r8_summary_json)
    if args.stones_pass is not None:
        stones = args.stones_pass
    if args.stairs_up_pass is not None:
        stairs = args.stairs_up_pass
    if stones is None or stairs is None:
        p.error("provide --r8-summary-json or both --stones-pass and --stairs-up-pass")
    for name, val in (("stones-pass", stones), ("stairs-up-pass", stairs)):
        if not (0 <= int(val) <= MAX_TRIALS):
            p.error(f"{name} must be between 0 and {MAX_TRIALS}; got {val}")
    return args, int(stones), int(stairs)


def main(argv=None):
    args, stones, stairs = parse_cli(argv)
    build_interface(args.out_dir, stones, stairs)
    build_overview(args.out_dir)
    print(f"R8_PASS_COUNTS: stones={stones}/32 stairs_up={stairs}/32")
    print("ARCH_FIGURES_DONE:", args.out_dir)


if __name__ == "__main__":
    main()
