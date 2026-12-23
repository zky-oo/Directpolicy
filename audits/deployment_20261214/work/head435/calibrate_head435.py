"""Offline D435i head camera calibration audit & waist D455 comparison.

Runs cleanly offline on:
  - work/head435/sample.npz                      (48 frames, 23:16:18 obstacle+floor scene)
  - work/head_review/real_waist_d455_flipped.npz (2026-12-01 waist D455 ground ref)
  - Optional: open_floor_calib_20261214.npz      (if synchronized live snapshot is provided)

Does NOT touch live robot services, models, or walking control.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import head435 as h

HERE = Path(__file__).resolve().parent
AUDIT_ROOT = HERE.parent.parent
SAMPLE_NPZ = HERE / "sample.npz"
WAIST_D455_NPZ = HERE.parent / "head_review" / "real_waist_d455_flipped.npz"
OUT_JSON = HERE / "calib_comparison_20261214.json"
OUT_PNG = AUDIT_ROOT / "outputs" / "G1-head-D435i-vs-D455-calib.png"

FONT_PATH = "/System/Library/Fonts/STHeiti Medium.ttc"


def solve_torso_to_cam_rp(R_torso_h: np.ndarray, n_cam: np.ndarray) -> tuple[float, float, float]:
    """Solve (roll_deg, pitch_deg) for torso->cam (yaw=0) matching world-up normal in cam frame."""
    z_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def eval_grid(r_vals: np.ndarray, p_vals: np.ndarray) -> tuple[float, float, float]:
        best_loss = 1e9
        best_r, best_p = 0.0, 0.0
        for p in p_vals:
            cp, sp = math.cos(p), math.sin(p)
            Ry = np.array(((cp, 0.0, sp), (0.0, 1.0, 0.0), (-sp, 0.0, cp)), dtype=np.float64)
            Rt = R_torso_h @ Ry
            for r in r_vals:
                cr, sr = math.cos(r), math.sin(r)
                Rx = np.array(((1.0, 0.0, 0.0), (0.0, cr, -sr), (0.0, sr, cr)), dtype=np.float64)
                pred = (Rt @ Rx).T @ z_up
                loss = float(np.sum((pred - n_cam) ** 2))
                if loss < best_loss:
                    best_loss, best_r, best_p = loss, r, p
        return best_r, best_p, best_loss

    r0, p0, loss = eval_grid(np.linspace(-0.35, 0.35, 36), np.linspace(0.35, 1.25, 46))
    for span, n_pts in ((0.06, 25), (0.006, 25), (0.0006, 25)):
        r0, p0, loss = eval_grid(
            np.linspace(r0 - span, r0 + span, n_pts),
            np.linspace(p0 - span, p0 + span, n_pts),
        )
    return math.degrees(r0), math.degrees(p0), loss


def ransac_plane(
    depth_m: np.ndarray,
    k_up: tuple[float, float, float, float],
    row_range: tuple[int, int],
    col_range: tuple[int, int],
    thr_m: float = 0.015,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit dominant plane in robotics camera frame (X=fwd, Y=left, Z=up)."""
    fx, fy, cx, cy = k_up
    H, W = depth_m.shape
    rr, cc = np.indices((H, W))
    roi = np.zeros((H, W), dtype=bool)
    roi[row_range[0] : row_range[1], col_range[0] : col_range[1]] = True
    m = roi & np.isfinite(depth_m) & (depth_m > 0.30) & (depth_m < 4.50)
    Z = depth_m[m].astype(np.float64)
    pts = np.stack([Z, (cx - cc[m]) / fx * Z, (cy - rr[m]) / fy * Z], axis=1)

    rng = np.random.default_rng(seed)
    best_inl = None
    best_cnt = -1
    for _ in range(1500):
        idx = rng.choice(len(pts), 3, replace=False)
        p0, p1, p2 = pts[idx]
        n = np.cross(p1 - p0, p2 - p0)
        nl = float(np.linalg.norm(n))
        if nl < 1e-6:
            continue
        n /= nl
        if n[2] < 0:
            n = -n
        dp = -float(np.dot(n, p0))
        inl = np.abs(pts @ n + dp) < thr_m
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl

    assert best_inl is not None and best_cnt >= 10
    pin = pts[best_inl]
    cin = pin.mean(axis=0)
    _, _, vt = np.linalg.svd(pin - cin, full_matrices=False)
    n = vt[-1]
    if n[2] < 0:
        n = -n
    dp = -float(np.dot(n, cin))
    res_mm = np.abs(pin @ n + dp) * 1000.0
    all_res_mm = np.abs(pts @ n + dp) * 1000.0

    X_full = depth_m.astype(np.float64)
    Y_full = (cx - cc) / fx * X_full
    Z_full = (cy - rr) / fy * X_full
    height_map_m = np.where(
        np.isfinite(depth_m) & (depth_m > 0.10),
        X_full * n[0] + Y_full * n[1] + Z_full * n[2] + dp,
        np.nan,
    )
    return {
        "n_cam": [round(float(x), 5) for x in n],
        "h_cam_m": round(float(dp), 4),
        "cam_pitch_deg": round(math.degrees(math.asin(np.clip(-n[0], -1.0, 1.0))), 2),
        "cam_roll_deg": round(math.degrees(math.atan2(n[1], n[2])), 2),
        "roi_points": int(len(pts)),
        "inliers_thr_pct": round(float(best_inl.mean() * 100.0), 2),
        "inliers_med_err_mm": round(float(np.median(res_mm)), 2),
        "inliers_p95_err_mm": round(float(np.percentile(res_mm, 95)), 2),
        "inliers_rmse_mm": round(float(np.sqrt(np.mean(res_mm ** 2))), 2),
        "roi_all_med_err_mm": round(float(np.median(all_res_mm)), 2),
        "roi_all_p95_err_mm": round(float(np.percentile(all_res_mm, 95)), 2),
        "roi_all_inl15_pct": round(float((all_res_mm < 15.0).mean() * 100.0), 2),
        "roi_all_inl25_pct": round(float((all_res_mm < 25.0).mean() * 100.0), 2),
        "height_map_m": height_map_m,
    }


def pelvis_blind_span(cam_x_torso: float, h_cam: float, pitch_world_deg: float, fy: float, cy: float) -> dict[str, Any]:
    """Compute pelvis-frame ground visibility span and blind zone."""
    cam_x = h.TORSO_OFFSET[0] + cam_x_torso
    v_bot = math.degrees(math.atan((269.0 - cy) / fy))
    v_bot_pm = math.degrees(math.atan((264.0 - cy) / fy))
    out: dict[str, Any] = {
        "cam_x_pelvis_m": round(cam_x, 4),
        "h_cam_m": round(h_cam, 4),
        "pitch_world_deg": round(pitch_world_deg, 2),
    }
    for key, dz in (("flat", 0.0), ("step_down_16cm", -0.16), ("step_up_16cm", +0.16)):
        he = h_cam - dz
        xn = cam_x + he / math.tan(math.radians(pitch_world_deg + v_bot))
        xn_pm = cam_x + he / math.tan(math.radians(pitch_world_deg + v_bot_pm))
        xf = cam_x + math.sqrt(max(0.0, 2.0 ** 2 - he ** 2))
        out[key] = {
            "x_near_raw_m": round(xn, 3),
            "x_near_pm_m": round(xn_pm, 3),
            "axial_near_m": round(he / math.sin(math.radians(pitch_world_deg + v_bot)), 3),
            "x_far_2m_m": round(xf, 3),
            "span_2m_m": round(xf - xn, 3),
        }
    return out


def _color_depth(d: np.ndarray, mask: np.ndarray, dmin: float = 0.4, dmax: float = 3.8) -> Image.Image:
    stops = np.array([
        [251, 216, 106], [239, 113, 75], [198, 68, 109], [94, 59, 148],
        [36, 67, 139], [25, 130, 146], [74, 175, 161],
    ], dtype=np.float64)
    xp = np.linspace(dmin, dmax, len(stops))
    val = np.clip(np.where(mask, d, dmax), dmin, dmax)
    rgb = np.stack([np.interp(val, xp, stops[:, ch]) for ch in range(3)], axis=-1)
    rgb[~mask] = (8, 16, 29)
    return Image.fromarray(rgb.astype(np.uint8), "RGB")


def _color_signed(err_cm: np.ndarray, mask: np.ndarray, lim_cm: float = 6.0) -> Image.Image:
    stops = np.array([
        [28, 78, 148], [108, 166, 216], [244, 247, 250], [234, 132, 108], [176, 36, 56],
    ], dtype=np.float64)
    xp = np.linspace(-lim_cm, lim_cm, len(stops))
    val = np.clip(np.where(mask, err_cm, 0.0), -lim_cm, lim_cm)
    rgb = np.stack([np.interp(val, xp, stops[:, ch]) for ch in range(3)], axis=-1)
    rgb[~mask] = (8, 16, 29)
    return Image.fromarray(rgb.astype(np.uint8), "RGB")


def render_comparison_chart(
    head_med: np.ndarray,
    head_err_cm: np.ndarray,
    head_fit_desc: str,
    waist_err_cm: np.ndarray,
    waist_valid: np.ndarray,
    k_up: tuple[float, float, float, float],
    head_h: float,
    head_fit_pitch: float,
    waist_h: float,
    out_path: Path,
) -> None:
    out = Image.new("RGB", (1340, 1060), "#f5f8fb")
    g = ImageDraw.Draw(out)

    def label(x: float, y: float, s: str, sz: int = 20, col: str = "#14283d", anchor: str = "lt") -> None:
        f = ImageFont.truetype(FONT_PATH, sz)
        g.text((x, y), s, font=f, fill=col, anchor=anchor)

    def panel(col: int, row: int, title: str, sub: str) -> tuple[int, int]:
        x = 46 + col * 644
        y = 128 + row * 428
        label(x, y, title, 25)
        label(x, y + 34, sub, 17, "#52637a")
        return x, y + 68

    label(46, 30, "G1 头部 D435i   /   地面拟合对比与可视窗评估", 34)
    label(48, 82, "2026-12-14  ·  480 × 270  ·  解旋转还原（180°）后同口径对比腰部 D455 基准（只读）", 18, "#52637a")

    label(830, 38, "-6 cm", 16)
    sbar = _color_signed(np.linspace(-6.0, 6.0, 240).reshape(1, -1), np.ones((1, 240), bool), 6.0)
    out.paste(sbar.resize((240, 16)), (892, 39))
    label(1140, 38, "+6 cm（红偏高/蓝偏低）", 16)
    g.rectangle((892, 68, 907, 83), fill=(8, 16, 29))
    label(916, 67, "无有效深度（立体盲区/空洞）", 16, "#52637a")

    px, py = panel(0, 0, "01  头部 D435i 实测深度（解旋转 180° 后）", "左侧约 6 列窄立体盲区；背景地面与近处 0.41 m 物体已正立还原")
    m_head = np.isfinite(head_med) & (head_med > 0.1) & (head_med < 5.0)
    out.paste(_color_depth(head_med, m_head, 0.4, 3.8).resize((608, 342), Image.Resampling.NEAREST), (px, py))

    px, py = panel(1, 0, "02  头部 D435i 相对拟合平地残差（±6 cm）", head_fit_desc)
    out.paste(_color_signed(head_err_cm, np.isfinite(head_err_cm), 6.0).resize((608, 342), Image.Resampling.NEAREST), (px, py))

    px, py = panel(0, 1, "03  腰部 D455 平地高度残差基准（2026-12-01）", "全地面均匀 ±0.5 cm（med=3.3 mm，内点 87.5%），仅右缘 18 列盲区")
    out.paste(_color_signed(waist_err_cm, waist_valid, 6.0).resize((608, 342), Image.Resampling.NEAREST), (px, py))

    px, py = panel(1, 1, "04  骨盆坐标系地面可视窗对比（平地与下阶 -16 cm）", "当前实测倾角下脚前盲区相近（0.45 vs 0.46 m），头部 2 m 最远短约 26 cm")
    g.rectangle((px, py, px + 607, py + 341), fill="#ffffff", outline="#d7e2ea")

    def X(v: float) -> int:
        return px + 54 + int(v / 2.2 * 525)

    def Z(v: float) -> int:
        return py + 286 - int((v + 0.20) / 1.55 * 245)

    for zg in [0.0, 0.2, 0.4, 0.8, 1.2]:
        g.line((X(0), Z(zg), X(2.15), Z(zg)), fill="#d7e2ea" if zg != 0 else "#6e8299", width=2 if zg == 0 else 1)
        label(px + 44, Z(zg), f"{zg:.1f}", 14, "#596b7c", "rm")
    for xg in [0.0, 0.4, 0.8, 1.2, 1.6, 2.0]:
        g.line((X(xg), Z(-0.18), X(xg), Z(1.30)), fill="#e6edf3", width=1)
        label(X(xg), Z(-0.18) + 12, f"{xg:.1f}", 14, "#596b7c", "mt")
    label(px + 18, py + 12, "相对足底 Z / m", 15, "#52637a")
    label(px + 585, py + 318, "骨盆前向 X_pelvis / m", 15, "#52637a", "rt")

    g.rectangle((X(-0.02), Z(0.03), X(0.14), Z(0.0)), fill="#334e68")
    label(X(0.06), Z(0.05), "足底", 13, "#334e68", "mb")

    # Waist D455: [0.46, 1.87]
    g.line((X(0.460), Z(0.03), X(1.867), Z(0.03)), fill="#00867e", width=7)
    g.line((X(0.086), Z(waist_h), X(0.460), Z(0.03)), fill="#00867e", width=2)
    g.line((X(0.086), Z(waist_h), X(1.867), Z(0.03)), fill="#99cfcb", width=1)
    # Head D435i fitted (~44 deg -> 0.45..1.61)
    g.line((X(0.454), Z(-0.05), X(1.606), Z(-0.05)), fill="#bd4155", width=7)
    g.line((X(0.054), Z(head_h), X(0.454), Z(-0.05)), fill="#bd4155", width=2)
    g.line((X(0.054), Z(head_h), X(1.606), Z(-0.05)), fill="#eab5bf", width=1)
    # Head nominal 47.6: [0.37, 1.61]
    g.line((X(0.368), Z(-0.11), X(1.606), Z(-0.11)), fill="#d97706", width=6)

    # Down-stair (-16 cm) comparison bars at bottom-right inset label
    g.ellipse((X(0.086) - 6, Z(waist_h) - 6, X(0.086) + 6, Z(waist_h) + 6), fill="#00867e")
    g.ellipse((X(0.054) - 6, Z(head_h) - 6, X(0.054) + 6, Z(head_h) + 6), fill="#bd4155")
    label(X(0.11), Z(waist_h) + 2, "腰 D455 (0.91 m, 39.1°)", 14, "#00867e", "lt")
    label(X(0.10), Z(head_h) - 4, "头 D435i (1.26 m)", 14, "#bd4155", "lb")

    label(X(2.10), Z(1.42), "腰 D455 平地: [0.46, 1.87] m (下阶 [0.53, 1.78])", 14, "#00867e", "rt")
    label(X(2.10), Z(1.29), "头实测 44.0°: [0.45, 1.61] m (下阶 [0.50, 1.46])", 14, "#bd4155", "rt")
    label(X(2.10), Z(1.16), "头实测近场 41.4°: [0.52, 1.61] m (下阶 [0.58, 1.46])", 14, "#9d174d", "rt")
    label(X(2.10), Z(1.03), "头 URDF标称 47.6°: [0.37, 1.61] m (下阶 [0.41, 1.46])", 14, "#d97706", "rt")

    label(46, 1006, "注：头部 D435i 实测存在 5–7 cm 弯曲与 3.2° 跨距离俯角漂移，尚未通过标定门禁，禁止固化为已标定外参。", 18, "#52637a")
    out.save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--open-floor-npz", type=Path, default=None, help="Optional live synchronized open-floor NPZ")
    args = ap.parse_args()

    cfg = h.load_head_config()
    dw = np.load(WAIST_D455_NPZ, allow_pickle=False)
    waist_d = dw["depth_mm"].astype(np.float64) * 0.001
    waist_k = (float(dw["fx"]), float(dw["fy"]), float(dw["cx"]), float(dw["cy"]))
    waist_fit = ransac_plane(waist_d, waist_k, (0, 270), (0, 480), thr_m=0.015)

    # Always evaluate 48-frame sample.npz (23:16:18 obstacle+floor scene)
    ds = np.load(SAMPLE_NPZ, allow_pickle=False)
    frames_up = []
    k_fl = None
    for raw in ds["frames"]:
        p = h.parse_native_frame_bytes(bytes(raw))
        k_fl = p["k_flipped"]
        frames_up.append(h.unrotate_depth_180(p["depth_m_flipped"]))
    stack = np.stack(frames_up, axis=0)
    k_up = h.unrotate_k_180(k_fl, 480, 270)
    sample_med = np.nanmedian(np.where((stack > 0.1) & (stack < 6.0), stack, np.nan), axis=0)
    av = ((stack > 0.1) & (stack < 5.0)).all(axis=0)
    sample_std_mm = np.std(stack[:, av], axis=0) * 1000.0
    sample_pmed = np.median(stack[:, av], axis=0)

    sample_noise = {}
    for lo, hi in ((0.3, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0)):
        m = (sample_pmed >= lo) & (sample_pmed < hi)
        if m.any():
            sample_noise[f"{lo:.1f}_{hi:.1f}m"] = {
                "pixels": int(m.sum()),
                "std_med_mm": round(float(np.median(sample_std_mm[m])), 2),
                "std_p95_mm": round(float(np.percentile(sample_std_mm[m], 95)), 2),
            }

    sample_bands = {
        "full_r0_269": ransac_plane(sample_med, k_up, (0, 270), (0, 480), thr_m=0.015),
        "bottom_r135_269": ransac_plane(sample_med, k_up, (135, 270), (0, 480), thr_m=0.015),
        "center_bot_r135_265_c60_420": ransac_plane(sample_med, k_up, (135, 265), (60, 420), thr_m=0.020),
    }

    pelvis_z_std = 0.7842
    h_waist_std = pelvis_z_std + h.TORSO_OFFSET[2] + 0.0813
    h_head_std = pelvis_z_std + h.TORSO_OFFSET[2] + float(cfg["xyz_m"][2])
    spans = {
        "waist_d455_39.08deg": pelvis_blind_span(0.0900, h_waist_std, 39.08, 245.432, 135.397),
        "head_d435i_nominal_47.6deg": pelvis_blind_span(0.0576235, h_head_std, 47.60, k_up[1], k_up[3]),
        "head_d435i_openfloor_full_44.0deg": pelvis_blind_span(0.0576235, h_head_std, 43.99, k_up[1], k_up[3]),
        "head_d435i_openfloor_near_41.4deg": pelvis_blind_span(0.0576235, h_head_std, 41.43, k_up[1], k_up[3]),
    }

    # If optional open-floor NPZ is supplied, fit that; otherwise use sample_med for visualization
    if args.open_floor_npz is not None and args.open_floor_npz.is_file():
        snap = np.load(args.open_floor_npz, allow_pickle=False)
        vis_med = snap["med_depth_upright_m"].astype(np.float64)
        vis_fit = ransac_plane(vis_med, k_up, (60, 270), (40, 440), thr_m=0.020)
        vis_desc = f"开阔平地 ROI med={vis_fit['inliers_med_err_mm']} mm（15 mm 内点率={vis_fit['roi_all_inl15_pct']}%）"
    else:
        vis_med = sample_med
        vis_fit = sample_bands["bottom_r135_269"]
        vis_desc = f"sample.npz 底部平地拟合 med={vis_fit['inliers_med_err_mm']} mm（中央橙红为 +0.41 m 物体）"

    out_summary = {
        "sample_npz_2316_stats": {
            "frames": len(frames_up),
            "holes_pct": round(float((stack == 0).mean() * 100.0), 2),
            "valid_01_20_pct": round(float(((stack > 0.1) & (stack < 2.0)).mean() * 100.0), 2),
            "valid_01_50_pct": round(float(((stack > 0.1) & (stack < 5.0)).mean() * 100.0), 2),
            "temporal_noise_by_range": sample_noise,
            "floor_fits": {k: {kk: vv for kk, vv in v.items() if kk != "height_map_m"} for k, v in sample_bands.items()},
        },
        "waist_d455_reference_20261201": {
            "holes_pct": round(float((waist_d == 0).mean() * 100.0), 2),
            "valid_01_20_pct": round(float(((waist_d > 0.1) & (waist_d < 2.0)).mean() * 100.0), 2),
            "valid_01_50_pct": round(float(((waist_d > 0.1) & (waist_d < 5.0)).mean() * 100.0), 2),
            **{k: v for k, v in waist_fit.items() if k != "height_map_m"},
        },
        "pelvis_ground_visibility_spans": spans,
        "calibration_gate_passed": False,
    }
    OUT_JSON.write_text(json.dumps(out_summary, indent=2) + "\n")

    render_comparison_chart(
        head_med=vis_med,
        head_err_cm=vis_fit["height_map_m"] * 100.0,
        head_fit_desc=vis_desc,
        waist_err_cm=waist_fit["height_map_m"] * 100.0,
        waist_valid=(waist_d > 0.1) & (waist_d < 5.0),
        k_up=k_up,
        head_h=h_head_std,
        head_fit_pitch=43.99,
        waist_h=h_waist_std,
        out_path=OUT_PNG,
    )
    print(json.dumps({"out_json": str(OUT_JSON), "out_png": str(OUT_PNG), "sample_fits": out_summary["sample_npz_2316_stats"]["floor_fits"]}, indent=2))


if __name__ == "__main__":
    main()
