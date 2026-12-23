"""CPU-only offline verification for the isolated 25-deg nominal slopes cap."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

# Enforce strict CPU-only execution before importing torch / isaacgym / holosoma.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

for _p in (
    "/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts",
    "/data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts",
    "/data/g1_stairs_work/r6_allterrain_20261219/r6d/scripts",
    "/data/g1_stairs_work/r6_allterrain_20261219/r6b/scripts",
    "/data/g1_stairs_work/il_r2_20261215/scripts",
    "/data/g1_stairs_work/multiskill_20261206/scripts",
    "/data/g1_stairs_work/g1_waist_d455_20261201",
    "/data/g1_stairs_work/ref_runtime/reference/teacher_screening",
    "/data/g1_stairs_work/ref_runtime/reference/teacher_recording_v2",
    "/data/g1_stairs_work/ref_runtime",
    "/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import screen_teachers as core  # IsaacGym must precede torch
import h5py
import numpy as np
import torch

from holosoma.config_types.terrain import MeshType
from holosoma.simulator.shared.terrain import Terrain
from holosoma.utils import sim_utils
from wave2_presets import install_wave2_terrains

import collect_r6e_fix_vy0_regular as reg_collect
import eval_r6e_diag_regular as reg_eval
from r6e_fix_slopes_cap import (
    DEFAULT_REGULAR_MAX_ANGLE_DEG,
    DEFAULT_REGULAR_MAX_RATIO,
    SLOPES_PROFILE_LEGACY,
    SLOPES_PROFILE_REGULAR,
    SlopesCapState,
    assert_compatible_slopes_profiles,
    resolve_slopes_profile,
    slopes_cap_patch,
    slopes_h5_attrs,
    slopes_json_fields,
    verify_slopes_cap_state,
)

REPO = Path("/data/g1_stairs_work/ref_runtime")
ACCEPTED_DIR = Path("/data/g1_stairs_work/multiskill_20261206/teachers/accepted")
OUT_JSON = Path(
    "/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/cpu_audit/slopes_cap_25deg/slopes_cap_cpu_audit.json"
)
S400_CKPT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p10_s400_v2/student_final.pt")

BASELINE_SHA256 = {
    "/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma/holosoma/simulator/shared/terrain.py":
        "e93bce4b0ed364cde738ef687cee21f53dba52672f035c748ae64a954bbdf738",
    "/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma/holosoma/utils/terrain_utils.py":
        "3d84aeeb2676629449b7a03ac5eba641c40f33da0cad788e6d3c4302357c287c",
    "/data/g1_stairs_work/multiskill_20261206/scripts/wave2_presets.py":
        "2edc5f17977f88fe13c9da799d29389feba906a06c44da51cc5976f016408d3f",
    "/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py":
        "9223e6df262fb95d495f7e548aad20c48ada86c4d706a671836a66b306c26463",
    "/data/g1_stairs_work/r6_allterrain_20261219/r6d/scripts/eval_r6d_onboard.py":
        "bc9d8c98640027f5ee989b8b76f9dd8df2e11217f957e5ba070e136dd8fcc01f",
    "/data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts/eval_r6e_diag.py":
        "f57ab1cf30df367767c2ba0df2ea4e694ccaccd3ee32db01fa539841e4a40efb",
    "/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts/collect_r6e_fix_vy0.py":
        "758a408d149f9b36e76174993dfeebafbad2776ed034f4b9d1c99105f1c2e5f0",
    str(S400_CKPT):
        "f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rng_digest() -> str:
    st = np.random.get_state()
    h = hashlib.sha256()
    h.update(st[0].encode("ascii"))
    h.update(st[1].tobytes())
    h.update(str(st[2:]).encode("ascii"))
    return h.hexdigest()


def terrain_snapshot(t: Terrain) -> Dict[str, Any]:
    return {
        "hf": t.height_field_raw.copy(),
        "verts": np.asarray(t.mesh.vertices).copy(),
        "faces": np.asarray(t.mesh.faces).copy(),
        "x_edge": np.asarray(t.x_edge_mask).copy(),
        "y_edge": np.asarray(t.y_edge_mask).copy(),
        "origins": np.asarray(t._env_origins).copy(),
        "type_grid": np.asarray(t.terrain_type_grid).copy(),
        "length_px": int(t._length_per_env_pixels),
        "width_px": int(t._width_per_env_pixels),
        "spacing_px": int(t._spacing_pixels),
        "border_px": int(t._border),
        "hs": float(t.horizontal_scale),
        "vs": float(t.vertical_scale),
        "num_rows": int(t._num_rows),
        "num_cols": int(t._num_cols),
        "rng": rng_digest(),
    }


def assert_snapshots_equal(a: Dict[str, Any], b: Dict[str, Any], label: str) -> None:
    assert a["rng"] == b["rng"], f"{label}: RNG digest mismatch {a['rng']} != {b['rng']}"
    for key in ("hf", "verts", "faces", "x_edge", "y_edge", "origins", "type_grid"):
        assert a[key].shape == b[key].shape, f"{label}: {key} shape {a[key].shape} != {b[key].shape}"
        assert np.array_equal(a[key], b[key]), (
            f"{label}: {key} mismatch, max_abs_diff="
            f"{float(np.max(np.abs(a[key].astype(np.float64) - b[key].astype(np.float64))))}"
        )


def tile_slice(snap: Dict[str, Any], row: int, col: int) -> Tuple[slice, slice]:
    sx = snap["border_px"] + row * (snap["length_px"] + snap["spacing_px"])
    sy = snap["border_px"] + col * (snap["width_px"] + snap["spacing_px"])
    return slice(sx, sx + snap["length_px"]), slice(sy, sy + snap["width_px"])


def measure_tile_angles(tile_hf: np.ndarray, hs: float, vs: float, platform_size: float) -> Dict[str, Any]:
    """Measure along robot's real +x walking direction outward from center platform.

    In Holosoma pyramid_sloped_terrain (160x160, hs=0.05, platform_size=2.0),
    clipping uses (x1, y1) = (60, 60) -> xx*yy = 0.5625, so centerline y=80 is
    clipped flat across x=45..115. Slice x=118..158 (inclusive) is strictly
    unclipped and excludes both platform shoulder and outer boundary:
      - slope_up (param < 0, center lower than border): rises along +x -> ratio > 0
      - slope_down (param > 0, center higher than border): descends along +x -> ratio < 0
    """
    w, l = tile_hf.shape
    cx = w // 2
    cy = l // 2
    pf_half = int(platform_size / hs / 2)
    # Clip threshold at platform corner (x1=cx-pf_half, y1=cy-pf_half)
    x_lo = 118
    x_hi = 159  # exclusive -> indices 118..158
    if w != 160:
        clip_frac = ((cx - pf_half) / float(cx)) * ((cy - pf_half) / float(cy))
        unclip_start = int(math.ceil(w - clip_frac * cx)) + 3
        x_lo = min(w - 4, max(cx + pf_half + 1, unclip_start))
        x_hi = w - 1

    xs = np.arange(x_lo, x_hi, dtype=np.float64) * hs
    zs = tile_hf[x_lo:x_hi, cy].astype(np.float64) * vs
    dz_dx = np.diff(zs) / hs
    local_deg = np.degrees(np.arctan(np.abs(dz_dx)))
    slope_fit = float(np.polyfit(xs, zs, 1)[0])
    macro_deg = math.degrees(math.atan(abs(slope_fit)))

    # Strictly unclipped 2D ramp strip inside platform width [y1:y2]
    y_lo = max(1, cy - pf_half)
    y_hi = min(l - 1, cy + pf_half + 1)
    patch_z = tile_hf[x_lo:x_hi, y_lo:y_hi].astype(np.float64) * vs
    gx = np.diff(patch_z, axis=0)[:, :-1] / hs
    gy = np.diff(patch_z, axis=1)[:-1, :] / hs
    g2d_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    # Verify heightfield itself was strictly unclipped over x_lo..x_hi-1 on centerline
    return {
        "walk_dir": "+x_from_center",
        "ramp_x_cells_inclusive": [int(x_lo), int(x_hi - 1)],
        "ramp_y_center": int(cy),
        "signed_macro_fit_ratio": round(slope_fit, 6),
        "centerline_macro_fit_deg": round(macro_deg, 4),
        "centerline_local_cell_deg_min": round(float(local_deg.min()), 4),
        "centerline_local_cell_deg_mean": round(float(local_deg.mean()), 4),
        "centerline_local_cell_deg_p95": round(float(np.percentile(local_deg, 95)), 4),
        "centerline_local_cell_deg_max": round(float(local_deg.max()), 4),
        "ramp_2d_grad_deg_p95": round(float(np.percentile(g2d_deg, 95)), 4),
        "ramp_2d_grad_deg_max": round(float(g2d_deg.max()), 4),
        "tile_max_abs_height_m": round(float(np.max(np.abs(tile_hf.astype(np.float64) * vs))), 4),
        "int16_dz_counts": {
            str(int(k)): int(v)
            for k, v in zip(*np.unique(np.abs(np.diff(tile_hf[x_lo:x_hi, cy])), return_counts=True))
        },
    }


def make_terrain_cfg_from_teacher(
    teacher_pt: Path,
    terrain_name: str,
    *,
    num_envs: int,
    num_cols: int,
    seed: int,
    seconds: float,
    vx: float,
    static_mu: float,
    dynamic_mu: float,
    is_flat: bool = False,
    curriculum: bool = True,
    terrain_config_override: Optional[Dict[str, float]] = None,
    slopes_roughness_override: Optional[bool] = None,
    spacing_size_override: Optional[float] = None,
    border_size_override: Optional[float] = None,
):
    ckpt = torch.load(teacher_pt, map_location="cpu", weights_only=True)
    ns = argparse.Namespace(
        repo=REPO,
        terrain=("stairs_up" if is_flat else terrain_name),
        num_envs=num_envs,
        seed=seed,
        seconds=seconds,
        vx=vx,
        friction_static=static_mu,
        friction_dynamic=dynamic_mu,
    )
    cfg = core.add_clean_camera(core.configure(ckpt, ns))
    tt = cfg.terrain.terrain_term
    if is_flat:
        return replace(
            tt,
            mesh_type=MeshType.PLANE,
            curriculum=False,
            terrain_config={},
            max_init_terrain_level=0,
            static_friction=float(static_mu),
            dynamic_friction=float(dynamic_mu),
        )
    overrides: Dict[str, Any] = dict(
        num_rows=10,
        num_cols=num_cols,
        curriculum=curriculum,
        terrain_config=dict(terrain_config_override) if terrain_config_override is not None else {terrain_name: 1.0},
        static_friction=float(static_mu),
        dynamic_friction=float(dynamic_mu),
    )
    if slopes_roughness_override is not None:
        overrides["slopes_roughness"] = bool(slopes_roughness_override)
    if spacing_size_override is not None:
        overrides["spacing_size"] = float(spacing_size_override)
    if border_size_override is not None:
        overrides["border_size"] = float(border_size_override)
    if terrain_name == "gap":
        overrides.update(gap_size_max=0.60, gap_depth_range=[0.4, 1.0], raw_base_height_terrain_mask=["gap"])
    elif terrain_name in ("low_platforms", "low_platforms_single"):
        overrides.update(spacing_size=1.0, raw_base_height_terrain_mask=[])
        overrides["spawn"] = replace(tt.spawn, xy_offset_range=0.20, xy_offset_terrain_mask=[])
    elif terrain_name == "stepping_stones_columns":
        overrides["spawn"] = replace(tt.spawn, xy_offset_range=0.05, xy_offset_terrain_mask=[])
    return replace(tt, **overrides)


@contextmanager
def quiet_stdout():
    old = sys.stdout
    sys.stdout = io.StringIO()
    try:
        yield
    finally:
        sys.stdout = old


def make_single_tile_host(tt) -> Terrain:
    host = Terrain.__new__(Terrain)
    host._cfg = tt
    host._max_slope = float(tt.max_slope)
    host._horizontal_scale = float(tt.horizontal_scale)
    host._vertical_scale = float(tt.vertical_scale)
    host._length_per_env_pixels = int(tt.terrain_length / tt.horizontal_scale)
    host._width_per_env_pixels = int(tt.terrain_width / tt.horizontal_scale)
    return host


def build_single_tile(tt, terrain_type: str, difficulty: float, seed: int, mode: str):
    host = make_single_tile_host(tt)
    np.random.seed(seed)
    if mode == "unpatched":
        sub = host.make_terrain(terrain_type, difficulty)
        return sub.height_field_raw.copy(), rng_digest(), None
    spec = resolve_slopes_profile(mode)
    with slopes_cap_patch(spec) as st:
        sub = host.make_terrain(terrain_type, difficulty)
    return sub.height_field_raw.copy(), rng_digest(), st


def build_with_mode(tt, num_envs: int, seed: int, mode: str) -> Tuple[Dict[str, Any], Optional[SlopesCapState]]:
    np.random.seed(seed)
    if mode == "unpatched":
        with quiet_stdout():
            t = Terrain(tt, num_robots=num_envs)
        return terrain_snapshot(t), None
    spec = resolve_slopes_profile(mode)
    with slopes_cap_patch(spec) as st:
        with quiet_stdout():
            t = Terrain(tt, num_robots=num_envs)
    return terrain_snapshot(t), st


def check_baselines() -> Dict[str, Dict[str, Any]]:
    res = {}
    for p, expected in BASELINE_SHA256.items():
        actual = sha256_file(p)
        assert actual == expected, f"Baseline file changed: {p}: {actual} != {expected}"
        res[p] = {"sha256": actual, "unchanged": True}
    return res


def run_stage1_single_tile_checks() -> Dict[str, Any]:
    """Fast single-tile direction, clamping, RNG, and nominal-vs-quantized-local-angle check."""
    slopes_pt = ACCEPTED_DIR / "slopes.pt"
    eval_ref_pt = ACCEPTED_DIR / "stairs_up.pt"
    directional: Dict[str, Any] = {}

    for rough in (False, True):
        for tname in ("slope_up", "slope_down"):
            tt = make_terrain_cfg_from_teacher(
                slopes_pt, tname, num_envs=16, num_cols=1, seed=61224201,
                seconds=14.0, vx=0.50, static_mu=1.0, dynamic_mu=0.85,
                slopes_roughness_override=rough,
            )
            # In Holosoma: slope_up passes slope=-r (center lower, rises along +x -> macro_fit > 0)
            #              slope_down passes slope=+r (center higher, descends along +x -> macro_fit < 0)
            expected_param_sign = -1.0 if tname == "slope_up" else 1.0
            level_rows = {}
            for lv in (2, 4, 6, 7, 8, 9):
                diff_f = lv / 10.0
                seed = 61224201 + lv
                hf_raw, rng_raw, _ = build_single_tile(tt, tname, diff_f, seed, "unpatched")
                hf_leg, rng_leg, st_leg = build_single_tile(tt, tname, diff_f, seed, SLOPES_PROFILE_LEGACY)
                hf_cap, rng_cap, st_cap = build_single_tile(tt, tname, diff_f, seed, SLOPES_PROFILE_REGULAR)
                assert st_leg is not None and st_cap is not None
                assert np.array_equal(hf_raw, hf_leg) and rng_raw == rng_leg
                assert rng_cap == rng_leg
                assert len(st_cap.records) == 1

                orig_ratio = diff_f * float(tt.max_slope)
                app_ratio = min(orig_ratio, DEFAULT_REGULAR_MAX_RATIO)
                hf_diff = int(np.max(np.abs(hf_cap.astype(np.int32) - hf_leg.astype(np.int32))))
                if lv in (2, 4, 6):
                    assert hf_diff == 0, f"{tname} rough={rough} L{lv}: diff={hf_diff}"
                    assert not st_cap.records[0]["was_clamped"]
                else:
                    assert hf_diff > 0, f"{tname} rough={rough} L{lv}: expected clamping diff>0"
                    assert st_cap.records[0]["was_clamped"]
                    assert abs(st_cap.records[0]["applied_ratio"] - expected_param_sign * DEFAULT_REGULAR_MAX_RATIO) < 1e-12

                leg_ang = measure_tile_angles(hf_leg, float(tt.horizontal_scale), float(tt.vertical_scale), float(tt.platform_size))
                cap_ang = measure_tile_angles(hf_cap, float(tt.horizontal_scale), float(tt.vertical_scale), float(tt.platform_size))

                # Actual +x walking direction check:
                # slope_up: expected_param_sign=-1 -> signed_macro_fit_ratio > 0
                # slope_down: expected_param_sign=+1 -> signed_macro_fit_ratio < 0
                assert cap_ang["signed_macro_fit_ratio"] * (-expected_param_sign) > 0.0, (
                    f"{tname} rough={rough} L{lv}: wrong +x walk slope sign {cap_ang['signed_macro_fit_ratio']}"
                )
                assert leg_ang["signed_macro_fit_ratio"] * (-expected_param_sign) > 0.0

                if not rough:
                    expected_nom = math.degrees(math.atan(app_ratio))
                    assert abs(cap_ang["centerline_macro_fit_deg"] - expected_nom) < 0.15, (
                        f"{tname} smooth L{lv}: macro_fit={cap_ang['centerline_macro_fit_deg']} vs nominal={expected_nom:.4f}"
                    )
                    if lv in (7, 8, 9):
                        # Smooth 25-deg int16 quantization produces 4-unit (21.80 deg) and 5-unit (26.57 deg) steps
                        assert cap_ang["centerline_local_cell_deg_max"] > 25.0
                        assert cap_ang["centerline_local_cell_deg_min"] < 25.0

                level_rows[f"L{lv}"] = {
                    "bit_identical_to_legacy": (hf_diff == 0),
                    "hf_max_abs_diff_units": hf_diff,
                    "nominal_orig_deg": round(math.degrees(math.atan(orig_ratio)), 4),
                    "nominal_applied_deg": round(math.degrees(math.atan(app_ratio)), 4),
                    "nominal_applied_ratio_signed": round(expected_param_sign * app_ratio, 6),
                    "legacy_angles": leg_ang,
                    "cap_25deg_angles": cap_ang,
                }
            directional[f"{tname}_{'rough' if rough else 'smooth'}"] = {
                "rng_bit_identical": True,
                "levels": level_rows,
            }

    # Verify other slope funcs on single tiles (smooth_slope, rough_slope, slope ridge) + eval ref max_slope=0.70
    other_single: Dict[str, Any] = {}
    for label, pt, tname in (
        ("smooth_slope_075", slopes_pt, "smooth_slope"),
        ("rough_slope_075", slopes_pt, "rough_slope"),
        ("slope_ridge_075", slopes_pt, "slope"),
        ("slope_up_eval_ref_070", eval_ref_pt, "slope_up"),
        ("slope_down_eval_ref_070", eval_ref_pt, "slope_down"),
    ):
        tt = make_terrain_cfg_from_teacher(
            pt, tname, num_envs=16, num_cols=1, seed=61224301,
            seconds=14.0, vx=0.50, static_mu=1.0, dynamic_mu=0.85,
        )
        per_lv = {}
        for lv in (2, 4, 6, 7, 8, 9):
            hf_raw, rng_raw, _ = build_single_tile(tt, tname, lv / 10.0, 61224301 + lv, "unpatched")
            hf_leg, rng_leg, _ = build_single_tile(tt, tname, lv / 10.0, 61224301 + lv, SLOPES_PROFILE_LEGACY)
            hf_cap, rng_cap, st_cap = build_single_tile(tt, tname, lv / 10.0, 61224301 + lv, SLOPES_PROFILE_REGULAR)
            assert st_cap is not None
            assert np.array_equal(hf_raw, hf_leg) and rng_raw == rng_leg and rng_cap == rng_leg
            hf_diff = int(np.max(np.abs(hf_cap.astype(np.int32) - hf_leg.astype(np.int32))))
            if lv <= 6:
                assert hf_diff == 0 and not st_cap.records[0]["was_clamped"]
            else:
                assert hf_diff > 0 and st_cap.records[0]["was_clamped"]
                assert abs(abs(st_cap.records[0]["applied_ratio"]) - DEFAULT_REGULAR_MAX_RATIO) < 1e-12
            per_lv[f"L{lv}"] = {
                "diff_units": hf_diff,
                "clamped": bool(st_cap.records[0]["was_clamped"]),
                "applied_nominal_deg": round(float(st_cap.records[0]["applied_nominal_deg"]), 4),
            }
        other_single[label] = {"rng_bit_identical": True, "cfg_max_slope": float(tt.max_slope), "levels": per_lv}

    return {"directional_and_angle_breakdown": directional, "other_slope_methods_single_tile": other_single}


def run_curriculum_slopes_case(
    label: str,
    teacher_pt: Path,
    seed: int,
    num_cols: int,
) -> Dict[str, Any]:
    tt = make_terrain_cfg_from_teacher(
        teacher_pt, "slopes", num_envs=16, num_cols=num_cols, seed=seed,
        seconds=14.0, vx=0.50, static_mu=1.0, dynamic_mu=0.85,
    )
    snap_raw, _ = build_with_mode(tt, 16, seed, "unpatched")
    snap_leg, st_leg = build_with_mode(tt, 16, seed, SLOPES_PROFILE_LEGACY)
    snap_cap, st_cap = build_with_mode(tt, 16, seed, SLOPES_PROFILE_REGULAR)
    assert st_leg is not None and st_cap is not None

    assert_snapshots_equal(snap_raw, snap_leg, f"{label}:unpatched_vs_legacy")
    assert snap_cap["rng"] == snap_leg["rng"], f"{label}: RNG diverged!"
    verify_slopes_cap_state(st_leg, terrain_name="slopes", is_flat=False)
    verify_slopes_cap_state(st_cap, terrain_name="slopes", is_flat=False)

    assert len(st_cap.records) == 10 * num_cols
    dirs_leg = [r["direction"] for r in st_leg.records]
    dirs_cap = [r["direction"] for r in st_cap.records]
    assert dirs_leg == dirs_cap, f"{label}: direction sign mismatch!"
    assert "up" in dirs_cap and "down" in dirs_cap, f"{label}: expected both up and down tiles"

    clamped_tiles = 0
    for r in range(10):
        for c in range(num_cols):
            sx, sy = tile_slice(snap_cap, r, c)
            diff = int(np.max(np.abs(snap_cap["hf"][sx, sy].astype(np.int32) - snap_leg["hf"][sx, sy].astype(np.int32))))
            orig_diff = float(np.max(np.abs(snap_cap["origins"][r, c] - snap_leg["origins"][r, c])))
            rec_cap = [x for x in st_cap.records if x["row"] == r and x["col"] == c]
            assert len(rec_cap) == 1
            expected_orig = r / 10.0 * float(tt.max_slope)
            assert abs(abs(rec_cap[0]["orig_ratio"]) - expected_orig) < 1e-12
            if expected_orig <= DEFAULT_REGULAR_MAX_RATIO:
                assert diff == 0, f"{label} L{r}c{c}: expected bit-identical, max_diff={diff}"
                assert orig_diff == 0.0, f"{label} L{r}c{c}: env_origin changed {orig_diff}"
                assert not rec_cap[0]["was_clamped"]
            else:
                assert rec_cap[0]["was_clamped"], f"{label} L{r}c{c}: expected clamped"
                assert abs(abs(rec_cap[0]["applied_ratio"]) - DEFAULT_REGULAR_MAX_RATIO) < 1e-12
                assert math.copysign(1.0, rec_cap[0]["applied_ratio"]) == math.copysign(1.0, rec_cap[0]["orig_ratio"])
                leg_max = int(np.max(np.abs(snap_leg["hf"][sx, sy].astype(np.int32))))
                cap_max = int(np.max(np.abs(snap_cap["hf"][sx, sy].astype(np.int32))))
                assert cap_max < leg_max, f"{label} L{r}c{c}: expected shallower tile {cap_max} < {leg_max}"
                clamped_tiles += 1

    l7_start = snap_cap["border_px"] + 7 * (snap_cap["length_px"] + snap_cap["spacing_px"])
    assert np.array_equal(snap_cap["hf"][:l7_start, :], snap_leg["hf"][:l7_start, :])
    assert clamped_tiles == 3 * num_cols

    audit_cap = st_cap.to_audit_dict()
    return {
        "teacher_pt": str(teacher_pt),
        "cfg_max_slope": float(tt.max_slope),
        "slopes_roughness": bool(tt.slopes_roughness),
        "amplitude_range": list(tt.amplitude_range),
        "horizontal_scale": float(tt.horizontal_scale),
        "vertical_scale": float(tt.vertical_scale),
        "platform_size": float(tt.platform_size),
        "spacing_size": float(tt.spacing_size),
        "border_size": float(tt.border_size),
        "grid_rows_cols": [10, num_cols],
        "unpatched_eq_legacy_bit_identical": True,
        "rng_bit_identical_cap_vs_legacy": True,
        "directions_preserved_all": len(st_cap.records),
        "up_count": dirs_cap.count("up"),
        "down_count": dirs_cap.count("down"),
        "l0_to_l6_bit_identical": True,
        "prefix_rows_incl_border_spacing_bit_identical": True,
        "l7_l8_l9_clamped_tiles": clamped_tiles,
        "max_orig_ratio": audit_cap["max_orig_ratio"],
        "max_applied_ratio": audit_cap["max_applied_ratio"],
        "max_orig_nominal_deg": round(float(audit_cap["max_orig_nominal_deg"]), 4),
        "max_applied_nominal_deg": round(float(audit_cap["max_applied_nominal_deg"]), 4),
        "per_level": audit_cap["per_level"],
    }


def run_mixed_and_non_slope_terrains() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    # Mixed randomized_terrain (slopes + stairs_up) using compact grid to avoid redundant huge spacing
    slopes_pt = ACCEPTED_DIR / "slopes.pt"
    seed_mix = 61224302
    tt_mix = make_terrain_cfg_from_teacher(
        slopes_pt, "slopes", num_envs=16, num_cols=2, seed=seed_mix,
        seconds=14.0, vx=0.50, static_mu=1.0, dynamic_mu=0.85,
        curriculum=False, terrain_config_override={"slopes": 0.5, "stairs_up": 0.5},
        spacing_size_override=1.0, border_size_override=2.0,
    )
    snap_leg, _ = build_with_mode(tt_mix, 16, seed_mix, SLOPES_PROFILE_LEGACY)
    snap_cap, st_cap = build_with_mode(tt_mix, 16, seed_mix, SLOPES_PROFILE_REGULAR)
    assert st_cap is not None
    assert snap_cap["rng"] == snap_leg["rng"]
    assert np.array_equal(snap_cap["type_grid"], snap_leg["type_grid"])
    assert st_cap.blocks_seen > 0 and st_cap.blocks_clamped > 0
    assert st_cap.max_applied_ratio is not None and st_cap.max_applied_ratio <= DEFAULT_REGULAR_MAX_RATIO + 1e-12
    stairs_checked = 0
    slope_checked = 0
    for r in range(10):
        for c in range(2):
            sx, sy = tile_slice(snap_cap, r, c)
            if int(snap_cap["type_grid"][r, c]) == 1:
                assert np.array_equal(snap_cap["hf"][sx, sy], snap_leg["hf"][sx, sy])
                stairs_checked += 1
            else:
                if r <= 6:
                    assert np.array_equal(snap_cap["hf"][sx, sy], snap_leg["hf"][sx, sy])
                slope_checked += 1
    assert stairs_checked > 0 and slope_checked > 0
    mixed_res = {
        "grid_rows_cols": [10, 2],
        "spacing_size": 1.0,
        "border_size": 2.0,
        "rng_bit_identical": True,
        "stairs_tiles_bit_identical": stairs_checked,
        "slope_tiles_checked": slope_checked,
        "blocks_clamped": st_cap.blocks_clamped,
        "max_applied_nominal_deg": round(float(st_cap.max_applied_nominal_deg), 4),
    }

    # All 6 non-slope terrains with compact grid (all 10 difficulty rows + real trimesh conversion)
    specs = [
        ("flat", ACCEPTED_DIR / "stairs_up.pt", True),
        ("stairs_up", ACCEPTED_DIR / "stairs_up.pt", False),
        ("stairs_down", ACCEPTED_DIR / "stairs_down.pt", False),
        ("gap", ACCEPTED_DIR / "gap.pt", False),
        ("low_platforms", ACCEPTED_DIR / "low_platforms_v3.pt", False),
        ("stepping_stones_columns", ACCEPTED_DIR / "stepping_stones_columns.pt", False),
    ]
    non_slopes: Dict[str, Any] = {}
    for tname, pt, is_flat in specs:
        seed = 61224401
        tt = make_terrain_cfg_from_teacher(
            pt, tname, num_envs=16, num_cols=1, seed=seed,
            seconds=14.0, vx=0.50, static_mu=1.0, dynamic_mu=0.85,
            is_flat=is_flat,
            spacing_size_override=(None if is_flat else 1.0),
            border_size_override=(None if is_flat else 2.0),
        )
        snap_raw, _ = build_with_mode(tt, 16, seed, "unpatched")
        snap_leg, st_leg = build_with_mode(tt, 16, seed, SLOPES_PROFILE_LEGACY)
        snap_cap, st_cap = build_with_mode(tt, 16, seed, SLOPES_PROFILE_REGULAR)
        assert st_leg is not None and st_cap is not None
        assert_snapshots_equal(snap_raw, snap_leg, f"nonslope_{tname}:raw_vs_legacy")
        assert_snapshots_equal(snap_leg, snap_cap, f"nonslope_{tname}:legacy_vs_cap25")
        verify_slopes_cap_state(st_leg, terrain_name=tname, is_flat=is_flat)
        verify_slopes_cap_state(st_cap, terrain_name=tname, is_flat=is_flat)
        non_slopes[tname] = {
            "bit_identical_raw_legacy_cap25": True,
            "rng_bit_identical": True,
            "grid_rows_cols": [snap_cap["num_rows"], snap_cap["num_cols"]],
            "blocks_seen": 0,
            "blocks_clamped": 0,
        }
    return mixed_res, non_slopes


class _TerrainCaptured(BaseException):
    def __init__(self, terrain_obj: Terrain, cfg: Any):
        self.terrain_obj = terrain_obj
        self.cfg = cfg


def _run_entrypoint_capture(entry_main, argv: List[str], num_envs: int) -> Tuple[Terrain, Any, str]:
    orig_argv = list(sys.argv)
    orig_imports = sim_utils.setup_simulator_imports
    orig_setup = sim_utils.setup_simulation_environment
    captured: Dict[str, Any] = {}
    buf = io.StringIO()
    old_stdout = sys.stdout

    def _stub_imports(cfg):
        return None

    def _stub_setup(cfg, device):
        tt = cfg.terrain.terrain_term
        with quiet_stdout():
            t = Terrain(tt, num_robots=num_envs)
        captured["terrain"] = t
        captured["cfg"] = cfg
        raise _TerrainCaptured(t, cfg)

    sys.argv = argv
    sim_utils.setup_simulator_imports = _stub_imports
    sim_utils.setup_simulation_environment = _stub_setup
    sys.stdout = buf
    try:
        try:
            entry_main()
        except _TerrainCaptured:
            pass
    finally:
        sys.stdout = old_stdout
        sys.argv = orig_argv
        sim_utils.setup_simulator_imports = orig_imports
        sim_utils.setup_simulation_environment = orig_setup

    assert "terrain" in captured, f"Entrypoint did not invoke setup_simulation_environment! stdout={buf.getvalue()}"
    return captured["terrain"], captured["cfg"], buf.getvalue()


def run_entrypoint_wiring_tests() -> Dict[str, Any]:
    col_src = reg_collect.build_regular_collect_patched_source()
    ev_src = reg_eval.build_regular_diag_patched_source()
    compile(col_src, "collect_r6e_fix_vy0_regular_check", "exec")
    compile(ev_src, "eval_r6e_diag_regular_check", "exec")

    assert "goal_reached[eid] and min_height[eid] >= 0.35 and maximum[eid] <= math.radians(10.0)" in ev_src
    assert "flat_qualified(fh, dt)" in ev_src
    assert "last_dz[eid] >= 0.80 or (goal_reached[eid] and min_height[eid] >= 0.35)" in ev_src
    assert "default='cap_25deg'" in ev_src
    assert "default='cap_25deg'" in col_src
    assert "with _r6e_slopes_cap_patch(_slopes_spec) as _slopes_cap_state:" in col_src
    assert "with _r6e_slopes_cap_patch(_slopes_spec) as _slopes_cap_state:" in ev_src

    out: Dict[str, Any] = {"static_compile_and_thresholds_unchanged": True}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for label, entry_main, make_argv in (
            (
                "collect_r6e_fix_vy0_regular",
                reg_collect.main,
                lambda out_d, ter, extra: [
                    "collect_r6e_fix_vy0_regular.py",
                    "--terrain", ter,
                    "--output", str(out_d),
                    "--student-ckpt", str(S400_CKPT),
                    "--num-envs", "8",
                    "--levels", "2,4,6,8",
                    "--seed", "61224501",
                    "--ground-static", "1.0",
                    "--ground-dynamic", "0.85",
                    *extra,
                ],
            ),
            (
                "eval_r6e_diag_regular",
                reg_eval.main,
                lambda out_d, ter, extra: [
                    "eval_r6e_diag_regular.py",
                    "--worker",
                    "--checkpoint", str(S400_CKPT),
                    "--output", str(out_d),
                    "--terrain", ter,
                    "--num-envs", "8",
                    "--levels", "2,4,6,8",
                    "--seed", "61224501",
                    "--static", "1.0",
                    "--dynamic", "0.85",
                    "--cfg-mode", "off",
                    "--noisy-depth",
                    *extra,
                ],
            ),
        ):
            np.random.seed(61224501)
            t_def, cfg_def, log_def = _run_entrypoint_capture(
                entry_main, make_argv(tmp / f"{label}_def_slopes", "slopes", []), 8
            )
            snap_def = terrain_snapshot(t_def)
            assert "[SLOPES_CAP]" in log_def and "profile=cap_25deg" in log_def and "max_deg=25.0" in log_def

            np.random.seed(61224501)
            t_leg, _, log_leg = _run_entrypoint_capture(
                entry_main,
                make_argv(tmp / f"{label}_leg_slopes", "slopes", ["--slopes-profile", "legacy_uncapped"]),
                8,
            )
            snap_leg = terrain_snapshot(t_leg)
            assert "[SLOPES_CAP]" in log_leg and "profile=legacy_uncapped" in log_leg
            assert snap_def["rng"] == snap_leg["rng"]

            l7_start = snap_def["border_px"] + 7 * (snap_def["length_px"] + snap_def["spacing_px"])
            assert np.array_equal(snap_def["hf"][:l7_start, :], snap_leg["hf"][:l7_start, :])
            def_max = int(np.max(np.abs(snap_def["hf"][l7_start:, :].astype(np.int32))))
            leg_max = int(np.max(np.abs(snap_leg["hf"][l7_start:, :].astype(np.int32))))
            assert def_max < leg_max, f"{label}: default did not clamp L7..L9 ({def_max} vs {leg_max})"

            np.random.seed(61224502)
            t_st_def, _, _ = _run_entrypoint_capture(
                entry_main, make_argv(tmp / f"{label}_def_stairs", "stairs_down", []), 8
            )
            snap_st_def = terrain_snapshot(t_st_def)
            np.random.seed(61224502)
            t_st_leg, _, _ = _run_entrypoint_capture(
                entry_main,
                make_argv(tmp / f"{label}_leg_stairs", "stairs_down", ["--slopes-profile", "legacy_uncapped"]),
                8,
            )
            snap_st_leg = terrain_snapshot(t_st_leg)
            assert_snapshots_equal(snap_st_def, snap_st_leg, f"{label}:stairs_down_default_vs_legacy")

            out[label] = {
                "default_slopes_profile_logged": "cap_25deg",
                "default_slopes_l0_to_l6_bit_identical": True,
                "default_slopes_l7_to_l9_max_abs_units": def_max,
                "legacy_slopes_l7_to_l9_max_abs_units": leg_max,
                "default_slopes_cfg_max_slope": float(cfg_def.terrain.terrain_term.max_slope),
                "default_slopes_roughness": bool(cfg_def.terrain.terrain_term.slopes_roughness),
                "grid_rows_cols": [int(snap_def["num_rows"]), int(snap_def["num_cols"])],
                "rng_bit_identical": True,
                "default_stairs_down_bit_identical": True,
            }

        # Metadata JSON & HDF5 serialization round-trip using fast single-tile state
        tt = make_terrain_cfg_from_teacher(
            ACCEPTED_DIR / "slopes.pt", "slopes", num_envs=8, num_cols=1, seed=61224104,
            seconds=14.0, vx=0.5, static_mu=1.0, dynamic_mu=0.85,
        )
        _, _, st_cap = build_single_tile(tt, "slopes", 0.8, 61224104, SLOPES_PROFILE_REGULAR)
        _, _, st_leg = build_single_tile(tt, "slopes", 0.8, 61224104, SLOPES_PROFILE_LEGACY)
        assert st_cap is not None and st_leg is not None
        jf_cap = slopes_json_fields(st_cap)
        jf_leg = slopes_json_fields(st_leg)
        json.dumps(jf_cap, allow_nan=False)
        json.dumps(jf_leg, allow_nan=False)
        h5_path = tmp / "attrs_test.h5"
        with h5py.File(h5_path, "w") as f:
            for k, v in slopes_h5_attrs(st_cap).items():
                f.attrs[k] = v
        with h5py.File(h5_path, "r") as f:
            assert str(f.attrs["slopes_profile"]) == SLOPES_PROFILE_REGULAR
            assert bool(f.attrs["slopes_cap_active"]) is True
            assert abs(float(f.attrs["slopes_max_angle_deg"]) - 25.0) < 1e-12
            assert int(f.attrs["slopes_cap_blocks_clamped"]) == 1
            parsed = json.loads(str(f.attrs["slopes_cap_audit_json"]))
            assert parsed["blocks_seen"] == 1
        out["metadata_json_and_h5_roundtrip"] = True

    return out


def run_negative_guard_tests() -> Dict[str, Any]:
    rejected = []

    def _expect_value_error(name: str, fn) -> None:
        try:
            fn()
        except ValueError as e:
            rejected.append({"case": name, "error": str(e)})
            return
        raise AssertionError(f"Expected ValueError for {name}")

    _expect_value_error("invalid_profile", lambda: resolve_slopes_profile("cap_20deg"))
    _expect_value_error("cap_25deg_wrong_angle", lambda: resolve_slopes_profile("cap_25deg", 20.0))
    _expect_value_error("legacy_with_angle", lambda: resolve_slopes_profile("legacy_uncapped", 25.0))
    _expect_value_error("resolve_cap25_nan", lambda: resolve_slopes_profile("cap_25deg", float("nan")))
    _expect_value_error("resolve_cap25_inf", lambda: resolve_slopes_profile("cap_25deg", float("inf")))
    _expect_value_error("resolve_cap25_neginf", lambda: resolve_slopes_profile("cap_25deg", float("-inf")))
    _expect_value_error("resolve_cap25_bool", lambda: resolve_slopes_profile("cap_25deg", True))
    _expect_value_error("resolve_legacy_nan", lambda: resolve_slopes_profile("legacy_uncapped", float("nan")))
    _expect_value_error("resolve_legacy_inf", lambda: resolve_slopes_profile("legacy_uncapped", float("inf")))
    _expect_value_error(
        "mix_regular_and_legacy",
        lambda: assert_compatible_slopes_profiles([
            {"slopes_profile": "cap_25deg", "slopes_max_angle_deg": 25.0},
            {"slopes_profile": "legacy_uncapped", "slopes_max_angle_deg": None},
        ]),
    )
    _expect_value_error(
        "mix_regular_and_untagged",
        lambda: assert_compatible_slopes_profiles([
            {"slopes_profile": "cap_25deg", "slopes_max_angle_deg": 25.0},
            {"terrain": "slopes"},
        ]),
    )
    _expect_value_error(
        "untagged_forbidden",
        lambda: assert_compatible_slopes_profiles([{"terrain": "slopes"}], allow_legacy_untagged=False),
    )
    _expect_value_error(
        "regular_mismatched_angle",
        lambda: assert_compatible_slopes_profiles([
            {"slopes_profile": "cap_25deg", "slopes_max_angle_deg": 22.0},
        ]),
    )
    _expect_value_error(
        "compat_cap25_nan",
        lambda: assert_compatible_slopes_profiles([
            {"slopes_profile": "cap_25deg", "slopes_max_angle_deg": float("nan")},
        ]),
    )
    _expect_value_error(
        "compat_cap25_inf",
        lambda: assert_compatible_slopes_profiles([
            {"slopes_profile": "cap_25deg", "slopes_max_angle_deg": float("inf")},
        ]),
    )
    _expect_value_error(
        "compat_cap25_neginf",
        lambda: assert_compatible_slopes_profiles([
            {"slopes_profile": "cap_25deg", "slopes_max_angle_deg": float("-inf")},
        ]),
    )
    _expect_value_error(
        "compat_cap25_str_nan",
        lambda: assert_compatible_slopes_profiles([
            {"slopes_profile": "cap_25deg", "slopes_max_angle_deg": "nan"},
        ]),
    )
    _expect_value_error(
        "compat_cap25_str_inf",
        lambda: assert_compatible_slopes_profiles([
            {"slopes_profile": "cap_25deg", "slopes_max_angle_deg": "inf"},
        ]),
    )
    _expect_value_error(
        "compat_legacy_nan",
        lambda: assert_compatible_slopes_profiles([
            {"slopes_profile": "legacy_uncapped", "slopes_max_angle_deg": float("nan")},
        ]),
    )
    _expect_value_error(
        "compat_legacy_inf",
        lambda: assert_compatible_slopes_profiles([
            {"slopes_profile": "legacy_uncapped", "slopes_max_angle_deg": float("inf")},
        ]),
    )
    _expect_value_error(
        "compat_cap25_bool",
        lambda: assert_compatible_slopes_profiles([
            {"slopes_profile": "cap_25deg", "slopes_max_angle_deg": True},
        ]),
    )

    assert assert_compatible_slopes_profiles([
        {"slopes_profile": "cap_25deg", "slopes_max_angle_deg": 25.0},
        {"slopes_profile": "cap_25deg", "slopes_max_angle_deg": 25.0},
    ]) == "cap_25deg"
    assert assert_compatible_slopes_profiles([
        {"slopes_profile": "legacy_uncapped", "slopes_max_angle_deg": None},
        {"terrain": "slopes"},
    ]) == "legacy_uncapped"

    return {"passed_positive": 2, "rejected_negative_cases": rejected}


def main() -> None:
    t0 = time.time()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert not torch.cuda.is_available(), "CPU-only test unexpectedly saw CUDA!"
    install_wave2_terrains()

    baselines_pre = check_baselines()
    print(f"[STAGE 0] baselines verified ({len(baselines_pre)} files) in {time.time() - t0:.2f}s", flush=True)

    t1 = time.time()
    stage1 = run_stage1_single_tile_checks()
    print(f"[STAGE 1] single-tile direction & angle breakdown PASS in {time.time() - t1:.2f}s", flush=True)

    t2 = time.time()
    collect_grid = run_curriculum_slopes_case(
        "collect_slopes_pt", ACCEPTED_DIR / "slopes.pt", seed=61224104, num_cols=4
    )
    eval_grid = run_curriculum_slopes_case(
        "eval_teacher_ref_stairs_up_pt", ACCEPTED_DIR / "stairs_up.pt", seed=61224104, num_cols=4
    )
    print(f"[STAGE 2] full 10x4 curriculum Terrain (slopes.pt & stairs_up.pt) PASS in {time.time() - t2:.2f}s", flush=True)

    t3 = time.time()
    mixed_res, non_slopes = run_mixed_and_non_slope_terrains()
    print(f"[STAGE 3] mixed + 6 non-slope terrains PASS in {time.time() - t3:.2f}s", flush=True)

    t4 = time.time()
    wiring = run_entrypoint_wiring_tests()
    print(f"[STAGE 4] regular entrypoint wiring (static + dynamic + H5/JSON) PASS in {time.time() - t4:.2f}s", flush=True)

    t5 = time.time()
    guards = run_negative_guard_tests()
    print(f"[STAGE 5] negative guards ({len(guards['rejected_negative_cases'])} rejected) PASS in {time.time() - t5:.2f}s", flush=True)

    baselines_post = check_baselines()
    assert baselines_pre == baselines_post

    report = {
        "status": "PASS",
        "elapsed_s": round(time.time() - t0, 2),
        "cpu_only_verified": True,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "cap_spec": {
            "regular_profile": SLOPES_PROFILE_REGULAR,
            "legacy_profile": SLOPES_PROFILE_LEGACY,
            "max_angle_deg": DEFAULT_REGULAR_MAX_ANGLE_DEG,
            "max_ratio": DEFAULT_REGULAR_MAX_RATIO,
        },
        "new_files_sha256": {
            p: sha256_file(p)
            for p in (
                "/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts/r6e_fix_slopes_cap.py",
                "/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts/collect_r6e_fix_vy0_regular.py",
                "/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts/eval_r6e_diag_regular.py",
                "/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts/test_r6e_fix_slopes_cap_cpu.py",
            )
        },
        "baselines_unchanged": baselines_post,
        "collect_curriculum_slopes": collect_grid,
        "eval_curriculum_slopes": eval_grid,
        "directional_and_angle_breakdown": stage1["directional_and_angle_breakdown"],
        "other_slope_methods_single_tile": stage1["other_slope_methods_single_tile"],
        "randomized_mixed_slopes_stairs_up": mixed_res,
        "non_slope_terrains": non_slopes,
        "entrypoint_wiring": wiring,
        "negative_guard_tests": guards,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "status": report["status"],
        "elapsed_s": report["elapsed_s"],
        "out_json": str(OUT_JSON),
        "collect_l7_l9_clamped": collect_grid["l7_l8_l9_clamped_tiles"],
        "eval_l7_l9_clamped": eval_grid["l7_l8_l9_clamped_tiles"],
        "non_slope_count": len(non_slopes),
        "neg_guards_rejected": len(guards["rejected_negative_cases"]),
        "baselines_unchanged": len(baselines_post),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
