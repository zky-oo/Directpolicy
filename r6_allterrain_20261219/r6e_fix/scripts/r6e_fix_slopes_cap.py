"""Isolated 25-deg nominal slopes cap for future regular r6e_fix collection and eval.

Applies uniformly at actual slope surface generation time via
``min(|orig_ratio|, tan(25 deg))``, preserving slope sign/direction, exact RNG
draw order/count, L0..L6 geometry (bit-identical), and non-slope terrains.
Does not modify Holosoma or legacy scripts on disk.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

SLOPES_PROFILE_REGULAR = "cap_25deg"
SLOPES_PROFILE_LEGACY = "legacy_uncapped"
SLOPES_PROFILE_CHOICES = (SLOPES_PROFILE_REGULAR, SLOPES_PROFILE_LEGACY)

DEFAULT_REGULAR_MAX_ANGLE_DEG = 25.0
DEFAULT_REGULAR_MAX_RATIO = math.tan(math.radians(DEFAULT_REGULAR_MAX_ANGLE_DEG))
SLOPES_CAP_SCOPE = "slope_surface_generation_min_ratio_preserve_sign_and_rng"
SLOPES_PROFILE_NOTE = (
    "regular cap_25deg and legacy_uncapped stress runs MUST NOT be mixed "
    "or compared as same-terrain"
)

SLOPE_TERRAIN_NAMES = frozenset(
    {"slopes", "slope_up", "slope_down", "smooth_slope", "rough_slope", "slope"}
)


@dataclass(frozen=True)
class SlopesCapSpec:
    profile: str
    cap_active: bool
    max_angle_deg: Optional[float]
    max_ratio: Optional[float]
    do_not_mix_with: str


def resolve_slopes_profile(
    profile: str = SLOPES_PROFILE_REGULAR,
    max_angle_deg: Optional[float] = None,
) -> SlopesCapSpec:
    """Resolve and validate a slopes profile without allowing mislabeled angles."""
    prof = str(profile)
    if prof == SLOPES_PROFILE_REGULAR:
        if max_angle_deg is not None:
            if isinstance(max_angle_deg, bool):
                raise ValueError(f"Invalid boolean max_angle_deg={max_angle_deg!r} for profile {SLOPES_PROFILE_REGULAR!r}")
            val = float(max_angle_deg)
            if not math.isfinite(val):
                raise ValueError(
                    f"Non-finite max_angle_deg={max_angle_deg!r} for profile {SLOPES_PROFILE_REGULAR!r}"
                )
            if abs(val - DEFAULT_REGULAR_MAX_ANGLE_DEG) > 1e-9:
                raise ValueError(
                    f"Profile {SLOPES_PROFILE_REGULAR!r} requires max_angle_deg={DEFAULT_REGULAR_MAX_ANGLE_DEG}, "
                    f"got {max_angle_deg!r}"
                )
        return SlopesCapSpec(
            profile=SLOPES_PROFILE_REGULAR,
            cap_active=True,
            max_angle_deg=DEFAULT_REGULAR_MAX_ANGLE_DEG,
            max_ratio=DEFAULT_REGULAR_MAX_RATIO,
            do_not_mix_with=SLOPES_PROFILE_LEGACY,
        )
    if prof == SLOPES_PROFILE_LEGACY:
        if max_angle_deg is not None:
            raise ValueError(
                f"Profile {SLOPES_PROFILE_LEGACY!r} forbids max_angle_deg override, got {max_angle_deg!r}"
            )
        return SlopesCapSpec(
            profile=SLOPES_PROFILE_LEGACY,
            cap_active=False,
            max_angle_deg=None,
            max_ratio=None,
            do_not_mix_with=SLOPES_PROFILE_REGULAR,
        )
    raise ValueError(f"Unsupported slopes profile {prof!r}; expected one of {SLOPES_PROFILE_CHOICES}")


def clamp_slope_ratio(orig_slope: float, cap_ratio: Optional[float]) -> Tuple[float, bool]:
    """Clamp slope magnitude via min(|orig|, cap_ratio), preserving exact sign and RNG."""
    orig = float(orig_slope)
    if not math.isfinite(orig):
        raise ValueError(f"Non-finite slope ratio: {orig_slope!r}")
    if cap_ratio is None:
        return orig, False
    cap = float(cap_ratio)
    if not (math.isfinite(cap) and cap >= 0.0):
        raise ValueError(f"Invalid cap_ratio: {cap_ratio!r}")
    if abs(orig) <= cap:
        return orig, False
    return math.copysign(cap, orig), True


def _direction_label(slope_ratio: float) -> str:
    if slope_ratio < 0.0:
        return "up"
    if slope_ratio > 0.0:
        return "down"
    return "flat"


@dataclass
class SlopesCapState:
    spec: SlopesCapSpec
    records: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def blocks_seen(self) -> int:
        return len(self.records)

    @property
    def blocks_clamped(self) -> int:
        return sum(1 for r in self.records if r["was_clamped"])

    @property
    def max_orig_ratio(self) -> Optional[float]:
        if not self.records:
            return None
        return max(abs(float(r["orig_ratio"])) for r in self.records)

    @property
    def max_applied_ratio(self) -> Optional[float]:
        if not self.records:
            return None
        return max(abs(float(r["applied_ratio"])) for r in self.records)

    @property
    def max_orig_nominal_deg(self) -> Optional[float]:
        mr = self.max_orig_ratio
        return None if mr is None else math.degrees(math.atan(mr))

    @property
    def max_applied_nominal_deg(self) -> Optional[float]:
        mr = self.max_applied_ratio
        return None if mr is None else math.degrees(math.atan(mr))

    def per_level_summary(self) -> Dict[str, Dict[str, Any]]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for r in self.records:
            row = r.get("row")
            if row is not None:
                key = f"L{int(row)}"
            elif r.get("difficulty") is not None:
                key = f"d_{float(r['difficulty']):.3f}"
            else:
                key = "unknown"
            grouped.setdefault(key, []).append(r)

        def _sort_key(k: str) -> Tuple[int, str]:
            if k.startswith("L") and k[1:].isdigit():
                return (0, f"{int(k[1:]):04d}")
            return (1, k)

        out: Dict[str, Dict[str, Any]] = {}
        for key in sorted(grouped, key=_sort_key):
            items = grouped[key]
            orig_abs = [abs(float(x["orig_ratio"])) for x in items]
            app_abs = [abs(float(x["applied_ratio"])) for x in items]
            out[key] = {
                "blocks": len(items),
                "clamped": sum(1 for x in items if x["was_clamped"]),
                "up_count": sum(1 for x in items if x["direction"] == "up"),
                "down_count": sum(1 for x in items if x["direction"] == "down"),
                "flat_count": sum(1 for x in items if x["direction"] == "flat"),
                "orig_ratio_max": max(orig_abs),
                "applied_ratio_max": max(app_abs),
                "orig_nominal_deg_max": math.degrees(math.atan(max(orig_abs))),
                "applied_nominal_deg_max": math.degrees(math.atan(max(app_abs))),
                "terrain_types": sorted({str(x["terrain_type"]) for x in items if x.get("terrain_type") is not None}),
                "func_names": sorted({str(x["func_name"]) for x in items}),
            }
        return out

    def to_audit_dict(self) -> Dict[str, Any]:
        return {
            "profile": self.spec.profile,
            "cap_active": bool(self.spec.cap_active),
            "max_angle_deg": self.spec.max_angle_deg,
            "max_ratio": self.spec.max_ratio,
            "scope": SLOPES_CAP_SCOPE,
            "do_not_mix_with": self.spec.do_not_mix_with,
            "blocks_seen": self.blocks_seen,
            "blocks_clamped": self.blocks_clamped,
            "max_orig_ratio": self.max_orig_ratio,
            "max_applied_ratio": self.max_applied_ratio,
            "max_orig_nominal_deg": self.max_orig_nominal_deg,
            "max_applied_nominal_deg": self.max_applied_nominal_deg,
            "per_level": self.per_level_summary(),
        }


@contextmanager
def slopes_cap_patch(spec: SlopesCapSpec) -> Iterator[SlopesCapState]:
    """Patch Holosoma slope generation in memory for the duration of terrain construction."""
    from holosoma.simulator.shared.terrain import Terrain as HolosomaTerrain
    from holosoma.utils import terrain_utils

    state = SlopesCapState(spec=spec)
    active_make: List[Dict[str, Any]] = []
    pending_by_terrain_id: Dict[int, List[Dict[str, Any]]] = {}

    orig_pyramid_sloped = terrain_utils.pyramid_sloped_terrain
    orig_sloped = terrain_utils.sloped_terrain
    orig_slope_ridge = HolosomaTerrain._slope_terrain_func
    orig_make_terrain = HolosomaTerrain.make_terrain
    orig_add_to_map = HolosomaTerrain.add_terrain_to_map

    def _record_event(
        terrain_obj: Any,
        func_name: str,
        orig_slope: float,
        applied_slope: float,
        was_clamped: bool,
        direction_hint: Optional[str] = None,
    ) -> Dict[str, Any]:
        ctx = active_make[-1] if active_make else {}
        rec = {
            "row": None,
            "col": None,
            "terrain_type": ctx.get("terrain_type"),
            "difficulty": ctx.get("difficulty"),
            "func_name": func_name,
            "orig_ratio": float(orig_slope),
            "applied_ratio": float(applied_slope),
            "orig_nominal_deg": math.degrees(math.atan(abs(float(orig_slope)))),
            "applied_nominal_deg": math.degrees(math.atan(abs(float(applied_slope)))),
            "was_clamped": bool(was_clamped),
            "direction": direction_hint if direction_hint is not None else _direction_label(float(orig_slope)),
            "cfg_max_slope": ctx.get("cfg_max_slope"),
            "slopes_roughness": ctx.get("slopes_roughness"),
            "horizontal_scale": float(getattr(terrain_obj, "horizontal_scale", 0.0)),
            "vertical_scale": float(getattr(terrain_obj, "vertical_scale", 0.0)),
        }
        state.records.append(rec)
        if active_make:
            active_make[-1]["records"].append(rec)
        return rec

    def _wrapped_pyramid_sloped(terrain: Any, slope: float = 1, platform_size: float = 1.0) -> Any:
        applied, clamped = clamp_slope_ratio(slope, spec.max_ratio)
        _record_event(terrain, "pyramid_sloped_terrain", float(slope), applied, clamped)
        return orig_pyramid_sloped(terrain, slope=applied, platform_size=platform_size)

    def _wrapped_sloped(terrain: Any, slope: float = 1) -> Any:
        applied, clamped = clamp_slope_ratio(slope, spec.max_ratio)
        _record_event(terrain, "sloped_terrain", float(slope), applied, clamped)
        return orig_sloped(terrain, slope=applied)

    def _wrapped_slope_ridge(self: Any, terrain: Any, difficulty: float) -> None:
        import numpy as np

        orig_slope = float(difficulty * self._max_slope)
        applied_slope, clamped = clamp_slope_ratio(orig_slope, spec.max_ratio)
        _record_event(
            terrain,
            "_slope_terrain_func",
            orig_slope,
            applied_slope,
            clamped,
            direction_hint="ridge",
        )
        width = int(terrain.width / 2)
        length = terrain.length
        x = np.arange(0, width)
        y = np.arange(0, length)
        xx, yy = np.meshgrid(x, y, sparse=True)
        xx = xx.reshape(width, 1)
        max_height = int(applied_slope * (terrain.horizontal_scale / terrain.vertical_scale) * width)
        terrain.height_field_raw[:width, np.arange(length)] += (max_height * xx / width).astype(
            terrain.height_field_raw.dtype
        )
        terrain.height_field_raw[width:, np.arange(length)] += (max_height * (width - xx) / width).astype(
            terrain.height_field_raw.dtype
        )

    def _wrapped_make_terrain(self: Any, terrain_type: str, difficulty: float) -> Any:
        cfg = getattr(self, "_cfg", None)
        ctx = {
            "terrain_type": str(terrain_type),
            "difficulty": float(difficulty),
            "cfg_max_slope": float(getattr(self, "_max_slope", 0.0)),
            "slopes_roughness": bool(getattr(cfg, "slopes_roughness", False)) if cfg is not None else False,
            "records": [],
        }
        active_make.append(ctx)
        try:
            sub = orig_make_terrain(self, terrain_type, difficulty)
            if ctx["records"]:
                pending_by_terrain_id[id(sub)] = ctx["records"]
            return sub
        finally:
            active_make.pop()

    def _wrapped_add_to_map(self: Any, terrain: Any, row: int, col: int) -> None:
        recs = pending_by_terrain_id.pop(id(terrain), None)
        if recs:
            for r in recs:
                r["row"] = int(row)
                r["col"] = int(col)
        return orig_add_to_map(self, terrain, row, col)

    terrain_utils.pyramid_sloped_terrain = _wrapped_pyramid_sloped
    terrain_utils.sloped_terrain = _wrapped_sloped
    HolosomaTerrain._slope_terrain_func = _wrapped_slope_ridge
    HolosomaTerrain.make_terrain = _wrapped_make_terrain
    HolosomaTerrain.add_terrain_to_map = _wrapped_add_to_map
    try:
        yield state
    finally:
        terrain_utils.pyramid_sloped_terrain = orig_pyramid_sloped
        terrain_utils.sloped_terrain = orig_sloped
        HolosomaTerrain._slope_terrain_func = orig_slope_ridge
        HolosomaTerrain.make_terrain = orig_make_terrain
        HolosomaTerrain.add_terrain_to_map = orig_add_to_map
        pending_by_terrain_id.clear()
        active_make.clear()


def verify_slopes_cap_state(
    state: SlopesCapState,
    *,
    terrain_name: str,
    is_flat: bool = False,
) -> Dict[str, Any]:
    """Assert slope interception, cap bound, and non-slope invariance after Terrain creation."""
    is_slope = (not is_flat) and (str(terrain_name) in SLOPE_TERRAIN_NAMES)
    if is_slope:
        assert state.blocks_seen > 0, (
            f"Expected slope generation interception for terrain={terrain_name!r}, got blocks_seen=0"
        )
        max_app = state.max_applied_ratio
        max_orig = state.max_orig_ratio
        assert max_app is not None and max_orig is not None
        if state.spec.cap_active:
            assert state.spec.max_ratio is not None
            assert max_app <= state.spec.max_ratio + 1e-12, (
                f"Applied slope ratio {max_app} exceeds cap {state.spec.max_ratio}"
            )
            if max_orig > state.spec.max_ratio + 1e-12:
                assert state.blocks_clamped > 0, (
                    f"Over-limit slope max_orig={max_orig} > cap={state.spec.max_ratio} but blocks_clamped=0"
                )
        else:
            assert state.blocks_clamped == 0, (
                f"Profile {state.spec.profile!r} must not clamp slopes, got blocks_clamped={state.blocks_clamped}"
            )
    else:
        assert state.blocks_seen == 0 and state.blocks_clamped == 0, (
            f"Non-slope terrain {terrain_name!r} (is_flat={is_flat}) unexpectedly hit slope cap: "
            f"seen={state.blocks_seen}, clamped={state.blocks_clamped}"
        )
    return state.to_audit_dict()


def slopes_json_fields(state: SlopesCapState) -> Dict[str, Any]:
    """Standardized JSON metadata fields for summary.json and result.json."""
    audit = state.to_audit_dict()
    return {
        "slopes_profile": state.spec.profile,
        "slopes_cap_active": bool(state.spec.cap_active),
        "slopes_max_angle_deg": state.spec.max_angle_deg,
        "slopes_max_ratio": state.spec.max_ratio,
        "slopes_cap_scope": SLOPES_CAP_SCOPE,
        "slopes_cap_blocks_seen": int(audit["blocks_seen"]),
        "slopes_cap_blocks_clamped": int(audit["blocks_clamped"]),
        "slopes_cap_max_orig_ratio": audit["max_orig_ratio"],
        "slopes_cap_max_applied_ratio": audit["max_applied_ratio"],
        "slopes_cap_max_orig_nominal_deg": audit["max_orig_nominal_deg"],
        "slopes_cap_max_applied_nominal_deg": audit["max_applied_nominal_deg"],
        "slopes_do_not_mix_with": state.spec.do_not_mix_with,
        "slopes_profile_note": SLOPES_PROFILE_NOTE,
        "slopes_cap_audit": audit,
    }


def slopes_h5_attrs(state: SlopesCapState) -> Dict[str, Any]:
    """Flat HDF5-safe metadata attributes for episode H5 files."""
    audit = state.to_audit_dict()
    max_orig = audit["max_orig_ratio"]
    max_app = audit["max_applied_ratio"]
    return {
        "slopes_profile": state.spec.profile,
        "slopes_cap_active": bool(state.spec.cap_active),
        "slopes_max_angle_deg": (
            float(state.spec.max_angle_deg) if state.spec.max_angle_deg is not None else "uncapped"
        ),
        "slopes_max_ratio": (
            float(state.spec.max_ratio) if state.spec.max_ratio is not None else "uncapped"
        ),
        "slopes_cap_scope": SLOPES_CAP_SCOPE,
        "slopes_cap_blocks_seen": int(audit["blocks_seen"]),
        "slopes_cap_blocks_clamped": int(audit["blocks_clamped"]),
        "slopes_cap_max_orig_ratio": float(max_orig) if max_orig is not None else "none",
        "slopes_cap_max_applied_ratio": float(max_app) if max_app is not None else "none",
        "slopes_do_not_mix_with": state.spec.do_not_mix_with,
        "slopes_cap_audit_json": json.dumps(audit, sort_keys=True),
    }


def terrain_geometry_sha256_from_env(env: Any) -> str:
    """Read-only SHA-256 of generated terrain mesh (or plane sentinel)."""
    import numpy as np

    terrain = env.terrain_manager.get_state("locomotion_terrain")
    tmesh = getattr(getattr(terrain, "terrain", None), "mesh", None)
    h = hashlib.sha256()
    if tmesh is not None:
        h.update(np.asarray(tmesh.vertices, dtype=np.float32).tobytes())
        h.update(np.asarray(tmesh.faces, dtype=np.int32).tobytes())
    else:
        h.update(b"holosoma_plane_flat_r6d")
    return h.hexdigest()


def _normalize_angle_key(raw: Any) -> Optional[float]:
    if raw is None or raw == "" or raw == "uncapped" or raw == "none":
        return None
    if isinstance(raw, bool):
        raise ValueError(f"Invalid boolean slopes_max_angle_deg: {raw!r}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite slopes_max_angle_deg: {raw!r}")
    return round(val, 9)


def assert_compatible_slopes_profiles(
    records: Sequence[Mapping[str, Any]],
    *,
    allow_legacy_untagged: bool = True,
) -> str:
    """Raise ValueError if regular cap_25deg and legacy_uncapped records are mixed."""
    if not records:
        raise ValueError("Cannot check slopes profile compatibility of empty records")
    seen_profiles: List[str] = []
    seen_angles: Dict[str, List[Optional[float]]] = {}
    for idx, rec in enumerate(records):
        raw_prof = rec.get("slopes_profile")
        if raw_prof is None or raw_prof == "":
            if not allow_legacy_untagged:
                raise ValueError(f"Record {idx} is missing required slopes_profile field")
            prof = SLOPES_PROFILE_LEGACY
        else:
            prof = str(raw_prof)
        if prof not in SLOPES_PROFILE_CHOICES:
            raise ValueError(f"Record {idx} has invalid slopes_profile={prof!r}")
        angle = _normalize_angle_key(rec.get("slopes_max_angle_deg"))
        if prof == SLOPES_PROFILE_REGULAR:
            if angle is None or (not math.isfinite(angle)) or abs(angle - DEFAULT_REGULAR_MAX_ANGLE_DEG) > 1e-6:
                raise ValueError(
                    f"Record {idx} profile={prof!r} has inconsistent slopes_max_angle_deg={rec.get('slopes_max_angle_deg')!r}"
                )
        elif angle is not None:
            raise ValueError(
                f"Record {idx} profile={prof!r} unexpectedly has slopes_max_angle_deg={rec.get('slopes_max_angle_deg')!r}"
            )
        if prof not in seen_profiles:
            seen_profiles.append(prof)
        seen_angles.setdefault(prof, [])
        if angle not in seen_angles[prof]:
            seen_angles[prof].append(angle)

    if len(seen_profiles) != 1:
        raise ValueError(
            f"Incompatible slopes profiles mixed (MUST NOT mix): profiles={sorted(seen_profiles)}, angles={seen_angles}"
        )
    return seen_profiles[0]
