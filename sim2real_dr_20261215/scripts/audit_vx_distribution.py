"""Audit forward velocity (vx) distribution across HDF5 episodes or dataset index JSONs.

Anti-P0-1 gate: rejects datasets whose active-walking vx >= 0.45 m/s fraction is <= 0.30
(e.g. when build_obstacle_schedule(1, ...) locks every episode to vx_pool[0]).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import tempfile
from typing import Iterable

import h5py
import numpy as np

DEFAULT_OUTPUT = Path("/data/g1_stairs_work/sim2real_dr_20261215/datasets/vx_audit.json")
DEFAULT_BINS = [0.0, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.75, 1.0]


class VxAuditError(AssertionError):
    """Raised when the audited dataset fails the Stage 2 vx distribution gate."""


def _summarize_vx(values: np.ndarray, threshold: float, bins: list[float]) -> dict:
    if values.size == 0:
        return dict(
            count=0,
            min=None,
            mean=None,
            p50=None,
            p95=None,
            max=None,
            frac_ge_threshold=0.0,
            histogram={f"[{bins[i]:.2f},{bins[i + 1]:.2f})": 0 for i in range(len(bins) - 1)},
        )
    counts, edges = np.histogram(values, bins=np.asarray(bins, dtype=np.float64))
    hist = {
        f"[{edges[i]:.2f},{edges[i + 1]:.2f})": int(counts[i])
        for i in range(len(counts))
    }
    return dict(
        count=int(values.size),
        min=float(np.min(values)),
        mean=float(np.mean(values)),
        p50=float(np.percentile(values, 50)),
        p95=float(np.percentile(values, 95)),
        max=float(np.max(values)),
        frac_ge_threshold=float(np.mean(values >= threshold)),
        histogram=hist,
    )


def collect_h5_paths(
    index_paths: Iterable[Path] = (),
    dataset_dirs: Iterable[Path] = (),
) -> list[Path]:
    seen: set[Path] = set()
    ordered: list[Path] = []
    for idx_path in index_paths:
        data = json.loads(Path(idx_path).read_text())
        if isinstance(data, dict):
            rows = data.values()
        elif isinstance(data, list):
            rows = data
        else:
            raise ValueError(f"Unsupported index JSON format: {idx_path}")
        for row in rows:
            p = Path(row["h5_path"]).resolve()
            if p not in seen:
                seen.add(p)
                ordered.append(p)
    for d in dataset_dirs:
        for p in sorted(Path(d).rglob("episode_*.h5")):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                ordered.append(rp)
    return ordered


def extract_episode_vx(h5_path: Path) -> tuple[str, np.ndarray, float | None]:
    with h5py.File(h5_path, "r") as f:
        terrain = str(f.attrs.get("terrain_type", "unknown"))
        cmd = np.asarray(f["command"][:], dtype=np.float64)
    if cmd.ndim != 2 or cmd.shape[1] < 4:
        raise ValueError(f"Unexpected command shape {cmd.shape} in {h5_path}")
    vx = cmd[:, 0]
    stand = cmd[:, 3]
    active = vx[(stand < 0.5) & (vx > 0.05)]
    cruise = float(np.median(active)) if active.size > 0 else None
    return terrain, active, cruise


def audit_dataset(
    h5_paths: list[Path],
    *,
    threshold: float = 0.45,
    min_frac: float = 0.30,
    bins: list[float] | None = None,
    terrain_filter: str = "",
) -> dict:
    if bins is None:
        bins = list(DEFAULT_BINS)
    if not h5_paths:
        raise VxAuditError("No HDF5 episodes found to audit.")

    all_active: list[np.ndarray] = []
    all_cruise: list[float] = []
    by_terrain_active: dict[str, list[np.ndarray]] = defaultdict(list)
    by_terrain_cruise: dict[str, list[float]] = defaultdict(list)
    scanned = 0

    for h5_path in h5_paths:
        terrain, active, cruise = extract_episode_vx(h5_path)
        if terrain_filter and terrain != terrain_filter:
            continue
        scanned += 1
        if active.size > 0:
            all_active.append(active)
            by_terrain_active[terrain].append(active)
        if cruise is not None:
            all_cruise.append(cruise)
            by_terrain_cruise[terrain].append(cruise)

    if scanned == 0:
        raise VxAuditError("Zero episodes matched after filtering.")

    flat_active = np.concatenate(all_active) if all_active else np.empty(0, dtype=np.float64)
    cruise_arr = np.asarray(all_cruise, dtype=np.float64)

    overall_active = _summarize_vx(flat_active, threshold, bins)
    overall_cruise = _summarize_vx(cruise_arr, threshold, bins)

    per_terrain = {}
    for terrain in sorted(set(by_terrain_active) | set(by_terrain_cruise)):
        t_act = np.concatenate(by_terrain_active[terrain]) if by_terrain_active[terrain] else np.empty(0, dtype=np.float64)
        t_cr = np.asarray(by_terrain_cruise[terrain], dtype=np.float64)
        per_terrain[terrain] = dict(
            active_frames=_summarize_vx(t_act, threshold, bins),
            episode_cruise=_summarize_vx(t_cr, threshold, bins),
        )

    passed = (
        overall_active["count"] > 0
        and overall_active["frac_ge_threshold"] > min_frac
    )
    report = dict(
        episodes_scanned=scanned,
        threshold_vx_mps=float(threshold),
        min_required_fraction=float(min_frac),
        passed=bool(passed),
        overall_active_frames=overall_active,
        overall_episode_cruise=overall_cruise,
        per_terrain=per_terrain,
    )
    if not passed:
        raise VxAuditError(
            f"P0-1 vx gate FAILED: active_frames frac(vx >= {threshold:.2f}) = "
            f"{overall_active['frac_ge_threshold']:.4f} <= {min_frac:.2f} "
            f"(min={overall_active['min']}, p50={overall_active['p50']}, max={overall_active['max']})"
        )
    return report


def _write_synthetic_h5(path: Path, terrain: str, sched_1env: np.ndarray) -> None:
    with h5py.File(path, "w") as f:
        f.attrs["terrain_type"] = terrain
        f.create_dataset("command", data=sched_1env.astype(np.float32))


def _p0_1_locked_schedule(steps: int, dt: float, vx_pool: list[float], seed: int, stand_lead_s: float = 0.6) -> np.ndarray:
    """Exact reproduction of the P0-1 bug: build_obstacle_schedule(1, ...) always selects vx_pool[0]."""
    rng = np.random.default_rng(seed + 137)
    sched = np.zeros((steps, 5), dtype=np.float32)
    lead = max(0, round(stand_lead_s / dt))
    ramp = max(2, round(0.20 / dt))
    vx = float(vx_pool[0 % len(vx_pool)])
    if rng.random() < 0.5:
        vx = float(np.clip(vx + rng.uniform(-0.04, 0.04), 0.25, 0.72))
    sched[lead:, 0] = vx
    if lead > 0:
        sched[:lead, 3] = 1.0
    sched[lead : min(steps, lead + ramp), 0] = vx * np.linspace(0.2, 1.0, min(ramp, max(1, steps - lead)))
    return sched


def _valid_multispeed_schedule(n_envs: int, steps: int, dt: float, vx_lo: float, vx_hi: float, seed: int, stand_lead_s: float = 0.6) -> np.ndarray:
    """Stratified [vx_lo, vx_hi] multi-speed schedule avoiding P0-1."""
    rng = np.random.default_rng(seed + 137)
    sched = np.zeros((steps, n_envs, 5), dtype=np.float32)
    lead = max(0, round(stand_lead_s / dt))
    ramp = max(2, round(0.20 / dt))
    edges = np.linspace(vx_lo, vx_hi, n_envs + 1)
    vx_vals = rng.uniform(edges[:-1], edges[1:])
    rng.shuffle(vx_vals)
    for eid in range(n_envs):
        vx = float(vx_vals[eid])
        sched[lead:, eid, 0] = vx
        if lead > 0:
            sched[:lead, eid, 3] = 1.0
        sched[lead : min(steps, lead + ramp), eid, 0] = vx * np.linspace(0.2, 1.0, min(ramp, max(1, steps - lead)))
    return sched


def run_self_test() -> None:
    dt = 0.02
    steps = 300
    with tempfile.TemporaryDirectory(prefix="vx_audit_selftest_") as tmp:
        tmp_dir = Path(tmp)

        # Case 1: P0-1 locked vx_pool[0] schedule MUST be REJECTED (0% >= 0.45 m/s)
        bad_dir = tmp_dir / "bad_p0_1"
        bad_dir.mkdir()
        bad_index = {}
        vx_pool = [0.35, 0.40, 0.45, 0.50, 0.55]
        for i in range(32):
            sched = _p0_1_locked_schedule(steps, dt, vx_pool, seed=1000 + i)
            ep_path = bad_dir / f"episode_{i:03d}.h5"
            _write_synthetic_h5(ep_path, "stairs_down", sched)
            bad_index[f"bad_{i:03d}"] = {"h5_path": str(ep_path)}
        bad_idx_path = bad_dir / "dataset_index.json"
        bad_idx_path.write_text(json.dumps(bad_index))

        bad_paths = collect_h5_paths(index_paths=[bad_idx_path])
        rejected = False
        rejection_msg = ""
        try:
            audit_dataset(bad_paths, threshold=0.45, min_frac=0.30)
        except VxAuditError as exc:
            rejected = True
            rejection_msg = str(exc)
        assert rejected, "Self-test expected P0-1 locked vx_pool[0] schedule to be REJECTED!"

        # Case 2: Valid [0.35, 0.55] multi-speed schedule MUST be ACCEPTED (> 30% >= 0.45 m/s)
        good_dir = tmp_dir / "good_dr"
        good_dir.mkdir()
        good_index = {}
        sched_batch = _valid_multispeed_schedule(32, steps, dt, 0.35, 0.55, seed=2026)
        for i in range(32):
            ep_path = good_dir / f"episode_{i:03d}.h5"
            _write_synthetic_h5(ep_path, "stairs_down", sched_batch[:, i, :])
            good_index[f"good_{i:03d}"] = {"h5_path": str(ep_path)}
        good_idx_path = good_dir / "dataset_index.json"
        good_idx_path.write_text(json.dumps(good_index))

        good_paths = collect_h5_paths(index_paths=[good_idx_path])
        report = audit_dataset(good_paths, threshold=0.45, min_frac=0.30)
        temp_out = tmp_dir / "vx_audit.json"
        temp_out.write_text(json.dumps(report, indent=2) + "\n")
        assert report["passed"] is True
        assert report["overall_active_frames"]["frac_ge_threshold"] > 0.30
        assert report["overall_episode_cruise"]["frac_ge_threshold"] > 0.30

        print(json.dumps(dict(
            self_test="PASS",
            p0_1_rejected=True,
            p0_1_rejection_reason=rejection_msg,
            valid_schedule_accepted=True,
            valid_active_frac_ge_045=round(report["overall_active_frames"]["frac_ge_threshold"], 4),
            valid_cruise_frac_ge_045=round(report["overall_episode_cruise"]["frac_ge_threshold"], 4),
            valid_stats=report["overall_active_frames"],
        ), indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=Path, action="append", default=[], help="Dataset index JSON path (repeatable)")
    ap.add_argument("--dataset-dirs", type=Path, action="append", default=[], help="Directory to scan recursively for episode_*.h5 (repeatable)")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output JSON path (default: datasets/vx_audit.json)")
    ap.add_argument("--threshold", type=float, default=0.45, help="vx threshold in m/s (default: 0.45)")
    ap.add_argument("--min-frac", type=float, default=0.30, help="Minimum required fraction with vx >= threshold (default: 0.30)")
    ap.add_argument("--terrain-filter", default="", help="Optional single terrain_type filter")
    ap.add_argument("--self-test", action="store_true", help="Run CPU self-test in a cleaned temp directory (does not write datasets/vx_audit.json)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.index and not args.dataset_dirs:
        ap.error("Specify at least one --index or --dataset-dirs, or pass --self-test.")

    h5_paths = collect_h5_paths(index_paths=args.index, dataset_dirs=args.dataset_dirs)
    report = audit_dataset(
        h5_paths,
        threshold=args.threshold,
        min_frac=args.min_frac,
        terrain_filter=args.terrain_filter,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(
        output=str(args.output),
        episodes_scanned=report["episodes_scanned"],
        passed=report["passed"],
        active_frac_ge_threshold=round(report["overall_active_frames"]["frac_ge_threshold"], 4),
        cruise_frac_ge_threshold=round(report["overall_episode_cruise"]["frac_ge_threshold"], 4),
    ), indent=2))


if __name__ == "__main__":
    main()
