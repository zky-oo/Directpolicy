"""Fail-closed validator for Run 3F Arm A / Arm B +50 checkpoints before Gate 1 evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

EXPECTED_BASE_SHA256 = "e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5"
ARM_META = {
    "a": ("joint_stairs_dr_run3f_a_dur0", 0.0),
    "b": ("joint_stairs_dr_run3f_b_dur1", -1.0),
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_finite(obj) -> None:
    if torch.is_tensor(obj):
        assert torch.isfinite(obj).all(), "Nonfinite tensor found in checkpoint"
    elif isinstance(obj, dict):
        for v in obj.values():
            check_finite(v)
    elif isinstance(obj, (tuple, list)):
        for v in obj:
            check_finite(v)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=["a", "b"])
    args = ap.parse_args()

    exp_name, exp_w = ARM_META[args.arm]
    root = Path(__file__).resolve().parents[2]
    runs = [
        p for p in (root / "teachers/sim2real_dr_20261215").glob(f"*-{exp_name}-locomotion")
        if (p / "run_metadata.json").exists()
    ]
    assert len(runs) == 1, f"Expected exactly 1 run dir for {exp_name}, got {runs}"
    run = runs[0]

    meta = json.loads((run / "run_metadata.json").read_text())
    assert meta["seed"] == 20261215, meta["seed"]
    assert meta["fixed_full_dr_alpha"] is True
    assert meta["ee_reset_mask_config"]["enable_reset_ee_mask"] is True
    assert sha256_file(Path(meta["start_checkpoint"])) == EXPECTED_BASE_SHA256

    actual = json.loads((run / "run3f_actual.json").read_text())
    assert actual["arm"] == args.arm and actual["name"] == exp_name
    assert float(actual["clean_duration_add_weight"]) == exp_w
    assert int(actual["start_iter"]) == 74998
    assert int(actual["ppo_updates_completed"]) == 50
    assert int(actual["calls"]) >= 1200 and int(actual["active_env_ticks"]) > 0

    lines = [json.loads(line) for line in (run / "ee_reset_train_telemetry.jsonl").read_text().splitlines()]
    assert [int(x["delta_iter"]) for x in lines] == list(range(1, 51)), f"delta_iter mismatch len={len(lines)}"
    for x in lines:
        assert x["enable_reset_ee_mask"] is True
        assert x["bad_F_dist_gt_2m_total"] == x["masked_F_max_N"] == x["masked_obs_max_N"] == x["mask_remaining_max"] == 0

    manifest = json.loads((run / "checkpoints_manifest.json").read_text())["checkpoints"]
    assert set(manifest.keys()) == {"+50"}, manifest.keys()
    cp = manifest["+50"]
    assert int(cp["abs_iter"]) == 75047 and int(cp["delta_iters"]) == 50
    pt_path = run / cp["filename"]
    assert pt_path.name == "model_75047.pt" and pt_path.is_file()
    assert sha256_file(pt_path) == cp["sha256"]

    model = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    assert model["experiment_config"]["training"]["name"] == exp_name
    for k, v in model.items():
        if k != "experiment_config":
            check_finite(v)
    print(pt_path)


if __name__ == "__main__":
    main()
