"""Fail closed before evaluation if the Run 3E run is incomplete, uses wrong weights or contains nonfinite state."""
import hashlib
import json
from pathlib import Path

import torch


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


root = Path(__file__).resolve().parents[2]
runs = [
    p
    for p in (root / "teachers/sim2real_dr_20261215").glob("*-joint_stairs_dr_run3e_h20s-locomotion")
    if (p / "run_metadata.json").exists()
]
assert len(runs) == 1, runs
run = runs[0]
meta = read(run / "run_metadata.json")
assert meta["ee_reset_mask_config"]["enable_reset_ee_mask"] and meta["fixed_full_dr_alpha"]
assert meta["seed"] == 20261215
assert sha(Path(meta["start_checkpoint"])) == "0a6afd7fe022b2a7a08a7de37d695c2a1092f4d04cd9dda1035b91d67c04eb63"

for name in ("checkpoints_manifest.json", "run3d_actual.json", "run3e_horizon.json", "ee_reset_train_telemetry.jsonl"):
    assert (run / name).is_file(), name

horizon = read(run / "run3e_horizon.json")
assert horizon["motion_end_disabled"] is True
assert abs(float(horizon["max_episode_length_s"]) - 20.0) < 1e-9
assert int(horizon["max_episode_length"]) == 1000
assert horizon["parent_ckpt"] == meta["start_checkpoint"]
assert horizon["parent_sha"] == sha(Path(meta["start_checkpoint"]))
assert horizon["run3d_trainer_sha"] == sha(root / "scripts/run3d/train_run3d.py")

real = read(run / "run3d_actual.json")
assert len(real) == 2 and all(x["calls"] >= 2400 and x["active_env_ticks"] > 0 for x in real.values())

lines = [json.loads(line) for line in (run / "ee_reset_train_telemetry.jsonl").read_text().splitlines()]
assert len(lines) == 100, len(lines)
assert [x["delta_iter"] for x in lines] == list(range(1, 101))
for x in lines:
    assert x["enable_reset_ee_mask"]
    assert x["bad_F_dist_gt_2m_total"] == 0, x
    assert x["masked_F_max_N"] == 0.0, x
    assert x["masked_obs_max_N"] == 0.0, x
    assert x["mask_remaining_max"] == 0, x

manifest = read(run / "checkpoints_manifest.json")["checkpoints"]
assert set(manifest) == {"+50", "+100"}


def check(x):
    if torch.is_tensor(x):
        assert torch.isfinite(x).all()
    elif isinstance(x, dict):
        for v in x.values():
            check(v)
    elif isinstance(x, (tuple, list)):
        for v in x:
            check(v)


paths = []
for key, expected_name in (("+50", "model_75246.pt"), ("+100", "model_75296.pt")):
    p = run / manifest[key]["filename"]
    assert p.name == expected_name, p
    assert p.is_file() and p.stat().st_size > 0, p
    assert sha(p) == manifest[key]["sha256"], p
    model = torch.load(str(p), map_location="cpu", weights_only=False)
    assert model["experiment_config"]["training"]["name"] == "joint_stairs_dr_run3e_h20s"
    terms = (model["experiment_config"].get("reward") or {}).get("terms") or {}
    nf = terms.get("penalty_nonfoot_contact_substep")
    if nf is not None:
        weight = nf.get("weight") if isinstance(nf, dict) else getattr(nf, "weight", None)
        assert float(weight) == 0.0, (key, weight)
    for k, v in model.items():
        if k != "experiment_config":
            check(v)
    del model
    paths.append(str(p))

print(paths[0], paths[1])
