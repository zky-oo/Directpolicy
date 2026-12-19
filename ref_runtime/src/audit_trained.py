"""Read-only integrity and guidance checks for the three frozen pilot runs."""

import gc
import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data._utils.collate import default_collate
import numpy as np

from policy import Diffusion, JointDenoiser, sample_two_steps
from teacher_recording_v2.teacher_dataset import TeacherDataset
from train import load_manifest, sha256
from checkpoint_io import load_policy


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[101])
    parser.add_argument('--allow-legacy-diagnostic', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    normalizer_path = root / "metadata/normalizer.json"
    manifest_path = root / "metadata/dataset_manifest.json"
    manifest_hash, norm_hash = sha256(manifest_path), sha256(normalizer_path)
    norm = json.loads(normalizer_path.read_text())
    manifest = load_manifest(manifest_path, root / "data")
    dataset = TeacherDataset(manifest, split="val", normalizer=norm,
                             velocity_dropout=0.0, velocity_commands_only=True)
    obs = default_collate([dataset[0]])["obs"]
    obs = {key: obs[key] for key in
           ("state", "depth", "depth_valid", "depth_age", "base_velocity_valid", "command")}
    model = JointDenoiser().cpu().eval()
    normalizer = norm["fields"]["future_state"]
    command_forward = torch.tensor([[0.5, 0.0, 0.0]])
    command_backward = torch.tensor([[-0.5, 0.0, 0.0]])
    command_mean = np.asarray(norm["fields"]["command"]["mean"], np.float32)[:3]
    command_std = np.asarray(norm["fields"]["command"]["std"], np.float32)[:3]

    def conditioned_observation(command):
        history = np.tile(np.asarray(command, np.float32), (10, 1))
        normalized = (history-command_mean)/command_std
        variant = dict(obs)
        variant["command"] = torch.as_tensor(normalized, dtype=torch.float32).unsqueeze(0)
        return variant
    results = []
    for seed in args.seeds:
        run = args.run_root / ("seed" + str(seed))
        result = {"seed": seed}
        for name in ("best", "last"):
            checkpoint = torch.load(run / (name + ".pt"), map_location="cpu", weights_only=False)
            model, diffusion, info = load_policy(run/(name+'.pt'), normalizer_path,
                                                 manifest_path=manifest_path,
                                                 allow_legacy=args.allow_legacy_diagnostic)
            assert checkpoint["seed"] == seed
            assert checkpoint["manifest_sha256"] == manifest_hash
            assert checkpoint["normalizer_sha256"] == norm_hash
            assert math.isfinite(checkpoint["best_val_action"])
            assert all(torch.isfinite(v).all().item() for v in checkpoint["ema"].values())
            model.load_state_dict(checkpoint["ema"], strict=True)
            result[name] = {"step": int(checkpoint["step"]),
                            "best_val_action": float(checkpoint["best_val_action"])}
            if name == "best":
                # Same observation and random noise isolate the guidance path.
                torch.manual_seed(901)
                base, base_state, _ = sample_two_steps(model, diffusion, obs, normalizer)
                torch.manual_seed(901)
                zero, _, _ = sample_two_steps(model, diffusion, obs, normalizer,
                                              command_forward, guidance_scale=0.0)
                torch.manual_seed(901)
                forward, forward_state, _ = sample_two_steps(model, diffusion, obs, normalizer,
                                                            command_forward, guidance_scale=1.0)
                torch.manual_seed(901)
                backward, _, _ = sample_two_steps(model, diffusion, obs, normalizer,
                                                  command_backward, guidance_scale=1.0)
                assert all(torch.isfinite(v).all().item() for v in
                           (base, base_state, forward, forward_state, backward))
                result["zero_matches_unguided"] = bool(torch.equal(base, zero))
                result["guidance_action_max_abs_difference"] = float((forward[:, :4] - base[:, :4]).abs().max())
                result["command_action_max_abs_difference"] = float((forward[:, :4] - backward[:, :4]).abs().max())
                torch.manual_seed(901)
                conditioned_f, _, _ = sample_two_steps(model, diffusion,
                                                      conditioned_observation([0.5, 0.0, 0.0]), normalizer)
                torch.manual_seed(901)
                conditioned_b, _, _ = sample_two_steps(model, diffusion,
                                                      conditioned_observation([-0.5, 0.0, 0.0]), normalizer)
                result["conditioned_command_action_max_abs_difference"] = float(
                    (conditioned_f[:, :4] - conditioned_b[:, :4]).abs().max())
                assert result["zero_matches_unguided"]
                assert result["guidance_action_max_abs_difference"] > 1e-7
                assert result["command_action_max_abs_difference"] > 1e-7
                assert result["conditioned_command_action_max_abs_difference"] > 1e-7
            del checkpoint
            gc.collect()
        values = [json.loads(line) for line in (run / "train.log").read_text().splitlines()]
        vals = [x for x in values if x.get("event") == "val"]
        assert vals and vals[-1]["step"] == result['last']['step']
        result["first_val"] = vals[0]
        result["final_val"] = vals[-1]
        results.append(result)
        print(json.dumps(result), flush=True)
    report = {"kind": "offline checkpoint and fixed-observation guidance audit; not closed-loop success",
              "manifest_sha256": manifest_hash, "normalizer_sha256": norm_hash,
              "results": results}
    destination = args.run_root / "checkpoint_audit.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print("audit complete: " + str(destination), flush=True)


if __name__ == "__main__":
    main()
