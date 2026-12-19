"""Group B B1 (5 Hz) / B2 (50 Hz) evaluator built directly on eval_multiskill_dp.eval_worker."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

GROUP_B_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = GROUP_B_DIR.parent
for _p in (
    str(GROUP_B_DIR),
    str(SCRIPTS_DIR),
    "/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap",
    "/data/g1_stairs_work/g1_waist_heightmap_20261201",
    "/data/g1_stairs_work/g1_waist_d455_20261201",
    "/data/g1_stairs_work/g1_reference_continuity_20261121/src",
    "/data/g1_stairs_work/g1_reference_continuity_20261121/eval",
    "/data/g1_stairs_work/g1_head_stairs_20261127",
    "/data/g1_stairs_work/ref_runtime/reference",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import isaacgym  # noqa: F401
import numpy as np
import torch

import eval_multiskill_dp as dp
from pointmap_student_runtime import NORM_PATH, _PointMapBase
from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON
from recording_math import URDFFK, quaternion_matrix, rotate
from tracker import InferenceTracker, features, local_reference_targets


def rot6d_to_mat_np(r6: np.ndarray) -> np.ndarray:
    c1 = r6[..., :3]
    c2 = r6[..., 3:6]
    c1 = c1 / np.maximum(np.linalg.norm(c1, axis=-1, keepdims=True), 1e-8)
    c2 = c2 - c1 * np.sum(c1 * c2, axis=-1, keepdims=True)
    c2 = c2 / np.maximum(np.linalg.norm(c2, axis=-1, keepdims=True), 1e-8)
    c3 = np.cross(c1, c2)
    return np.stack([c1, c2, c3], axis=-1)


def mat_to_quat_xyzw_np(R: np.ndarray) -> np.ndarray:
    flat = R.reshape(-1, 3, 3)
    out = np.zeros((len(flat), 4), dtype=np.float32)
    for i, m in enumerate(flat):
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = math.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-12)) * 2.0
            w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = math.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-12)) * 2.0
            w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
        else:
            s = math.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-12)) * 2.0
            w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
        nrm = math.sqrt(x * x + y * y + z * z + w * w) + 1e-12
        out[i] = [x / nrm, y / nrm, z / nrm, w / nrm]
    return out.reshape(R.shape[:-2] + (4,))


def heading_matrix_np(quat_xyzw: np.ndarray) -> np.ndarray:
    R = quaternion_matrix(quat_xyzw)
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    H = np.zeros((len(yaw), 3, 3), dtype=np.float32)
    H[:, 0, 0] = c
    H[:, 0, 1] = -s
    H[:, 1, 0] = s
    H[:, 1, 1] = c
    H[:, 2, 2] = 1.0
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refgen", type=Path, required=True)
    ap.add_argument("--tracker", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--terrain", required=True)
    ap.add_argument("--delay-substeps", type=int, default=4)
    ap.add_argument("--replan-interval", type=int, default=10, help="10=B1(5Hz), 1=B2(50Hz)")
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--levels", default="")
    ap.add_argument("--vx", type=float)
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--goal-distance", type=float)
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()

    # Match exact terrain defaults from eval_multiskill_dp.py (same as group_b/evaluate.py)
    spec_map = {
        "flat": dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels="", seed=20261406),
        "gap": dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels="1,2,3,4,5,6", seed=20261306),
        "stairs_up": dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels="1,2,3,4,5,6", seed=20261206),
        "stairs_down": dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels="1,2,3,4,5,6", seed=20261206),
        "slopes": dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels="1,2,3,4,5,6", seed=20261206),
        "low_platforms": dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels="1,2,3,4,5,6", seed=20261206),
        "low_platforms_single": dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels="1,2,3,4,5,6", seed=20261206),
        "stepping_stones_columns": dict(vx=0.45, seconds=14.0, goal_dist=2.5, levels="1,2,3,4,5,6", seed=20261206),
    }
    spec = spec_map.get(args.terrain, dict(vx=0.5, seconds=14.0, goal_dist=2.5, levels="1,2,3,4,5,6", seed=20261206))
    vx = args.vx if args.vx is not None else spec["vx"]
    seconds = args.seconds if args.seconds is not None else spec["seconds"]
    goal_dist = args.goal_distance if args.goal_distance is not None else spec["goal_dist"]
    levels = args.levels if args.levels else spec["levels"]
    seed = args.seed if args.seed is not None else spec["seed"]

    env_holder = {}
    import holosoma.utils.sim_utils as _sim_utils
    orig_setup = _sim_utils.setup_simulation_environment

    def wrapped_setup(*a_args, **kw_args):
        env, a, b = orig_setup(*a_args, **kw_args)
        env_holder["env"] = env
        return env, a, b

    _sim_utils.setup_simulation_environment = wrapped_setup

    touchdown_events = []

    class RefGenTrackerStudent:
        def __init__(self, checkpoint, online, *, count, device="cuda:0", default_upper_reference=None, **kwargs):
            self.count = count
            self.device = device
            self.replan_interval = int(args.replan_interval)
            self.default_upper_reference = default_upper_reference
            self.refgen = _PointMapBase(
                args.refgen, online, count=count, device=device,
                cfg_mode="off", cfg_scale=1.0, det_z0=True,
            )
            self.tracker = InferenceTracker(args.tracker, device)
            norm = json.loads(NORM_PATH.read_text())["fields"]
            self.q_mean = np.asarray(norm["state"]["mean"][:29], dtype=np.float32)
            self.q_std = np.asarray(norm["state"]["std"][:29], dtype=np.float32)
            self.fut_mean = np.asarray(norm["future_state"]["mean"], dtype=np.float32)
            self.fut_std = np.asarray(norm["future_state"]["std"], dtype=np.float32)
            self.fk = None
            self.foot_indices = None
            self.sole_offsets = None
            self.in_contact = np.ones((count, 2), dtype=bool)

            self.tick = 0
            self.plan_tick = -999
            self.q_plan = None
            self.dq_plan = None
            self.root_plan = None
            self.sole_plan = None
            self.sole_world_plan = None
            self.ready = False

        def _ensure_fk(self):
            if self.fk is None:
                sim = env_holder["env"].simulator
                self.fk = URDFFK(dp.URDF_PATH, sim.dof_names)
                self.foot_indices = [sim.body_names.index(side + "_ankle_roll_link") for side in ("left", "right")]
                self.sole_offsets = np.stack([self.fk.sole_offsets[s] for s in ("left", "right")], axis=0).astype(np.float32)

        @torch.no_grad()
        def _replan(self, root_now: np.ndarray, q_now: np.ndarray, bank, when: float, upper_reference):
            obs = self.refgen.observation(bank, when)
            if obs is None:
                return
            uref = np.zeros((self.count, 10, 15), dtype=np.float32)
            if upper_reference is not None:
                uref[:, :, :-1] = upper_reference[:, None, :]
                uref[:, :, -1] = 1.0
            obs["upper_reference"] = torch.as_tensor(uref, device=self.device)

            za = torch.zeros((self.count, HORIZON, ACTION_DIM), device=self.device)
            zs = torch.zeros((self.count, HORIZON, CONTINUOUS_DIM), device=self.device)
            q_norm, s_norm = self.refgen.sampler.denoise(obs, za, zs)
            q_np = q_norm.float().cpu().numpy() * self.q_std[None, None, :] + self.q_mean[None, None, :]
            s_np_raw = s_norm.float().cpu().numpy()
            s_np = s_np_raw[:, :, :192] * self.fut_std[None, None, :192] + self.fut_mean[None, None, :192]

            q_ext = np.concatenate([q_now[:, None, :], q_np], axis=1)
            dq_np = np.zeros_like(q_np)
            dq_np[:, :-1, :] = (q_ext[:, 2:, :] - q_ext[:, :-2, :]) / 0.04
            dq_np[:, -1, :] = (q_ext[:, -1, :] - q_ext[:, -2, :]) / 0.02
            dq_np = np.clip(dq_np, -20.0, 20.0)

            H = heading_matrix_np(root_now[:, 3:7])
            origin = root_now[:, :3]
            rpos_h = s_np[:, :, 180:183]
            rpos_w = origin[:, None, :] + np.einsum("nhi,nji->nhj", rpos_h, H)
            rrot_h = rot6d_to_mat_np(s_np[:, :, 183:189])
            rrot_w = np.einsum("nij,nhjk->nhik", H, rrot_h)
            rquat_w = mat_to_quat_xyzw_np(rrot_w)
            root_w = np.concatenate([rpos_w, rquat_w], axis=-1).astype(np.float32)

            q_flat = q_np.reshape(-1, 29)
            kin = self.fk.compute(q_flat, np.zeros_like(q_flat))
            lp, _ = self.fk.point(kin, "left_ankle_roll_link", self.fk.sole_offsets["left"])
            rp, _ = self.fk.point(kin, "right_ankle_roll_link", self.fk.sole_offsets["right"])
            sole_local = np.stack([lp, rp], axis=1).reshape(self.count, HORIZON, 2, 3).astype(np.float32)
            sole_w = rpos_w[:, :, None, :] + np.einsum("nhij,nhfj->nhfi", rrot_w, sole_local)

            self.plan_tick = self.tick
            self.q_plan = torch.as_tensor(q_np, dtype=torch.float32, device=self.device)
            self.dq_plan = torch.as_tensor(dq_np, dtype=torch.float32, device=self.device)
            self.root_plan = torch.as_tensor(root_w, dtype=torch.float32, device=self.device)
            self.sole_plan = torch.as_tensor(sole_local, dtype=torch.float32, device=self.device)
            self.sole_world_plan = sole_w
            self.ready = True
            self.refgen.ready = True

        @torch.no_grad()
        def step(self, state114, done, bank, when, defaults, scales, command, upper_reference=None):
            self._ensure_fk()
            sim = env_holder["env"].simulator
            root_now = dp.npcopy(sim.robot_root_states).astype(np.float32)
            self.refgen.state_history.append(np.asarray(state114, np.float32).copy())
            self.refgen.velocity_history.append(np.asarray(done, bool).copy())
            self.refgen.command_history.append(np.asarray(command, np.float32).copy())
            if self.q_plan is None or (self.tick - self.plan_tick) >= self.replan_interval:
                self._replan(root_now, state114[:, :29], bank, when, upper_reference)

            if self.q_plan is None:
                self.tick += 1
                return torch.zeros((self.count, 29), dtype=torch.float32)

            offset = max(0, self.tick - self.plan_tick)
            i1 = min(offset, HORIZON - 1)
            i5 = min(offset + 4, HORIZON - 1)
            idx = [i1, i5]

            q_ref = self.q_plan[:, idx, :]
            dq_ref = self.dq_plan[:, idx, :]
            f_root = self.root_plan[:, idx, :]
            f_sole = self.sole_plan[:, idx, :, :]

            now_t = torch.as_tensor(root_now[:, :7], dtype=torch.float32, device=self.device)
            sole_ref, rot_ref = local_reference_targets(now_t, f_root, f_sole)

            view = torch.as_tensor(state114[:, :96], dtype=torch.float32, device=self.device)
            obs_tr = features(
                view[:, :29], view[:, 29:58], view[:, 58:61], view[:, 64:67],
                view[:, 67:96], q_ref, dq_ref, sole_ref, rot_ref,
            )
            target_np = self.tracker(obs_tr, q_ref, dq_ref).cpu().numpy().astype(np.float32)

            # Log touchdown XY error vs RefGen world foot target
            if self.tick >= 10:
                cf_z = np.abs(dp.npcopy(sim.contact_forces)[:, self.foot_indices, 2])
                f_pos = dp.npcopy(sim._rigid_body_pos)[:, self.foot_indices, :]
                f_rot = dp.npcopy(sim._rigid_body_rot)[:, self.foot_indices, :]
                f_sole_w = f_pos + rotate(quaternion_matrix(f_rot.reshape(-1, 4)).reshape(self.count, 2, 3, 3), self.sole_offsets[None])
                ref_w = self.sole_world_plan[:, i1, :, :]
                for eid in range(self.count):
                    if root_now[eid, 2] < 0.35:
                        continue
                    for si, sn in enumerate(("left", "right")):
                        if not self.in_contact[eid, si] and cf_z[eid, si] > 10.0:
                            err_cm = float(np.linalg.norm(f_sole_w[eid, si, :2] - ref_w[eid, si, :2]) * 100.0)
                            touchdown_events.append(dict(frame=self.tick, episode=eid, foot=sn, foot_err_xy_cm=round(err_cm, 3)))
                            self.in_contact[eid, si] = True
                        elif self.in_contact[eid, si] and cf_z[eid, si] < 6.0:
                            self.in_contact[eid, si] = False

            self.tick += 1
            raw = (target_np.reshape(self.count, 29) - np.asarray(defaults, dtype=np.float32)) / np.asarray(scales, dtype=np.float32)
            return torch.as_tensor(raw, dtype=torch.float32)

    dp.PointMapStudentAdapter = RefGenTrackerStudent
    args.output.mkdir(parents=True, exist_ok=True)
    ns = argparse.Namespace(
        checkpoint=args.refgen,
        output=args.output,
        terrain=args.terrain,
        delay_substeps=args.delay_substeps,
        num_envs=args.num_envs,
        levels=levels,
        vx=vx,
        seconds=seconds,
        goal_distance=goal_dist,
        seed=seed,
        cfg_mode="off",
        cfg_scale=1.0,
        noisy_depth=False,
        no_fuse=True,
        legacy_sent_last_target=False,
        static=1.2,
        dynamic=1.0,
        worker=True,
    )
    out = dp.eval_worker(ns)
    (args.output / "result.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)
    errs = [e["foot_err_xy_cm"] for e in touchdown_events]
    td_out = dict(
        mode="b1_5hz" if args.replan_interval == 10 else ("b2_50hz" if args.replan_interval == 1 else f"replan_{args.replan_interval}"),
        event_count=len(touchdown_events),
        foot_err_median_cm=round(float(np.median(errs)), 2) if errs else None,
        foot_err_p90_cm=round(float(np.percentile(errs, 90)), 2) if errs else None,
        events=touchdown_events,
    )
    (args.output / "foot_touchdown.json").write_text(json.dumps(td_out, indent=2))


if __name__ == "__main__":
    main()
