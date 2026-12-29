"""R8-v2 data reader: strict rt_job data contract, batched device pointmaps, new statistics."""
from collections import OrderedDict
import math
from pathlib import Path

import numpy as np
import torch

import bc_data
from bc_data import BCData, DT, HISTORY, STATE_DIM, SLOTS, PM_H, PM_W
from pointmap_3d import depth_to_pointmap_torch
from pointmap_sparse import align_torch

PM_AUG_RECIPE = dict(
    depth_noise_std_m=0.004,
    pixel_dropout_p=0.02,
    pitch_jitter_deg=1.0,
    z_jitter_m=0.015,
)

RT_JOB_KEYS = ("seed", "scenario", "split", "n", "variant", "delay_substeps", "dr")
RT_VARIANTS = ("normal", "long", "cycle")
RT_DELAY_SUBSTEPS = (4, 5, 6)


def randomize_pointmap(pm):
    """PointMap PM_AUG_RECIPE geometric/pixel augmentation on device."""
    b = pm.shape[0]
    kw = dict(device=pm.device, dtype=pm.dtype)
    valid = pm[:, :, 3] > 0.5
    dp = (2.0 * torch.rand((b, 1, 1, 1), **kw) - 1.0) * math.radians(PM_AUG_RECIPE["pitch_jitter_deg"])
    cos_p, sin_p = torch.cos(dp), torch.sin(dp)
    x, y, z = pm[:, :, 0], pm[:, :, 1], pm[:, :, 2]
    x_rot = x * cos_p + z * sin_p
    z_rot = -x * sin_p + z * cos_p + (2.0 * torch.rand((b, 1, 1, 1), **kw) - 1.0) * PM_AUG_RECIPE["z_jitter_m"]
    drop = valid & (torch.rand(valid.shape, **kw) < PM_AUG_RECIPE["pixel_dropout_p"])
    keep = valid & ~drop
    zero = torch.zeros_like(x_rot)
    return torch.stack((
        torch.where(keep, x_rot, zero),
        torch.where(keep, y, zero),
        torch.where(keep, z_rot, zero),
        keep.to(pm.dtype),
    ), dim=2)


class RTData(BCData):
    """BCData subclass for R8-v2 runs with rt_job and height_scan.

    write_stats=True is the rank-0 writer: it fits from train, applies
    rt_sampling.fit_scales, and atomically writes normalizer.json.
    write_stats=False only reads the existing normalizer.json.
    Pointmaps are projected and aligned as a batch on the requested device;
    no CPU pointmap LRU cache is populated.
    """

    def __init__(self, root, *, write_stats=True):
        self.root = Path(root).resolve()
        self.norm_path = self.root / "normalizer.json"
        self.manifest_path = None
        self.camera_path = str(bc_data._camera_path())
        self._runs = []
        self._run_data = {}
        self._splits = {}
        self._frame_cache = OrderedDict()
        self._discover()
        self._build_index()
        if write_stats:
            import rt_sampling
            norm = self._fit_normalizer()
            norm = rt_sampling.fit_scales(norm)
            bc_data._write_json_atomic(self.norm_path, norm)
        else:
            norm = bc_data._read_json(self.norm_path)
        self._set_stats(norm)
        self._normalizer = norm
        self.provenance = {
            "format": "r8_bc_data",
            "train": [r["name"] for r in self._runs if r["split"] == "train"],
            "val": [r["name"] for r in self._runs if r["split"] == "val"],
            "counts": {k: int(v["n"]) for k, v in self._splits.items()},
            "pools": {k: {p: int(len(x)) for p, x in v["pools"].items()}
                      for k, v in self._splits.items()},
            "normalizer_path": str(self.norm_path),
            "camera_path": self.camera_path,
            "normalizer_written": bool(write_stats),
        }

    def _validate_meta(self, rd, split):
        meta = super()._validate_meta(rd, split)
        job = meta.get("rt_job")
        if not isinstance(job, dict):
            raise ValueError("Missing rt_job dict in {}".format(rd))
        missing = [k for k in RT_JOB_KEYS if k not in job]
        if missing:
            raise ValueError("rt_job missing {} in {}".format(missing, rd))
        for key in ("seed", "scenario", "split", "n"):
            if job[key] != meta[key]:
                raise ValueError("rt_job {} mismatch in {}: {!r} != {!r}".format(
                    key, rd, job[key], meta[key]))
        if job["split"] != split:
            raise ValueError("rt_job split mismatch in {}: {}".format(rd, job["split"]))
        if job["variant"] not in RT_VARIANTS:
            raise ValueError("Bad rt_job variant in {}: {!r}".format(rd, job["variant"]))
        if isinstance(job["delay_substeps"], bool) or job["delay_substeps"] not in RT_DELAY_SUBSTEPS:
            raise ValueError("Bad rt_job delay_substeps in {}: {!r}".format(rd, job["delay_substeps"]))
        if not isinstance(job["dr"], bool):
            raise ValueError("Bad rt_job dr in {}: {!r}".format(rd, job["dr"]))
        if "delay_substeps" in meta and meta["delay_substeps"] != job["delay_substeps"]:
            raise ValueError("rt_job delay_substeps mismatch in {}".format(rd))
        phys = meta.get("rt_physics")
        if (not isinstance(phys, dict) or not isinstance(phys.get("parameters"), dict)
                or not isinstance(phys.get("initial"), dict)):
            raise ValueError("Missing rt_physics parameters/initial dict in {}".format(rd))
        if meta.get("depth_augment_at_capture") is not False:
            raise ValueError("depth_augment_at_capture must be false (clean depth) in {}".format(rd))
        return meta

    def _load_run(self, meta):
        rd = super()._load_run(meta)
        with np.load(meta["ticks_path"], allow_pickle=False) as z:
            if "height_scan" not in z.files:
                raise ValueError("ticks.npz missing height_scan in {}".format(meta["name"]))
            scan = np.asarray(z["height_scan"], dtype=np.float32)
        if scan.shape != (rd.T, rd.N, 16, 10):
            raise ValueError("Bad height_scan shape {} in {}".format(scan.shape, meta["name"]))
        rd.ticks["height_scan"] = scan
        return rd

    def _gather_proprio(self, run_ids, t_arr, env_arr):
        B = len(run_ids)
        states = np.empty((B, HISTORY, STATE_DIM), np.float32)
        commands = np.empty((B, HISTORY, 3), np.float32)
        uppers = np.empty((B, HISTORY, 15), np.float32)
        ages = np.empty((B, SLOTS), np.float32)
        scans = np.empty((B, 16, 10), np.float32)
        cmd_raw = np.empty((B, 3), np.float32)
        offs = np.arange(-9, 1, dtype=np.int64)
        for ri in np.unique(run_ids):
            pos = np.flatnonzero(run_ids == ri)
            rd = self._run_data[int(ri)]
            ts = t_arr[pos]
            es = env_arr[pos]
            d = rd.ticks
            raw_state = np.asarray(d["state"][ts[:, None] + offs[None, :], es[:, None]], dtype=np.float32).copy()
            raw_state[:, :, 61:64] = 0.0
            states[pos] = (raw_state - self.mean_state) / self.std_state
            raw_cmd = np.asarray(d["cmd"][ts[:, None] + offs[None, :], es[:, None], :3], dtype=np.float32)
            commands[pos] = (raw_cmd - self.mean_cmd) / self.std_cmd
            uppers[pos] = rd.upper_ref
            ages[pos] = np.asarray(d["age"][ts, es], dtype=np.float32)
            scans[pos] = np.asarray(d["height_scan"][ts, es], dtype=np.float32)
            cmd_raw[pos] = np.asarray(d["cmd"][ts, es, :3], dtype=np.float32)
        return states, commands, uppers, ages, scans, cmd_raw

    def _pointmap_batch(self, run_ids, t_arr, env_arr, device, augment):
        B = len(run_ids)
        depth = np.empty((B, SLOTS, PM_H, PM_W), np.float32)
        valid = np.empty((B, SLOTS, PM_H, PM_W), np.bool_)
        K_list = []
        cap_pos = np.empty((B, SLOTS, 3), np.float64)
        cap_yaw = np.empty((B, SLOTS), np.float64)
        cap_quat = np.empty((B, SLOTS, 4), np.float32)
        cap_joints = np.empty((B, SLOTS, 29), np.float32)
        pos = np.empty((B, 3), np.float64)
        yaw = np.empty(B, np.float64)
        floor = np.empty(B, np.float64)
        for j in range(B):
            ri = int(run_ids[j]); t = int(t_arr[j]); e = int(env_arr[j])
            rd = self._run_data[ri]
            d = rd.ticks
            lane = rd.lanes[e]
            slots = np.asarray(d["slots"][t, e], dtype=np.float64)
            for s in range(SLOTS):
                fi = self._frame_lookup(lane, float(slots[s]), e, rd.name, t)
                depth[j, s] = np.asarray(lane["depth"][fi], dtype=np.float32) * 0.001
                valid[j, s] = np.asarray(lane["depth_valid"][fi], dtype=bool)
                kval = np.asarray(lane["depth_intrinsics"])
                if kval.ndim >= 2 and kval.shape != (3, 3) and kval.shape[0] == lane["depth"].shape[0]:
                    K = kval[fi]
                else:
                    K = kval
                K_list.append(np.asarray(K, dtype=np.float32))
                ftime = float(lane["depth_time"][fi])
                ktick = int(round(ftime / DT))
                if ktick < 0 or ktick >= rd.T:
                    raise ValueError("Captured frame tick {} out of range".format(ktick))
                cap_pos[j, s] = self._pad_pose(d["odom"], ktick, e)
                cap_yaw[j, s] = self._scalar_field(d["estimate"], ktick, e)
                cap_quat[j, s] = np.asarray(d["root"][ktick, e, 3:7], dtype=np.float32)
                cap_joints[j, s] = np.asarray(d["state"][ktick, e, :29], dtype=np.float32)
            pos[j] = self._pad_pose(d["odom"], t, e)
            yaw[j] = self._scalar_field(d["estimate"], t, e)
            floor[j] = self._scalar_field(d["floor"], t, e)
        dev = torch.device(device)
        depth_t = torch.from_numpy(np.ascontiguousarray(depth)).to(device=dev, dtype=torch.float32)
        valid_t = torch.from_numpy(np.ascontiguousarray(valid)).to(device=dev)
        K_np = np.stack(K_list, axis=0).reshape((B, SLOTS) + K_list[0].shape)
        K_t = torch.from_numpy(np.ascontiguousarray(K_np)).to(device=dev, dtype=torch.float32)
        quat_t = torch.from_numpy(np.ascontiguousarray(cap_quat)).to(device=dev, dtype=torch.float32)
        joints_t = torch.from_numpy(np.ascontiguousarray(cap_joints)).to(device=dev, dtype=torch.float32)
        cap_pos_t = torch.from_numpy(np.ascontiguousarray(cap_pos)).to(device=dev, dtype=torch.float32)
        cap_yaw_t = torch.from_numpy(np.ascontiguousarray(cap_yaw)).to(device=dev, dtype=torch.float32)
        pos_t = torch.from_numpy(np.ascontiguousarray(pos)).to(device=dev, dtype=torch.float32)
        yaw_t = torch.from_numpy(np.ascontiguousarray(yaw)).to(device=dev, dtype=torch.float32)
        floor_t = torch.from_numpy(np.ascontiguousarray(floor)).to(device=dev, dtype=torch.float32)
        if augment:
            depth_t = depth_t + torch.randn_like(depth_t) * PM_AUG_RECIPE["depth_noise_std_m"]
        sole = torch.zeros((B, SLOTS, 2, 3), device=dev, dtype=torch.float32)
        frames = depth_to_pointmap_torch(
            depth_t, valid_t, K_t, sole, quat_t, joints_t, camera=self.camera_path)
        # Recorded odom/estimate already carry online odometry drift; no second historical drift.
        pm = align_torch(frames, cap_pos_t, cap_yaw_t, pos_t, yaw_t, floor_t)
        if augment:
            pm = randomize_pointmap(pm)
        return pm

    def fetch(self, ids, split, device, augment=False):
        ids = np.asarray(ids, dtype=np.int64)
        d = self._splits[split]
        run_ids = d["run_idx"][ids].astype(np.int64)
        t_arr = d["t"][ids].astype(np.int64)
        env_arr = d["env"][ids].astype(np.int64)
        dev = torch.device(device)
        states, commands, uppers, ages, scans, cmd_raw = self._gather_proprio(
            run_ids, t_arr, env_arr)
        action = self._action_for_samples(run_ids, t_arr, env_arr)
        future = self._future_normalized_for_samples(run_ids, t_arr, env_arr)
        pm = self._pointmap_batch(run_ids, t_arr, env_arr, dev, augment)
        to_dev = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(
            device=dev, dtype=torch.float32, non_blocking=(dev.type == "cuda"))
        obs = {
            "state": to_dev(states),
            "base_velocity_valid": torch.zeros((len(ids), HISTORY), dtype=torch.bool, device=dev),
            "command": to_dev(commands),
            "upper_reference": to_dev(uppers),
            "pointmap": pm,
            "depth_age": to_dev(ages),
        }
        return {
            "obs": obs,
            "action": to_dev(action),
            "future_state": to_dev(future),
            "height_scan": to_dev(scans),
            "cmd_raw": to_dev(cmd_raw),
        }
