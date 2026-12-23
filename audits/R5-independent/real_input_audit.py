"""Stage 1: Audit all real state/odom/ESKF channels across walk_prev1 and latest_walk segments."""
import io
import json
import struct
import zipfile
from pathlib import Path
import numpy as np

ZIP_PATH = Path("G1-1214-replay.zip")
OUT_JSON = Path("real_input_audit.json")


def quat_to_rpy_deg(q):
    qn = q / np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-12, None)
    w, x, y, z = qn.T
    roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - x * z), -1.0, 1.0)))
    yaw = np.degrees(np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))
    return roll, pitch, yaw


def grav_b(q):
    qn = q / np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-12, None)
    w, x, y, z = qn.T
    return np.column_stack([2 * (w * y - x * z), -2 * (w * x + y * z), 2 * (x * x + y * y) - 1.0])


def parse_eskf_bin(raw):
    dt = np.dtype(list(zip(
        "ns d idx seq dt pr sh quat gyro acc q dq cmd pv ba pp sv sp pa sa pt pz sz".split(),
        "u8 u8 u4 u4 f4 f4 f4 4f 3f 3f 12f 12f 3f 3f 3f 3f 3f 3f 2u1 2u1 2u1 u1 u1".split(),
    )))
    magic, ver, size, start, count = struct.unpack("<8sIIQQ", raw[:32])
    assert magic == b"G1ESKF1K" and size == dt.itemsize == 252
    return int(start), np.frombuffer(raw[32:], dtype=dt)


def st(x):
    x = np.asarray(x, dtype=np.float64)
    return {
        "mean": round(float(x.mean()), 4),
        "std": round(float(x.std()), 4),
        "min": round(float(x.min()), 4),
        "p50": round(float(np.median(x)), 4),
        "max": round(float(x.max()), 4),
    }


def summarize_seg(a, t, mask, eskf=None, eskf_t=None):
    idx = np.flatnonzero(mask)
    fb = a["motor_feedback"].reshape(len(t), 12, 6).astype(np.float64)
    roll, pitch, yaw = quat_to_rpy_deg(a["pelvis_quaternion_wxyz"].astype(np.float64))
    g = grav_b(a["pelvis_quaternion_wxyz"].astype(np.float64))
    gyro = a["pelvis_gyro_rad_s"].astype(np.float64)
    cmd = a["command"].astype(np.float64)
    q = a["measured"].astype(np.float64)
    dq = a["dq"].astype(np.float64)
    sent = a["sent"].astype(np.float64)
    tgt = a["target"].astype(np.float64)
    dp = a["odom_dp_h"].astype(np.float64)
    vh = a["odom_vel_h"].astype(np.float64)
    dyaw = a["odom_dyaw"].astype(np.float64)
    nis = a["odom_nis"].astype(np.float64)
    slip = a["odom_slip_flag"].astype(bool)
    cp = a["odom_contact_prob"].astype(np.float64)
    zupt = a["odom_zupt"].astype(bool)
    age_ms = (a["source_ns"].astype(np.int64) - a["depth_ns"].astype(np.int64)) / 1e6

    # Check q/dq consistency vs motor_feedback (leg 12)
    leg_q_diff = float(np.max(np.abs(q[idx, :12] - fb[idx, :, 0])))
    leg_dq_diff = float(np.max(np.abs(dq[idx, :12] - fb[idx, :, 1])))
    # Check upper body drift vs standing ref
    upper_std = np.round(q[idx, 15:].std(axis=0), 4).tolist()
    # Joint mean on leg 12 (q, sent, target)
    out = {
        "n": int(len(idx)),
        "t_span": [round(float(t[idx[0]]), 3), round(float(t[idx[-1]]), 3)],
        "cmd_mean": np.round(cmd[idx].mean(axis=0), 4).tolist(),
        "roll_deg": st(roll[idx]),
        "pitch_deg": st(pitch[idx]),
        "yaw_delta_deg": round(float(yaw[idx[-1]] - yaw[idx[0]]), 2),
        "odom_dyaw_sum_deg": round(float(np.degrees(dyaw[idx[1:]].sum())), 2),
        "grav_mean": np.round(g[idx].mean(axis=0), 4).tolist(),
        "gyro_mean": np.round(gyro[idx].mean(axis=0), 4).tolist(),
        "gyro_std": np.round(gyro[idx].std(axis=0), 4).tolist(),
        "odom_dp_sum_m": np.round(dp[idx[1:]].sum(axis=0), 4).tolist(),
        "odom_vel_h_mean": np.round(vh[idx].mean(axis=0), 4).tolist(),
        "odom_contact_prob_mean": np.round(cp[idx].mean(axis=0), 4).tolist(),
        "odom_contact_prob_gt05": np.round((cp[idx] > 0.5).mean(axis=0), 4).tolist(),
        "odom_slip_frac_LR": np.round(slip[idx].mean(axis=0), 4).tolist(),
        "odom_zupt_frac": round(float(zupt[idx].mean()), 4),
        "odom_nis_p50_p95_LR": [
            round(float(np.percentile(nis[idx, 0], 50)), 2),
            round(float(np.percentile(nis[idx, 0], 95)), 2),
            round(float(np.percentile(nis[idx, 1], 50)), 2),
            round(float(np.percentile(nis[idx, 1], 95)), 2),
        ],
        "odom_valid_frac": round(float(a["odom_valid"][idx].mean()), 4),
        "depth_age_ms_p50_max": [round(float(np.median(age_ms[idx])), 2), round(float(age_ms[idx].max()), 2)],
        "kp_unique_leg": [sorted(set(round(float(v), 1) for v in np.unique(fb[idx, j, 4]))) for j in range(12)],
        "kd_unique_leg": [sorted(set(round(float(v), 1) for v in np.unique(fb[idx, j, 5]))) for j in range(12)],
        "tau_abs_p95_leg": np.round(np.percentile(np.abs(fb[idx, :, 2]), 95, axis=0), 2).tolist(),
        "tau_mean_leg": np.round(fb[idx, :, 2].mean(axis=0), 2).tolist(),
        "q_mean_leg": np.round(q[idx, :12].mean(axis=0), 4).tolist(),
        "tgt_minus_q_mean_leg": np.round((tgt[idx, :12] - q[idx, :12]).mean(axis=0), 4).tolist(),
        "tgt_minus_sent_abs_p95_leg": np.round(np.percentile(np.abs(tgt[idx, :12] - sent[idx, :12]), 95, axis=0), 4).tolist(),
        "sent_minus_lowcmd_abs_p95_leg": np.round(np.percentile(np.abs(sent[idx, :12] - fb[idx, :, 3]), 95, axis=0), 4).tolist(),
        "leg_q_fb_max_diff": round(leg_q_diff, 4),
        "leg_dq_fb_max_diff": round(leg_dq_diff, 4),
        "upper_q_max_std": float(max(upper_std)),
    }
    if eskf is not None:
        em = (eskf_t >= t[idx[0]]) & (eskf_t <= t[idx[-1]])
        if em.any():
            e = eskf[em]
            # Primary vs shadow ESKF drift in segment
            dp_p = e["pp"][-1] - e["pp"][0]
            dp_s = e["sp"][-1] - e["sp"][0]
            out["eskf_1khz"] = {
                "n": int(em.sum()),
                "prim_dp_m": np.round(dp_p, 4).tolist(),
                "shad_dp_m": np.round(dp_s, 4).tolist(),
                "prim_pv_mean": np.round(e["pv"].mean(axis=0), 4).tolist(),
                "shad_pv_mean": np.round(e["sv"].mean(axis=0), 4).tolist(),
                "prim_ba_mean": np.round(e["ba"].mean(axis=0), 4).tolist(),
                "prim_acc_mean": np.round(e["acc"].mean(axis=0), 4).tolist(),
                "prim_acc_std": np.round(e["acc"].std(axis=0), 4).tolist(),
                "prim_accept_LR": np.round(e["pa"].mean(axis=0), 4).tolist(),
                "shad_accept_LR": np.round(e["sa"].mean(axis=0), 4).tolist(),
                "prim_zupt_frac": round(float(e["pz"].mean()), 4),
                "shad_zupt_frac": round(float(e["sz"].mean()), 4),
            }
    return out


def main():
    res = {}
    with zipfile.ZipFile(ZIP_PATH) as z:
        a1 = dict(np.load(io.BytesIO(z.read("walk_prev1.npz")), allow_pickle=True))
        s1 = int(a1["session_ns"])
        t1 = (a1["source_ns"].astype(np.int64) - s1) * 1e-9
        eskf1_name = f"eskf_1khz_{s1}.bin"
        if eskf1_name in z.namelist():
            _, e1 = parse_eskf_bin(z.read(eskf1_name))
            et1 = (e1["ns"].astype(np.int64) - s1) * 1e-9
        else:
            e1 = et1 = None

        segs1 = {
            "normal_straight": (t1 >= 166.07) & (t1 <= 168.625),
            "turn_transition": (t1 >= 168.63) & (t1 < 171.98),
            "pre_lock": (t1 >= 171.98) & (t1 < 173.718),
            "right_lock": (t1 >= 173.718) & (t1 <= 177.342),
            "post_lock_straight": (t1 > 177.342) & (t1 <= 178.48),
            "post_lock_turn": (t1 >= 178.50) & (t1 <= 181.50),
        }
        res["walk_prev1"] = {k: summarize_seg(a1, t1, m, e1, et1) for k, m in segs1.items()}

        # Detect when cmd[2] == 0 vs nonzero and exact transition into right lock
        a2 = dict(np.load(io.BytesIO(z.read("latest_walk_20261124.npz")), allow_pickle=True))
        s2 = int(a2["session_ns"])
        t2 = (a2["source_ns"].astype(np.int64) - s2) * 1e-9
        _, e2 = parse_eskf_bin(z.read(f"eskf_1khz_{s2}.bin"))
        et2 = (e2["ns"].astype(np.int64) - s2) * 1e-9
        res["latest_walk"] = {
            "up_active": summarize_seg(a2, t2, (t2 >= 10.0) & (t2 <= 17.2), e2, et2),
        }

        # Key observation: check State_Diffusion.cpp desired_ vs last_target in runtime.py AND IMU sign
        fb1 = a1["motor_feedback"].reshape(len(t1), 12, 6)
        res["global_checks"] = {
            "walk_prev1_first_last_t": [round(float(t1[0]), 3), round(float(t1[-1]), 3)],
            "walk_prev1_odom_dp_tot": np.round(a1["odom_dp_h"].sum(axis=0), 4).tolist(),
            "walk_prev1_eskf_prim_end": np.round(e1["pp"][-1], 4).tolist() if e1 is not None else "unavailable_in_zip",
            "walk_prev1_eskf_shad_end": np.round(e1["sp"][-1], 4).tolist() if e1 is not None else "unavailable_in_zip",
            "kp_walk_prev1_tick0": np.round(fb1[0, :, 4], 2).tolist(),
            "kd_walk_prev1_tick0": np.round(fb1[0, :, 5], 2).tolist(),
            "latest_walk_eskf_prim_end": np.round(e2["pp"][-1], 4).tolist(),
            "latest_walk_eskf_shad_end": np.round(e2["sp"][-1], 4).tolist(),
        }

    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print("REAL_INPUT_AUDIT_OK", OUT_JSON)
    for seg in ("normal_straight", "pre_lock", "right_lock", "post_lock_turn"):
        v = res["walk_prev1"][seg]
        print(
            f"[{seg:16s}] n={v['n']:3d} cmd={v['cmd_mean']} roll={v['roll_deg']['p50']}[{v['roll_deg']['min']},{v['roll_deg']['max']}] "
            f"pitch={v['pitch_deg']['p50']} dyaw_imu={v['yaw_delta_deg']} dyaw_od={v['odom_dyaw_sum_deg']} "
            f"dp={v['odom_dp_sum_m']} cp={v['odom_contact_prob_mean']} slip={v['odom_slip_frac_LR']} "
            f"nis_p95=({v['odom_nis_p50_p95_LR'][1]},{v['odom_nis_p50_p95_LR'][3]})"
        )
        if "eskf_1khz" in v:
            ek = v["eskf_1khz"]
            print(f"   ESKF prim_dp={ek['prim_dp_m']} shad_dp={ek['shad_dp_m']} ba={ek['prim_ba_mean']} acc_pa={ek['prim_accept_LR']} acc_sa={ek['shad_accept_LR']}")
    uv = res["latest_walk"]["up_active"]
    print(f"[up_active       ] n={uv['n']:3d} dp={uv['odom_dp_sum_m']} cp={uv['odom_contact_prob_mean']} slip={uv['odom_slip_frac_LR']} roll={uv['roll_deg']['p50']} pitch={uv['pitch_deg']['p50']} dyaw_imu={uv['yaw_delta_deg']} dyaw_od={uv['odom_dyaw_sum_deg']}")


if __name__ == "__main__":
    main()
