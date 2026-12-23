from __future__ import annotations
import argparse, hashlib, json, math, sys
from pathlib import Path
import numpy as np

for _p in (
    '/data/g1_stairs_work/multiskill_20261206/scripts',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201',
    '/data/g1_stairs_work/g1_waist_d455_20261201',
    '/data/g1_stairs_work/g1_reference_continuity_20261121/src',
    '/data/g1_stairs_work/g1_reference_continuity_20261121/eval',
    '/data/g1_stairs_work/g1_head_stairs_20261127',
    '/data/g1_stairs_work/ref_runtime/reference',
    '/data/g1_stairs_work/ref_runtime/reference/teacher_recording_v2',
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
from recording_math import URDFFK
from pointmap_cmdcfg import TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy

CKPT = Path('/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt')
CKPT_SHA = 'c3864af936e34981f21e0da624551958ca0269c3f748e39f183c8a21d78d395e'
NORM = Path('/data/g1_stairs_work/g1_hardware_dp_20261123/normalizer.json')
REF_JSON = Path('/data/g1_stairs_work/g1_reference_continuity_20261121/reference_pose.json')
URDF = Path('/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf')
INP = Path('/data/g1_stairs_work/sim2real_dr_20261215/r5_sysid_20261219/results/walk_prev1_inputs.npz')
OUT = Path('/data/g1_stairs_work/sim2real_dr_20261215/r5_sysid_20261219/results/offline_policy_probe.json')


def build_grid_pm(kind: str) -> np.ndarray:
    xs = np.linspace(0.10, 1.90, 96, dtype=np.float32)
    ys = np.linspace(-0.75, 0.75, 54, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)
    valid = np.ones_like(X, dtype=np.float32)
    if kind == 'pm_flat':
        Z = np.zeros_like(X)
    elif kind == 'pm_stairs_down':
        Z = np.where(X > 0.35, -0.16 * np.floor((X - 0.35) / 0.30 + 1.0), 0.0)
    elif kind == 'pm_stairs_up':
        Z = np.where(X > 0.35, +0.16 * np.floor((X - 0.35) / 0.30 + 1.0), 0.0)
    elif kind == 'pm_z_up15':
        Z = np.where(X > 0.35, -0.16 * np.floor((X - 0.35) / 0.30 + 1.0), 0.0) + 0.15
    elif kind == 'pm_z_dn15':
        Z = np.where(X > 0.35, -0.16 * np.floor((X - 0.35) / 0.30 + 1.0), 0.0) - 0.15
    elif kind in ('pm_yaw_p30', 'pm_yaw_m30'):
        ang = math.radians(30.0 if kind == 'pm_yaw_p30' else -30.0)
        Xr = X * math.cos(ang) - Y * math.sin(ang)
        Z = np.where(Xr > 0.35, -0.16 * np.floor((Xr - 0.35) / 0.30 + 1.0), 0.0)
    elif kind == 'pm_blank':
        Z = np.zeros_like(X)
        valid[:] = 0.0
    elif kind == 'pm_slot01_blank':
        Z = np.where(X > 0.35, -0.16 * np.floor((X - 0.35) / 0.30 + 1.0), 0.0)
    elif kind == 'pm_edge_step_drop':
        Z = np.where(X > 0.15, -0.20, 0.0)
    else:
        raise ValueError(kind)
    Z = np.clip(Z, -0.75, 0.75).astype(np.float32)
    one = np.stack([np.where(valid > 0, X, 0.0), np.where(valid > 0, Y, 0.0), np.where(valid > 0, Z, 0.0), valid], axis=0)
    pm = np.repeat(one[None], 4, axis=0)
    if kind == 'pm_slot01_blank':
        pm[:2] = 0.0
    return pm.astype(np.float32)


def foot_dx_from_q(fk: URDFFK, q: np.ndarray) -> np.ndarray:
    kin = fk.compute(q, np.zeros_like(q))
    pl, _ = fk.point(kin, 'left_ankle_roll_link', fk.sole_offsets['left'])
    pr, _ = fk.point(kin, 'right_ankle_roll_link', fk.sole_offsets['right'])
    return pl[:, 0] - pr[:, 0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--expected-sha', default='')
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    actual_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if args.expected_sha:
        assert actual_sha == args.expected_sha, (actual_sha, args.expected_sha)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    norm = json.loads(NORM.read_text())
    fields = norm['fields']
    ref_upper = np.asarray(json.loads(REF_JSON.read_text())['pose_rad'], dtype=np.float32)
    model, diff, _ = load_pointmap_cmdcfg_policy(args.checkpoint, NORM, device)
    model.eval()
    sampler = TwoPassPointMapCmdCFG(model, diff, 'off', 1.0).to(device).eval()

    a = np.load(INP)
    t = a['t']
    q = a['q'].astype(np.float32)
    dq = a['dq'].astype(np.float32)
    sent = a['sent'].astype(np.float32)
    tgt_real = a['target'].astype(np.float32)
    quat = a['quat'].astype(np.float32)
    gyro = a['gyro'].astype(np.float32)
    cmd = a['cmd'].astype(np.float32)
    N = len(t)

    qn = quat / np.clip(np.linalg.norm(quat, axis=1, keepdims=True), 1e-12, None)
    w, x, y, z = qn.T
    gravity = np.column_stack([2 * (w * y - x * z), -2 * (w * x + y * z), 2 * (x * x + y * y) - 1.0]).astype(np.float32)

    import xml.etree.ElementTree as ET
    root_xml = ET.parse(URDF).getroot()
    jnames = [j.attrib['name'] for j in root_xml.findall('joint') if j.attrib['type'] != 'fixed']
    assert len(jnames) == 29 and jnames[0] == 'left_hip_pitch_joint' and jnames[6] == 'right_hip_pitch_joint'
    fk = URDFFK(URDF, jnames)
    kin = fk.compute(q, dq)
    fl_p, fl_v = fk.point(kin, 'left_ankle_roll_link', fk.sole_offsets['left'])
    fr_p, fr_v = fk.point(kin, 'right_ankle_roll_link', fk.sole_offsets['right'])
    footpos = np.concatenate([fl_p, fr_p], axis=1).astype(np.float32)
    footvel = np.concatenate([fl_v, fr_v], axis=1).astype(np.float32)
    hands = np.concatenate([kin[0]['left_wrist_yaw_link'], kin[0]['right_wrist_yaw_link']], axis=1).astype(np.float32)
    state114 = np.concatenate([q, dq, gravity, np.zeros((N, 3), np.float32), gyro, sent, footpos, footvel, hands], axis=1)

    mean_s = np.asarray(fields['state']['mean'], np.float32)
    std_s = np.asarray(fields['state']['std'], np.float32)
    mean_c = np.asarray(fields['command']['mean'], np.float32)[:3]
    std_c = np.asarray(fields['command']['std'], np.float32)[:3]
    mean_a = np.asarray(fields['action']['mean'], np.float32)
    std_a = np.asarray(fields['action']['std'], np.float32)

    norm_m = (t >= 166.07) & (t <= 168.625)
    lock_m = (t >= 173.718) & (t <= 177.342)
    z_all = (state114 - mean_s) / std_s
    z_report = dict(
        normal_straight_abs_z_mean_leg_q=np.round(np.abs(z_all[norm_m, :12]).mean(axis=0), 2).tolist(),
        right_lock_abs_z_mean_leg_q=np.round(np.abs(z_all[lock_m, :12]).mean(axis=0), 2).tolist(),
        right_lock_max_abs_z_block=dict(
            q_leg=round(float(np.abs(z_all[lock_m, :12]).mean(axis=0).max()), 2),
            dq_leg=round(float(np.abs(z_all[lock_m, 29:41]).mean(axis=0).max()), 2),
            gravity=round(float(np.abs(z_all[lock_m, 58:61]).mean(axis=0).max()), 2),
            gyro=round(float(np.abs(z_all[lock_m, 64:67]).mean(axis=0).max()), 2),
            last_tgt_leg=round(float(np.abs(z_all[lock_m, 67:79]).mean(axis=0).max()), 2),
            footpos=round(float(np.abs(z_all[lock_m, 96:102]).mean(axis=0).max()), 2),
        ),
        right_lock_real_tgt_lead_med=round(float(np.median(foot_dx_from_q(fk, tgt_real[lock_m]))), 4),
        right_lock_real_meas_lead_med=round(float(np.median(foot_dx_from_q(fk, q[lock_m]))), 4),
        normal_real_tgt_lead_med=round(float(np.median(foot_dx_from_q(fk, tgt_real[norm_m]))), 4),
    )

    eval_idx = np.arange(10, N, 2)
    eval_t = t[eval_idx]
    e_lock = (eval_t >= 173.718) & (eval_t <= 177.342)
    e_norm = (eval_t >= 166.07) & (eval_t <= 168.625)
    B = len(eval_idx)
    upper_ref_10 = np.zeros((10, 15), dtype=np.float32)
    upper_ref_10[:, :14] = ref_upper
    upper_ref_10[:, 14] = 1.0

    def run_cond(st_arr: np.ndarray, pm_np: np.ndarray, ages_4) -> dict:
        s_h = np.stack([(st_arr[i - 9:i + 1] - mean_s) / std_s for i in eval_idx], axis=0)
        c_h = np.stack([(cmd[i - 9:i + 1] - mean_c) / std_c for i in eval_idx], axis=0)
        pm_b = np.broadcast_to(pm_np[None], (B, 4, 4, 54, 96)).copy()
        ag_b = np.broadcast_to(np.asarray(ages_4, np.float32)[None], (B, 4)).copy()
        ur_b = np.broadcast_to(upper_ref_10[None], (B, 10, 15)).copy()
        preds = []
        with torch.inference_mode():
            for i0 in range(0, B, 32):
                i1 = min(B, i0 + 32)
                obs = dict(
                    state=torch.as_tensor(s_h[i0:i1], device=device),
                    base_velocity_valid=torch.zeros((i1 - i0, 10), dtype=torch.bool, device=device),
                    command=torch.as_tensor(c_h[i0:i1], device=device),
                    upper_reference=torch.as_tensor(ur_b[i0:i1], device=device),
                    pointmap=torch.as_tensor(pm_b[i0:i1], device=device),
                    depth_age=torch.as_tensor(ag_b[i0:i1], device=device),
                )
                za = torch.zeros((i1 - i0, 20, 29), device=device)
                zs = torch.zeros((i1 - i0, 20, 204), device=device)
                act, _ = sampler.denoise(obs, za, zs)
                preds.append(act[:, 0].cpu().numpy() * std_a + mean_a)
        pred = np.concatenate(preds, axis=0)
        mae_lock = float(np.mean(np.abs(pred[e_lock, :12] - tgt_real[eval_idx[e_lock], :12])))
        mae_norm = float(np.mean(np.abs(pred[e_norm, :12] - tgt_real[eval_idx[e_norm], :12])))
        lead_lock = foot_dx_from_q(fk, pred[e_lock])
        lead_norm = foot_dx_from_q(fk, pred[e_norm])
        return dict(
            mae_lock_rad=round(mae_lock, 4),
            mae_norm_rad=round(mae_norm, 4),
            lock_pred_lead_med_m=round(float(np.median(lead_lock)), 4),
            lock_pred_R_ahead_frac=round(float((lead_lock < 0).mean()), 3),
            norm_pred_lead_med_m=round(float(np.median(lead_norm)), 4),
        )

    ages_nom = [1.0, 0.7, 0.35, 0.03]
    ages_stale = [1.5, 1.5, 0.4, 0.03]
    results = {}
    for pk in ('pm_flat', 'pm_stairs_down', 'pm_stairs_up', 'pm_blank', 'pm_slot01_blank', 'pm_z_up15', 'pm_z_dn15', 'pm_yaw_p30', 'pm_yaw_m30', 'pm_edge_step_drop'):
        ag = [1.5, 1.5, 1.5, 1.5] if pk == 'pm_blank' else (ages_stale if pk == 'pm_slot01_blank' else ages_nom)
        results[pk] = run_cond(state114, build_grid_pm(pk), ag)

    pm_dn = build_grid_pm('pm_stairs_down')
    swaps = {
        'swap_q_dq_leg': list(range(0, 12)) + list(range(29, 41)),
        'swap_gravity': list(range(58, 61)),
        'swap_gyro': list(range(64, 67)),
        'swap_last_tgt_leg': list(range(67, 79)),
        'swap_footpos_vel': list(range(96, 108)),
        'swap_q_dq_knees_only': [3, 9, 32, 38],
        'swap_q_dq_ankles_only': [4, 5, 10, 11, 33, 34, 39, 40],
        'swap_q_dq_hips_only': [0, 1, 2, 6, 7, 8, 29, 30, 31, 35, 36, 37],
    }
    norm_mean = state114[norm_m].mean(axis=0)
    swap_res = {}
    for sn, cols in swaps.items():
        st_sw = state114.copy()
        for c in cols:
            st_sw[lock_m, c] = norm_mean[c]
        swap_res[sn] = run_cond(st_sw, pm_dn, ages_nom)

    out = dict(checkpoint=str(args.checkpoint), ckpt_sha256=actual_sha, device=device, n_eval=B, z_report=z_report, pointmap_ablations=results, state_swaps=swap_res)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + '\n')
    print('OFFLINE_PROBE_OK', device, 'n_eval=', B)
    print('Z_REPORT:', json.dumps(z_report))
    print('=== POINTMAP ABLATIONS ===')
    for k, v in results.items():
        print('  %-18s maeL=%.4f maeN=%.4f leadL=%+.4f R_frac=%.3f' % (k, v['mae_lock_rad'], v['mae_norm_rad'], v['lock_pred_lead_med_m'], v['lock_pred_R_ahead_frac']))
    print('=== STATE SWAPS (pm_stairs_down, replace block w/ normal_straight mean on lock) ===')
    for k, v in swap_res.items():
        print('  %-22s maeL=%.4f leadL=%+.4f R_frac=%.3f' % (k, v['mae_lock_rad'], v['lock_pred_lead_med_m'], v['lock_pred_R_ahead_frac']))


if __name__ == '__main__':
    main()
