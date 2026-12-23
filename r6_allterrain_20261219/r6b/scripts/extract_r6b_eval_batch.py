from __future__ import annotations
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, '/data/g1_stairs_work/ref_runtime/reference/teacher_recording_v2')
from recording_math import URDFFK, quaternion_matrix

URDF = Path('/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf')
CKPT_SHA = 'c3864af936e34981f21e0da624551958ca0269c3f748e39f183c8a21d78d395e'


def first(m: np.ndarray) -> int | None:
    return int(np.argmax(m)) if np.any(m) else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch-dir', type=Path, required=True)
    ap.add_argument('--expected-ckpt-sha', required=True)
    ap.add_argument('--expected-ckpt-path', required=True)
    ap.add_argument('--expected-delay-ticks', type=int, default=20)
    ap.add_argument('--delete-trace', action='store_true')
    args = ap.parse_args()
    bdir = args.batch_dir
    tp = bdir / 'trace.npz'
    rp = bdir / 'result.json'
    a = dict(np.load(tp, allow_pickle=True))
    res = json.loads(rp.read_text())
    ck = Path(str(a['checkpoint']))
    actual_sha = hashlib.sha256(ck.read_bytes()).hexdigest()
    assert str(ck.resolve()) == str(Path(args.expected_ckpt_path).resolve()), f'ckpt path mismatch: {ck} vs {args.expected_ckpt_path}'
    assert actual_sha == args.expected_ckpt_sha, f'ckpt sha mismatch: {actual_sha} vs {args.expected_ckpt_sha}'
    assert np.isclose(a['dt'], 0.02) and np.isclose(a['sim_dt'], 0.002)
    assert int(a['delay_ticks']) == int(args.expected_delay_ticks) and bool(a['onboard']) and not a['teacher_use'].any()
    assert np.allclose(a['torque_limits'][[1, 7]], 139.0) and np.allclose(a['torque_limits'][[3, 9]], 139.0)

    fk = URDFFK(URDF, a['joint_names'])
    T, N = a['live'].shape
    p = a['feet_world'] - a['origins'][None, :, None, :]
    ground = p[:, :, :, 2] - a['clearance']
    load = a['foot_force4'].reshape(T, N, 2, 2).sum(-1)
    root = a['root']
    R = quaternion_matrix(root[:, :, 3:7])
    g = a['gravity']
    roll_deg = np.degrees(np.arctan2(-g[:, :, 1], -g[:, :, 2]))
    tau = a['tau'].reshape(T, N, 10, 29)
    rows = []
    for row in res['rows']:
        e = int(row['env'])
        m = a['live'][:, e].astype(bool)
        n = int(m.sum())
        x, h = p[:, e, :, 0], ground[:, e]
        ix = (x < 1.18) & (x > 0.6) & m[:, None]
        lo_m = ix & (np.abs(h) < 0.015)
        hi_m = ix & (h < -0.035)
        lo = float(x[lo_m].max()) if lo_m.any() else None
        hi = float(x[hi_m].min()) if hi_m.any() else None
        xbody = root[:, e, 0] - a['origins'][e, 0]
        cross = first((xbody >= 0.95) & m)
        phase = ''
        weak = dict(gap10='', gap50='', gap100='')
        sup = {f'support_{d:+d}': '' for d in (-2, -1, 0, 1, 2)}
        if cross is not None:
            phase = ''.join(s for s, k in zip('LR', load[cross, e]) if k > 100) or '-'
            s0, s1 = max(0, cross - 5), min(T, cross + 6)
            near = load[s0:s1, e].max(axis=1)
            for th in (10, 50, 100):
                weak[f'gap{th}'] = int(np.sum(near <= th))
            for d in (-2, -1, 0, 1, 2):
                k = cross + d
                if 0 <= k < T:
                    sup[f'support_{d:+d}'] = round(float(load[k, e].max()), 3)
        mask = (load[:, e] > 100) & (h < -0.035) & m[:, None] & (p[:, e, :, 2] < -0.03)
        event = mask[:-1] & mask[1:]
        ft = first(event.any(1))
        foot = heel = toe = overhang = gnd_f = load_f = cerr = sim_w_first = ''
        if ft is not None:
            side = int(event[ft].argmax())
            name = ('left', 'right')[side]
            link = name + '_ankle_roll_link'
            k = fk.compute(a['q'][ft:ft + 1, e], a['dq'][ft:ft + 1, e])
            proj = lambda off: fk.point(k, link, np.array(off))[0][0] @ R[ft, e].T + root[ft, e, :3] - a['origins'][e]
            cerr = float(np.abs(proj(fk.sole_offsets[name]) - p[ft, e, side]).max())
            assert cerr < 1e-4, cerr
            heel = round(min(float(proj([-0.05, y, -0.03])[0]) for y in (-0.025, 0.025)), 5)
            toe = round(max(float(proj([0.12, y, -0.03])[0]) for y in (-0.03, 0.03)), 5)
            overhang = int(heel - 0.005 < 0.95)
            foot = 'LR'[side]
            gnd_f = round(float(h[ft, side]), 4)
            load_f = round(float(load[ft, e, side]), 2)
            # simultaneous inter-foot spacing along heading-left at first lower bearing
            xq, yq, zq, wq = root[ft, e, 3:7]
            yaw = np.arctan2(2 * (wq * zq + xq * yq), 1 - 2 * (yq * yq + zq * zq))
            ax = np.array([-np.sin(yaw), np.cos(yaw)])
            sim_w_first = round(float((p[ft, e, 0, :2] - p[ft, e, 1, :2]) @ ax), 4)
        lv = np.flatnonzero(m)
        r15 = first(np.abs(roll_deg[lv, e]) > 15.0)
        ktau = np.abs(tau[lv, e][:, :, [3, 9]]).reshape(-1, 2)
        kt95 = first((ktau >= 139.0 * 0.95).any(1))
        hr_max = float(np.abs(tau[lv, e][:, :, [1, 7]]).max())
        rows.append(dict(
            batch=bdir.name, seed=int(a['seed']), env=e, level=int(a['levels'][e]), col=int(a['columns'][e]),
            passed=int(row['passed']), survived=int(row['survived']), dx_m=row['dx_m'], n_live=n,
            lo=round(lo, 5) if lo is not None else '', hi=round(hi, 5) if hi is not None else '',
            entered_edge=int(cross is not None), cross=cross if cross is not None else '', phase=phase,
            reached_lower=int(ft is not None), first=ft if ft is not None else '', foot=foot,
            ground=gnd_f, heel=heel, toe=toe, ref_overhang=overhang, load_first=load_f,
            sim_w_first=sim_w_first, center_err=round(cerr, 6) if cerr != '' else '',
            first_roll15_s=round(int(lv[r15]) * 0.02, 3) if r15 is not None else '',
            first_knee_tau95_s=round((int(lv[0]) * 10 + kt95) * 0.002, 3) if kt95 is not None else '',
            knee_tau_max=round(float(ktau.max()), 2), hip_roll_tau_max=round(hr_max, 2),
            max_abs_roll=round(float(np.abs(roll_deg[lv, e]).max()), 2),
            **weak, **sup,
        ))
    with (bdir / 'episodes.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    knee_tau_peak_step = np.max(np.abs(tau[:, :, :, [3, 9]]), axis=2).astype(np.float32)
    cp = bdir / 'compact_arrays.npz'
    np.savez_compressed(
        cp,
        live=a['live'], root=a['root'], feet_world=a['feet_world'],
        clearance=a['clearance'], foot_force4=a['foot_force4'],
        command=a['command'], student_command=a['student_command'],
        gravity=a['gravity'], knee_tau_peak_step=knee_tau_peak_step,
        initial=a['initial'], origins=a['origins'], levels=a['levels'],
        columns=a['columns'], reset=a['reset'],
        seed=a['seed'], dt=a['dt'], sim_dt=a['sim_dt'], delay_ticks=a['delay_ticks'],
    )
    req_keys = (
        'live', 'root', 'feet_world', 'clearance', 'foot_force4',
        'command', 'student_command', 'gravity', 'knee_tau_peak_step',
        'initial', 'origins', 'levels', 'columns', 'reset',
    )
    with np.load(cp, allow_pickle=False) as chk:
        for k in req_keys:
            assert k in chk.files, f'missing key {k}'
        lv_chk = chk['live'].astype(bool)
        assert lv_chk.shape == (T, N)
        assert chk['command'].shape == (T, N, 5)
        assert chk['student_command'].shape == (T, N, 3)
        assert chk['gravity'].shape == (T, N, 3)
        assert chk['knee_tau_peak_step'].shape == (T, N, 2)
        for k in ('root', 'feet_world', 'clearance', 'foot_force4', 'command', 'student_command', 'gravity', 'knee_tau_peak_step'):
            assert np.isfinite(chk[k][lv_chk]).all(), f'non-finite in {k}'
    with (bdir / 'episodes.csv').open() as f:
        csv_n = sum(1 for _ in csv.DictReader(f))
    assert csv_n == N, f'csv rows {csv_n} != {N}'
    # Read-only body-heading-frame lead, yaw drift, and knee torque p95 summary
    xq, yq, zq, wq = root[:, :, 3], root[:, :, 4], root[:, :, 5], root[:, :, 6]
    yaw_rad = np.arctan2(2 * (wq * zq + xq * yq), 1 - 2 * (yq * yq + zq * zq))
    max_r_run = 0
    max_l_run = 0
    envs_ge15 = 0
    max_abs_yaw = 0.0
    all_ktau = []
    for e in range(N):
        lv_e = a['live'][:, e].astype(bool)
        if not lv_e.any():
            continue
        dyaw = np.degrees((yaw_rad[lv_e, e] - yaw_rad[np.flatnonzero(lv_e)[0], e] + np.pi) % (2 * np.pi) - np.pi)
        max_abs_yaw = max(max_abs_yaw, float(np.abs(dyaw).max()))
        all_ktau.append(knee_tau_peak_step[lv_e, e].reshape(-1))
        # body-heading forward axis (cos yaw, sin yaw)
        hx = np.cos(yaw_rad[:, e])
        hy = np.sin(yaw_rad[:, e])
        dLR = a['feet_world'][:, e, 1, :2] - a['feet_world'][:, e, 0, :2]  # R - L
        signed_lead = dLR[:, 0] * hx + dLR[:, 1] * hy
        r_run = l_run = mr = ml = 0
        for t_i in range(T):
            if lv_e[t_i] and signed_lead[t_i] > 0.05:
                r_run += 1; l_run = 0
            elif lv_e[t_i] and signed_lead[t_i] < -0.05:
                l_run += 1; r_run = 0
            else:
                r_run = 0; l_run = 0
            if r_run > mr: mr = r_run
            if l_run > ml: ml = l_run
        max_r_run = max(max_r_run, mr)
        max_l_run = max(max_l_run, ml)
        if max(mr, ml) >= 75:  # >= 1.5s
            envs_ge15 += 1
    knee_p95 = float(np.percentile(np.concatenate(all_ktau), 95)) if all_ktau else 0.0
    summary = dict(
        batch=bdir.name, seed=int(a['seed']), n_envs=N,
        passed=int(sum(r['passed'] for r in rows)),
        survived=int(sum(r['survived'] for r in rows)),
        entered_edge=int(sum(r['entered_edge'] for r in rows)),
        reached_lower=int(sum(r['reached_lower'] for r in rows)),
        max_r_lead_s=round(max_r_run * 0.02, 2),
        max_l_lead_s=round(max_l_run * 0.02, 2),
        envs_ge15s_lead=int(envs_ge15),
        max_abs_yaw_deg=round(max_abs_yaw, 2),
        knee_tau_p95_nm=round(knee_p95, 2),
        ckpt_path=str(ck.resolve()),
        ckpt_sha256=actual_sha, delay_ticks=int(a['delay_ticks']), onboard=bool(a['onboard']),
        readback_verified=True, trace_deleted=bool(args.delete_trace),
    )
    (bdir / 'summary.json').write_text(json.dumps(summary, indent=2) + chr(10))
    chk_sum = json.loads((bdir / 'summary.json').read_text())
    assert chk_sum['n_envs'] == N and chk_sum['readback_verified'] is True
    if args.delete_trace:
        tp.unlink()
    print('EXTRACT_OK', json.dumps(summary))


if __name__ == '__main__':
    main()
