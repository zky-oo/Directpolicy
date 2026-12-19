"""Stage A (Path 3A): Zero-training feedforward gravity-sag compensator wrapper around frozen R5."""
from __future__ import annotations
from pathlib import Path
import sys

R5_SCRIPTS = Path('/data/g1_stairs_work/il_r5_20261215/scripts')
SYSID_SCRIPTS = Path('/data/g1_stairs_work/sim2real_dr_20261215/r5_sysid_20261219/scripts')
for p in (R5_SCRIPTS, SYSID_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def main() -> None:
    import isaacgym  # noqa: F401
    import torch
    from run_eval_r5 import build_r5_source
    from r5_phys_ab_wrap import apply_payload_and_kp

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    ns, source, src_path = build_r5_source()
    ns['_apply_payload_and_kp'] = apply_payload_and_kp

    a1 = "    ap.add_argument('--r5-cmd-schedule-mode', default='default', choices=('default', 'straight_vx055_yaw0', 'turn_vx055_yaw030'))\n"
    r1 = a1 + (
        "    ap.add_argument('--phys-payload-kg', type=float, default=0.0)\n"
        "    ap.add_argument('--phys-kp-scale', type=float, default=1.0)\n"
        "    ap.add_argument('--phys-dx-com', type=float, default=0.015)\n"
        "    ap.add_argument('--ff-ck', type=float, default=0.0)\n"
        "    ap.add_argument('--ff-ch', type=float, default=0.0)\n"
        "    ap.add_argument('--ff-q0', type=float, default=0.85)\n"
        "    ap.add_argument('--ff-max-rad', type=float, default=0.12)\n"
    )
    assert source.count(a1) == 1, 'arg anchor missing'
    source = source.replace(a1, r1, 1)

    a2 = "    for eptr, actor in zip(sim.envs, sim.robot_handles):\n        props = sim.gym.get_actor_rigid_shape_properties(eptr, actor)\n        for prop in props:\n            prop.friction = float(args.static)\n        sim.gym.set_actor_rigid_shape_properties(eptr, actor, props)\n"
    r2 = a2 + (
        "    if float(args.phys_payload_kg) > 0.0 or abs(float(args.phys_kp_scale) - 1.0) > 1e-6:\n"
        "        _apply_payload_and_kp(sim, term, float(args.phys_payload_kg), float(args.phys_kp_scale), float(args.phys_dx_com))\n"
    )
    assert source.count(a2) == 1, 'phys anchor missing'
    source = source.replace(a2, r2, 1)

    # Inject adaptive knee-extension + hip-pitch sag feedforward BEFORE onboard rate-limit/clamp
    a3 = "                target = stand[None, :] + alpha * (raw - stand[None, :])\n"
    r3 = a3 + (
        "                if float(args.ff_ck) > 0.0 or float(args.ff_ch) > 0.0:\n"
        "                    _excess_k = np.clip(q[:, [3, 9]] - float(args.ff_q0), 0.0, None)\n"
        "                    _dq_k = -np.clip(float(args.ff_ck) * _excess_k, 0.0, float(args.ff_max_rad)) * alpha\n"
        "                    _dq_h = np.clip(float(args.ff_ch) * _excess_k, 0.0, float(args.ff_max_rad)) * alpha\n"
        "                    target[:, [3, 9]] = target[:, [3, 9]] + _dq_k\n"
        "                    target[:, [0, 6]] = target[:, [0, 6]] + _dq_h\n"
    )
    assert source.count(a3) == 1, 'target anchor missing'
    source = source.replace(a3, r3, 1)

    ns['__name__'] = '__main__'
    ns['__file__'] = src_path
    sys.argv = [src_path, *sys.argv[1:]]
    exec(compile(source, src_path, 'exec'), ns)


if __name__ == '__main__':
    main()
