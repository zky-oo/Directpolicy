"""Isolated frozen-sim wrapper testing physical sag/slip perturbation & plan fusion (W_MOVE=0 vs 0.75)."""
from __future__ import annotations
from pathlib import Path
import sys

R5_SCRIPTS = Path('/data/g1_stairs_work/il_r5_20261215/scripts')
if str(R5_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R5_SCRIPTS))


def apply_payload_and_kp(sim, term, payload_mass: float, kp_scale: float, dx_com: float = 0.015) -> dict:
    from isaacgym import gymapi
    import numpy as np

    def vec(v):
        return (float(v.x), float(v.y), float(v.z))

    def inert(p):
        return np.asarray([vec(p.inertia.x), vec(p.inertia.y), vec(p.inertia.z)])

    if payload_mass > 0.0:
        delta = np.array([dx_com, 0.0, 0.0])
        torso = sim._body_list.index('torso_link')
        for eptr, actor in zip(sim.envs, sim.robot_handles):
            props = sim.gym.get_actor_rigid_body_properties(eptr, actor)
            body = props[torso]
            m_old = body.mass
            c_old = np.asarray(vec(body.com))
            I_old = inert(body)
            m_new = m_old + payload_mass
            c_new = c_old + delta
            I_new = I_old + m_old * m_new / payload_mass * (np.dot(delta, delta) * np.eye(3) - np.outer(delta, delta))
            ev = np.linalg.eigvalsh(I_new)
            assert np.all(np.isfinite(I_new)) and ev[0] > 0 and ev[0] + ev[1] >= ev[2], ev
            body.mass = m_new
            body.com = gymapi.Vec3(*c_new.tolist())
            mat = gymapi.Mat33()
            mat.x, mat.y, mat.z = (gymapi.Vec3(*r.tolist()) for r in I_new)
            body.inertia = mat
            sim.gym.set_actor_rigid_body_properties(eptr, actor, props, recomputeInertia=False)
    term._kp_scale.fill_(float(kp_scale))
    return dict(payload_mass=float(payload_mass), kp_scale=float(kp_scale), dx_com=float(dx_com))


def main() -> None:
    import isaacgym  # noqa: F401
    import torch
    from run_eval_r5 import build_r5_source

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    ns, source, src_path = build_r5_source()
    ns['_apply_payload_and_kp'] = apply_payload_and_kp

    a1 = "    ap.add_argument('--r5-cmd-schedule-mode', default='default', choices=('default', 'straight_vx055_yaw0', 'turn_vx055_yaw030'))\n"
    r1 = a1 + (
        "    ap.add_argument('--phys-payload-kg', type=float, default=0.0)\n"
        "    ap.add_argument('--phys-kp-scale', type=float, default=1.0)\n"
        "    ap.add_argument('--phys-friction', type=float, default=-1.0)\n"
        "    ap.add_argument('--phys-dx-com', type=float, default=0.015)\n"
        "    ap.add_argument('--phys-ankle-bias', type=float, default=0.0)\n"
        "    ap.add_argument('--phys-det-z0', type=int, default=1)\n"
    )
    assert source.count(a1) == 1, 'arg anchor missing'
    source = source.replace(a1, r1, 1)

    a2 = "    for eptr, actor in zip(sim.envs, sim.robot_handles):\n        props = sim.gym.get_actor_rigid_shape_properties(eptr, actor)\n        for prop in props:\n            prop.friction = float(args.static)\n        sim.gym.set_actor_rigid_shape_properties(eptr, actor, props)\n"
    r2 = (
        "    _fric_phys = float(args.phys_friction) if float(args.phys_friction) > 0.0 else float(args.static)\n"
        "    for eptr, actor in zip(sim.envs, sim.robot_handles):\n"
        "        props = sim.gym.get_actor_rigid_shape_properties(eptr, actor)\n"
        "        for prop in props:\n"
        "            prop.friction = _fric_phys\n"
        "        sim.gym.set_actor_rigid_shape_properties(eptr, actor, props)\n"
        "    if float(args.phys_payload_kg) > 0.0 or abs(float(args.phys_kp_scale) - 1.0) > 1e-6:\n"
        "        _apply_payload_and_kp(sim, term, float(args.phys_payload_kg), float(args.phys_kp_scale), float(args.phys_dx_com))\n"
    )
    assert source.count(a2) == 1, 'friction anchor missing'
    source = source.replace(a2, r2, 1)

    a3 = "        det_z0=True,\n"
    r3 = "        det_z0=bool(int(args.phys_det_z0)),\n"
    assert source.count(a3) == 1, 'det_z0 anchor missing'
    source = source.replace(a3, r3, 1)

    a4 = "                raw = defaults + np.clip(st_raw, -100, 100) * scales\n"
    r4 = a4 + (
        "                if abs(float(args.phys_ankle_bias)) > 1e-9:\n"
        "                    raw[:, [4, 10]] = raw[:, [4, 10]] + float(args.phys_ankle_bias)\n"
    )
    assert source.count(a4) == 1, 'ankle bias anchor missing'
    source = source.replace(a4, r4, 1)

    ns['__name__'] = '__main__'
    ns['__file__'] = src_path
    sys.argv = [src_path, *sys.argv[1:]]
    exec(compile(source, src_path, 'exec'), ns)


if __name__ == '__main__':
    main()
