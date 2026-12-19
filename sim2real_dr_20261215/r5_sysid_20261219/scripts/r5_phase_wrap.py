from __future__ import annotations
import math
from pathlib import Path
import sys

R5_SCRIPTS = Path('/data/g1_stairs_work/il_r5_20261215/scripts')
if str(R5_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R5_SCRIPTS))

from run_eval_r5 import build_r5_source


def main() -> None:
    import isaacgym  # noqa: F401
    import torch

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    ns, source, src_path = build_r5_source()

    a1 = "    ap.add_argument('--r5-cmd-schedule-mode', default='default', choices=('default', 'straight_vx055_yaw0', 'turn_vx055_yaw030'))\n"
    r1 = a1 + "    ap.add_argument('--init-dx0', type=float, default=0.0)\n    ap.add_argument('--init-yaw-deg', type=float, default=0.0)\n"
    assert source.count(a1) == 1, 'arg anchor missing'
    source = source.replace(a1, r1, 1)

    a2 = "    sim.robot_root_states[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=sim.robot_root_states.dtype, device=sim.robot_root_states.device)\n"
    r2 = (
        "    _dx0 = float(getattr(args, 'init_dx0', 0.0))\n"
        "    _hy = 0.5 * math.radians(float(getattr(args, 'init_yaw_deg', 0.0)))\n"
        "    if _dx0 != 0.0:\n"
        "        sim.robot_root_states[:, 0] = sim.robot_root_states[:, 0] + _dx0\n"
        "    sim.robot_root_states[:, 3:7] = torch.tensor([0.0, 0.0, math.sin(_hy), math.cos(_hy)], dtype=sim.robot_root_states.dtype, device=sim.robot_root_states.device)\n"
    )
    assert source.count(a2) == 1, 'root_states anchor missing'
    source = source.replace(a2, r2, 1)

    ns['__name__'] = '__main__'
    ns['__file__'] = src_path
    sys.argv = [src_path, *sys.argv[1:]]
    exec(compile(source, src_path, 'exec'), ns)


if __name__ == '__main__':
    main()
