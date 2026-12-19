"""R5 isolated deterministic evaluator wrapping eval_r2.py + eval_multiskill_dp.py without altering R2/R3/R4."""
from __future__ import annotations

from pathlib import Path
import sys

R5_SCRIPTS = Path(__file__).resolve().parent
R4_SCRIPTS = Path('/data/g1_stairs_work/il_r4_20261215/scripts')
R3_SCRIPTS = Path('/data/g1_stairs_work/il_r3_20261215/scripts')
R2_SCRIPTS = Path('/data/g1_stairs_work/il_r2_20261215/scripts')
for p in (
    '/data/g1_stairs_work/multiskill_20261206/scripts',
    '/data/g1_stairs_work/g1_waist_d455_20261201',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201',
    '/data/g1_stairs_work/ref_runtime/reference/teacher_screening',
    '/data/g1_stairs_work/ref_runtime/reference/teacher_recording_v2',
    '/data/g1_stairs_work/ref_runtime',
    '/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma',
    str(R2_SCRIPTS),
    str(R3_SCRIPTS),
    str(R4_SCRIPTS),
    str(R5_SCRIPTS),
):
    if p not in sys.path:
        sys.path.insert(0, p)


def build_r5_source() -> tuple[dict, str, str]:
    """Read eval_r2.py non-destructively, build transformed eval_multiskill_dp source, and apply R5 extensions."""
    eval_r2_text = (R2_SCRIPTS / 'eval_r2.py').read_text()
    anchor = "exec(compile(source, str(SOURCE), 'exec'))\n"
    if eval_r2_text.count(anchor) != 1:
        raise RuntimeError('Unexpected eval_r2.py exec anchor')
    ns: dict = {'__file__': str(R2_SCRIPTS / 'eval_r2.py')}
    exec(compile(eval_r2_text.replace(anchor, ''), str(R2_SCRIPTS / 'eval_r2.py'), 'exec'), ns)
    source: str = ns['source']
    src_path = str(ns['SOURCE'])

    def r5_replace_once(before: str, after: str) -> None:
        nonlocal source
        if source.count(before) != 1:
            raise RuntimeError(f'Expected exactly one R5 anchor: {before!r}')
        source = source.replace(before, after, 1)

    # 1. Support deterministic finite turning & matched-speed straight schedules
    r5_replace_once(
        "        schedule = build_obstacle_schedule(n, steps, dt, [args.vx], args.seed, stand_lead_s=0.6)\n",
        """        r5_sched_mode = getattr(args, 'r5_cmd_schedule_mode', 'default')
        if r5_sched_mode != 'default':
            from r5_core import build_r5_schedule
            schedule, _ = build_r5_schedule(r5_sched_mode, n, steps, dt)
        else:
            schedule = build_obstacle_schedule(n, steps, dt, [args.vx], args.seed, stand_lead_s=0.6)
""",
    )

    # 2. Support per-env return_after_map (int >= 20 or None for causal timeout) + record in trace.meta
    r5_replace_once(
        "    teacher_path = TEACHER_REF.parent / f'{effective_terrain}.pt'\n",
        """    return_after_map = {eid_r5: args.r2_return_after for eid_r5 in range(n)}
    if getattr(args, 'r5_return_after_map', None) is not None:
        raw_ra = json.loads(args.r5_return_after_map.read_text())
        for k_ra, v_ra in raw_ra.items():
            ei_ra = int(k_ra)
            if v_ra is not None and (not isinstance(v_ra, int) or int(v_ra) < 20):
                raise ValueError(f'Invalid R5 return_after for env={ei_ra}: {v_ra!r}')
            return_after_map[ei_ra] = None if v_ra is None else int(v_ra)
    teacher_path = TEACHER_REF.parent / f'{effective_terrain}.pt'
""",
    )
    r5_replace_once(
        "                      mode=args.r2_mode, onboard=args.r2_onboard, return_after=args.r2_return_after or -1,\n",
        """                      mode=args.r2_mode, onboard=args.r2_onboard, return_after=args.r2_return_after or -1,
                      return_after_map_json=json.dumps({str(k): v for k, v in return_after_map.items()}, sort_keys=True),
                      cmd_schedule_mode=str(getattr(args, 'r5_cmd_schedule_mode', 'default')),
""",
    )
    r5_replace_once(
        """                teacher_use = (step >= switch) & was_live
                if args.r2_return_after is not None:
                    teacher_use &= (step - switch) < args.r2_return_after
""",
        """                teacher_use = (step >= switch) & was_live
                for eid_r5 in range(n):
                    ra_r5 = return_after_map.get(eid_r5)
                    if ra_r5 is not None:
                        teacher_use[eid_r5] &= (step - switch[eid_r5]) < int(ra_r5)
""",
    )
    r5_replace_once(
        "    ap.add_argument('--r2-compact-hook', action='store_true')\n",
        """    ap.add_argument('--r2-compact-hook', action='store_true')
    ap.add_argument('--r5-return-after-map', type=Path)
    ap.add_argument('--r5-cmd-schedule-mode', default='default', choices=('default', 'straight_vx055_yaw0', 'turn_vx055_yaw030'))
""",
    )
    return ns, source, src_path


def main() -> None:
    if '--cpu-only' not in sys.argv:
        try:
            import isaacgym  # noqa: F401
        except Exception:
            pass
        import torch

        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

    ns, source, src_path = build_r5_source()
    ns['__name__'] = '__main__'
    ns['__file__'] = src_path
    sys.argv = [src_path, *sys.argv[1:]]
    exec(compile(source, src_path, 'exec'), ns)


if __name__ == '__main__':
    main()
