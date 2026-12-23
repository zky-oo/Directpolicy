"""Collect arm-locked waist-D455 stairs_up Teacher episodes under substep delay."""
import argparse
import sys
from pathlib import Path

import isaacgym  # must precede torch

from substep_delay import install_substep_delay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('seed', type=int)
    p.add_argument('--levels', default='4,5,6,7')
    p.add_argument('--seconds', type=float, default=13.0)
    p.add_argument('--vx', type=float, default=0.45)
    p.add_argument('--goal-distance', type=float, default=2.5)
    p.add_argument('--split', choices=('train', 'val'), required=True)
    p.add_argument('--static', type=float, default=1.1)
    p.add_argument('--dynamic', type=float, default=0.9)
    p.add_argument('--delay-substeps', type=int, choices=(3, 4, 5), required=True)
    p.add_argument('--push', action='store_true')
    args = p.parse_args()

    levels = [int(x) for x in args.levels.split(',')]
    if not 1 <= len(levels) <= 4:
        p.error('Specify between one and four stairs_up levels')
    if len(set(levels)) != len(levels):
        raise ValueError(f'Distinct levels required to prevent spawn collisions: {levels}')
    if not args.vx >= 0:
        p.error('--vx must be nonnegative')

    install_substep_delay(args.delay_substeps, audit_recording=True)
    import collect_waist_stairs_ref as base

    sys.argv = [
        str(base.__file__),
        str(args.root), str(args.output), str(args.seed),
        '--levels', args.levels,
        '--seconds', str(args.seconds),
        '--vx', str(args.vx),
        '--goal-distance', str(args.goal_distance),
        '--split', args.split,
        '--static', str(args.static),
        '--dynamic', str(args.dynamic),
    ] + (['--push'] if args.push else [])
    base.main()


if __name__ == '__main__':
    main()
