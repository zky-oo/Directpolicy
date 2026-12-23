"""Collect arm-locked head-camera flat_clean Teacher episodes under 10-20ms substep delay."""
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
    p.add_argument('--split', choices=('train', 'val'), required=True)
    p.add_argument('--static', type=float, default=1.1)
    p.add_argument('--dynamic', type=float, default=0.9)
    p.add_argument('--delay-substeps', type=int, default=2)
    args = p.parse_args()

    install_substep_delay(args.delay_substeps)
    import collect_head_flat_clean as base

    sys.argv = [
        str(base.__file__),
        str(args.root), str(args.output), str(args.seed),
        '--split', args.split, '--static', str(args.static), '--dynamic', str(args.dynamic),
    ]
    base.main()


if __name__ == '__main__':
    main()
