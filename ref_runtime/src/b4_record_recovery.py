"""Run the pinned native handoff recorder with the B4 collection contract."""
import argparse
from pathlib import Path
import sys

from b4_protocol import RECORDER, digest
from evaluate_student import replace_once

BASE_RECORDER_SHA256 = '84731685911dd8497f4e539e71309c115fecf284ee3048a7979dd2e5dfe5a371'


def recorder_source():
    if digest(RECORDER) != BASE_RECORDER_SHA256:
        raise ValueError('Native handoff recorder source changed')
    source = RECORDER.read_text()
    return replace_once(
        source, "                student_checkpoint=str(args.student_checkpoint),",
        "                student_checkpoint=str(args.student_checkpoint),\n"
        "                student_checkpoint_sha256=verified_student_sha256,\n"
        "                b4_recovery_overlay_sha256=recovery_overlay_sha256,")


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--student-checkpoint', type=Path, required=True)
    parser.add_argument('--student-sha256', required=True)
    known, remaining = parser.parse_known_args()
    expected = digest(known.student_checkpoint)
    if expected != known.student_sha256:
        raise ValueError('Student checkpoint differs from its pinned hash')
    args = argparse.ArgumentParser(add_help=False)
    args.add_argument('--split', required=True, choices=['train'])
    args.add_argument('--terrain', required=True, choices=['stairs_down'])
    args.add_argument('--levels', required=True, choices=['6'])
    args.add_argument('--seconds', required=True, type=float, choices=[20.])
    args.add_argument('--goal-distance', required=True, type=float, choices=[6.])
    args.parse_known_args(remaining)
    sys.argv = [str(RECORDER), '--student-checkpoint', str(known.student_checkpoint.resolve()), *remaining]
    sys.path.insert(0, str(RECORDER.parent))
    exec(compile(recorder_source(), str(RECORDER), 'exec'),
         {'__name__': '__main__', '__file__': str(RECORDER), 'verified_student_sha256': expected,
          'recovery_overlay_sha256': digest(__file__)})


if __name__ == '__main__':
    main()
