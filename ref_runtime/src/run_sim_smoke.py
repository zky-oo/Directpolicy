"""Inject a student action adapter into the unmodified RPL recorder for a smoke test."""
import argparse
from pathlib import Path
import sys


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError('Recorder does not match the frozen adapter: ' + before[:80])
    return source.replace(before, after)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--normalizer', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--terrain', default='stairs_up')
    parser.add_argument('--seconds', default='2')
    args = parser.parse_args()
    recorder = args.repo / 'teacher_recording_v2/record_episodes.py'
    source = recorder.read_text()
    marker = '    fk_max=0.\n    try:'
    injected = ('    from sim_adapter import StudentSmokeAdapter\n'
                '    student = StudentSmokeAdapter(' + repr(str(args.normalizer)) + ', '
                + repr(str(args.checkpoint)) + ')\n' + marker)
    source = replace_once(source, marker, injected)
    marker = '                action=torch.cat(actions,dim=1);raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales'
    injected = ('                teacher_action=torch.cat(actions,dim=1)\n'
                '                action=student.step(step,state114,velocity_valid,bank,when,defaults,scales,teacher_action)\n'
                '                raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales')
    source = replace_once(source, marker, injected)
    source = replace_once(source, '        receipts=[]\n',
                          "        student.finish(args.output,live,counts)\n        receipts=[]\n")
    sys.path.insert(0, str(recorder.parent))
    sys.argv = [str(recorder), '--repo', str(args.repo), '--output', str(args.output),
                '--terrain', args.terrain, '--num-envs', '1', '--levels', '0',
                '--seconds', args.seconds, '--seed', '20', '--smoke']
    namespace = {'__name__': '__main__', '__file__': str(recorder)}
    exec(compile(source, str(recorder), 'exec'), namespace)


if __name__ == '__main__':
    main()
