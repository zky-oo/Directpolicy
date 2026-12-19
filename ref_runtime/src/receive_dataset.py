"""Resume and hash-check a private Tailscale transfer, one corpus file at a time."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


SOURCE_ROOT = Path('/home/zky/RPL_eval_20261024')


def hash_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--tailscale', required=True)
    p.add_argument('--socket', required=True)
    p.add_argument('--host', required=True)
    p.add_argument('--port', required=True)
    p.add_argument('--token', required=True)
    args = p.parse_args()
    root = args.root.resolve()
    data = (root / 'data').resolve()
    manifest = json.loads((root / 'metadata/dataset_manifest.json').read_text())
    episodes = manifest['episodes']
    if len(episodes) != 550:
        raise ValueError('Expected 550 episodes')
    started = time.monotonic()
    with subprocess.Popen([args.tailscale, '--socket=' + args.socket, 'nc', args.host, args.port],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as connection:
        connection.stdin.write((args.token + '\n').encode('ascii'))
        connection.stdin.flush()
        for index, episode in enumerate(episodes):
            relative = Path(episode['path']).relative_to(SOURCE_ROOT)
            path = (data / relative).resolve()
            if data not in path.parents:
                raise ValueError('Episode path escapes data directory')
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and hash_file(path).hexdigest() == episode['sha256']:
                continue
            partial = path.with_suffix(path.suffix + '.partial')
            offset = partial.stat().st_size if partial.exists() else 0
            connection.stdin.write(('%d %d\n' % (index, offset)).encode('ascii'))
            connection.stdin.flush()
            response = connection.stdout.readline(128).decode('ascii').strip().split()
            if len(response) != 2 or response[0] != 'OK':
                raise RuntimeError('Transfer interrupted: ' + repr(response))
            size = int(response[1])
            if offset > size:
                raise RuntimeError('Partial file larger than source')
            digest = hash_file(partial) if offset else hashlib.sha256()
            with partial.open('ab') as target:
                remaining = size - offset
                while remaining:
                    block = connection.stdout.read(min(1024 * 1024, remaining))
                    if not block:
                        raise RuntimeError('Transfer interrupted within ' + str(relative))
                    target.write(block)
                    digest.update(block)
                    remaining -= len(block)
            if digest.hexdigest() != episode['sha256']:
                raise RuntimeError('Hash mismatch in partial file: ' + str(partial))
            os.replace(partial, path)
            if (index + 1) % 25 == 0:
                print(json.dumps({'files': index + 1, 'total': len(episodes),
                                  'elapsed_s': round(time.monotonic() - started, 1)}), flush=True)
        connection.stdin.write(b'done\n')
        connection.stdin.flush()
        connection.stdin.close()
        if connection.wait() != 0:
            raise RuntimeError('Tailscale transfer command failed')
    print(json.dumps({'event': 'complete', 'files': len(episodes),
                      'elapsed_s': round(time.monotonic() - started, 1)}), flush=True)


if __name__ == '__main__':
    main()
