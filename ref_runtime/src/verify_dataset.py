"""Verify the frozen teacher corpus and its metadata without loading it into RAM."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


SOURCE_ROOT = Path('/home/zky/RPL_eval_20261024')
MANIFEST_HASH = '7b22dfed1695dce0e00d0b18339646fc1b36f00a3c309b678478cf48fb624e21'
NORMALIZER_HASH = 'd7d5078b5756902cba2c67b5fccb03e567196a6589ddaa841864147b5dc03489'


def digest(path):
    value = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest_path = root / 'metadata/dataset_manifest.json'
    normalizer_path = root / 'metadata/normalizer.json'
    if digest(manifest_path) != MANIFEST_HASH or digest(normalizer_path) != NORMALIZER_HASH:
        raise RuntimeError('Frozen metadata hash does not match')
    manifest = json.loads(manifest_path.read_text())
    episodes = manifest['episodes']
    if len(episodes) != 550 or len({e['episode_id'] for e in episodes}) != 550:
        raise RuntimeError('Expected 550 distinct episodes')
    data = (root / 'data').resolve()
    started = time.monotonic()
    size = 0
    errors = []
    for i, episode in enumerate(episodes, 1):
        relative = Path(episode['path']).relative_to(SOURCE_ROOT)
        path = (data / relative).resolve()
        if data not in path.parents:
            raise RuntimeError('Episode path escapes data directory')
        try:
            size += path.stat().st_size
            observed = digest(path)
            if observed != episode['sha256']:
                errors.append({'id': episode['episode_id'], 'error': 'sha256 mismatch'})
        except OSError as error:
            errors.append({'id': episode['episode_id'], 'error': str(error)})
        if i % 50 == 0:
            print('verified', i, '/', len(episodes), 'errors', len(errors), flush=True)
    receipt = {'episodes': len(episodes), 'bytes': size, 'errors': errors,
               'manifest_sha256': MANIFEST_HASH, 'normalizer_sha256': NORMALIZER_HASH,
               'elapsed_seconds': round(time.monotonic() - started, 2)}
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    if errors:
        return 1
    (root / 'metadata/integrity_verification.json').write_text(json.dumps(receipt, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
