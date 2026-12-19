"""Build a lossless HDF5 training view from the verified archive members."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import deque
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tarfile

import h5py
import numpy as np

FIELDS = frozenset("""
state command action action_raw depth depth_valid depth_time depth_available_time
depth_selected_indices depth_selected_age time base_lin_vel_valid base_lin_vel
root_pos root_rot body_pos body_lin_vel root_ang_vel foot_sole_rot foot_contact
valid train_window_valid
""".split())
GIB = 2**30
ROOT = Path('/var/tmp/g1_multiterrain_train_20261119')
APP = Path('/home/zky/RPL_eval_20261024/student_train_g1_20261119')
STORES = ((APP/'cache', 5*GIB), (ROOT/'cache', int(11.5*GIB)))


def cache_paths(digest):
    return [directory/f'{digest}.h5' for directory, _ in STORES]


def pack(data, destination, digest, verify_arrays=False):
    destination = Path(destination)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Source H5 SHA mismatch: {destination.name}')
    pending = destination.with_suffix('.partial')
    try:
        with h5py.File(io.BytesIO(data), 'r') as source, h5py.File(pending, 'x') as output:
            for key, value in source.attrs.items():
                output.attrs[key] = value
            output.attrs['training_source_sha256'] = digest
            for field in sorted(FIELDS):
                value = source[field][:]
                options = {}
                if field in ('depth', 'depth_valid'):
                    options['chunks'] = (8, *value.shape[1:])
                elif value.ndim > 1:
                    options['chunks'] = (min(len(value), 32), *value.shape[1:])
                output.create_dataset(field, data=value, compression='gzip', compression_opts=3,
                                      shuffle=True, **options)
        if verify_arrays:
            with h5py.File(io.BytesIO(data), 'r') as source, h5py.File(pending, 'r') as view:
                for field in FIELDS:
                    np.testing.assert_array_equal(source[field][:], view[field][:])
        pending.replace(destination)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise
    return destination.stat().st_size


def available_destination(digest, outstanding):
    for (directory, reserve), path in zip(STORES, cache_paths(digest)):
        # Leave room for other shard writers' in-flight bounded batches.
        if shutil.disk_usage(directory).free > reserve + outstanding + 192*2**20:
            return path
    raise RuntimeError('Insufficient space for even one recording with the configured disk reserves')


def prepare_archive(index, archive, workers):
    expected = {r['storage']['member']: r for r in index['episodes']
                if r['storage'].get('archive') == archive}
    if not expected:
        raise ValueError(f'Unrecognized archive: {archive}')
    for directory, _ in STORES:
        directory.mkdir(parents=True, exist_ok=True)
    queued = deque()
    total = 0
    new = 0
    # A retried transfer may omit members that were already committed.
    for name, row in list(expected.items()):
        for candidate in cache_paths(row['sha256']):
            if candidate.is_file():
                with h5py.File(candidate,'r') as view:
                    if view.attrs['training_source_sha256'] != row['sha256']:
                        raise ValueError(f'Invalid prior cache entry: {candidate}')
                total += candidate.stat().st_size
                expected.pop(name)
                break
    with ProcessPoolExecutor(max_workers=workers) as pool:
        with tarfile.open(fileobj=sys.stdin.buffer, mode='r|', bufsize=256*1024) as stream:
            for member in stream:
                if member.name not in expected:
                    continue
                row = expected.pop(member.name)
                if not member.isfile() or member.size != row['bytes']:
                    raise ValueError(f'Bad archive member: {member.name}')
                digest = row['sha256']
                data = stream.extractfile(member).read()
                path = available_destination(digest, len(queued)*16*2**20)
                queued.append(pool.submit(pack, data, path, digest, new == 0))
                new += 1
                if len(queued) >= workers*2:
                    total += queued.popleft().result()
        while queued:
            total += queued.popleft().result()
    if expected:
        raise ValueError(f'Missing {len(expected)} indexed members in {archive}')
    print(json.dumps(dict(archive=archive, new=new, packed_bytes=total), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    prepare_archive(json.loads(args.index.read_text()), args.archive, args.workers)
