"""Recover small causal upper-body reference arrays from indexed originals."""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import tarfile

import h5py
import numpy as np


FIELD = 'ref_upper_dof'


def extract(index, archives, destination):
    groups = defaultdict(dict)
    for row in index['episodes']:
        storage = row['storage']
        if storage['store'] != 'training_host':
            groups[storage['archive']][storage['member']] = row
    counts = Counter()
    pending = destination.with_suffix('.partial')
    if destination.exists():
        raise FileExistsError(destination)
    with h5py.File(pending, 'w') as output:
        output.attrs['index_sha256'] = hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()
        for name, expected in sorted(groups.items()):
            source = archives / name
            if not source.is_file():
                counts['unavailable'] += len(expected)
                continue
            with tarfile.open(source, 'r:') as archive:
                for member, row in expected.items():
                    member_info = archive.getmember(member)
                    if not member_info.isfile() or member_info.size != row['bytes']:
                        raise ValueError(f'Archive member size changed: {member}')
                    with archive.extractfile(member_info) as stream:
                        data = stream.read()
                    digest = hashlib.sha256(data).hexdigest()
                    if digest != row['sha256']:
                        raise ValueError(f'Archive member SHA changed: {member}')
                    with h5py.File(io.BytesIO(data), 'r') as original:
                        if FIELD not in original:
                            counts['not_recorded'] += 1
                            continue
                        ref = original[FIELD][:].astype(np.float32)
                        if ref.shape != (len(original['state']), 14) or not np.isfinite(ref).all():
                            raise ValueError(f'Invalid upper-body reference: {member}')
                    output.create_dataset(digest, data=ref, compression='gzip', shuffle=True)
                    counts['restored'] += 1
            print(json.dumps(dict(archive=name, **counts), ensure_ascii=False), flush=True)
        output.attrs['counts'] = json.dumps(counts)
    pending.replace(destination)
    print(json.dumps(counts), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', type=Path)
    parser.add_argument('archives', type=Path)
    parser.add_argument('destination', type=Path)
    opts = parser.parse_args()
    extract(json.loads(opts.index.read_text()), opts.archives, opts.destination)
