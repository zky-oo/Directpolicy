"""Bounded, read-only stream of native D455 depth to stdout, or offline exact timestamp audit.

Does not start any service, subscribe to motion state, publish to IPC or write local files.
Only run --stream deliberately, with authorization, via a binary-safe pipe. A diagnostic
trace is not independent pose truth. Never use an incomplete trace as ground truth.
"""
import argparse
import hashlib
import math
from pathlib import Path
import struct
import sys
import time
import zlib

NATIVE = struct.Struct('<8sQHHffff')
ARCHIVE = struct.Struct('<8s32s')
BLOCK = struct.Struct('<QII')
NBYTES = NATIVE.size + 2 * 480 * 270
MAX_BYTES = 96 * (1 << 20)
MAX_FRAMES = 600


def validate(raw):
    if len(raw) != NBYTES:
        raise ValueError('invalid frame size')
    magic, stamp, w, h, fx, fy, cx, cy = NATIVE.unpack_from(raw)
    if (magic != b'G1DPDEP1' or (w,h) != (480,270) or stamp < 1 or
            not all(map(math.isfinite, (fx,fy,cx,cy))) or min(fx,fy)<=0):
        raise ValueError('invalid depth header')
    return stamp


def encode(raw, now):
    validate(raw)
    data = zlib.compress(raw, 1)
    return BLOCK.pack(now,len(data),zlib.crc32(data))+data


def stream(out, seconds, depth, camera):
    if not 0 < seconds <= 20 or out.isatty():
        raise ValueError('requires binary pipe and duration in (0,20] seconds')
    header=ARCHIVE.pack(b'R8TRACE1',hashlib.sha256(camera.read_bytes()).digest())
    out.write(header)
    size, prev, count = len(header), 0, 0
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline and count<MAX_FRAMES:
        with depth.open('rb') as inp:
            hdr=inp.read(NATIVE.size)
            stamp=NATIVE.unpack(hdr)[1]
            if stamp>prev:
                raw=hdr+inp.read(NBYTES+1)
        if stamp<=prev:
            time.sleep(.002)
            continue
        now=time.monotonic_ns()
        block=encode(raw,now)
        if size+len(block)+BLOCK.size>MAX_BYTES:
            break
        out.write(block)
        prev, size, count = stamp, size+len(block), count+1
    out.write(BLOCK.pack(count,0,0))
    out.flush()
    if not count:
        raise ValueError('no depth observed')
    print('depth frames',count,'bytes',size+BLOCK.size,file=sys.stderr)


def frames(inp):
    previous=0
    total=ARCHIVE.size
    for i in range(MAX_FRAMES+1):
        raw_header=inp.read(BLOCK.size)
        if len(raw_header)!=BLOCK.size:
            raise ValueError('truncated depth stream')
        receive, size, crc=BLOCK.unpack(raw_header)
        total+=BLOCK.size+size
        if size==0:
            if crc or receive!=i or i==0 or inp.read(1):
                raise ValueError('invalid footer')
            return
        if size>NBYTES+1024 or total>MAX_BYTES or i>=MAX_FRAMES:
            raise ValueError('oversized depth stream')
        data=inp.read(size)
        if len(data)!=size or zlib.crc32(data)!=crc:
            raise ValueError('corrupt packet')
        dec=zlib.decompressobj()
        raw=dec.decompress(data,NBYTES+1)
        if not dec.eof or dec.unused_data or dec.unconsumed_tail:
            raise ValueError('invalid compressed depth frame')
        stamp=validate(raw)
        if stamp<=previous:
            raise ValueError('nonmonotonic depth')
        previous=stamp
        yield stamp,receive,raw


def audit(inp, walk, camera):
    import numpy as np
    header=inp.read(ARCHIVE.size)
    if len(header)!=ARCHIVE.size:
        raise ValueError('missing header')
    magic,cal=ARCHIVE.unpack(header)
    if magic!=b'R8TRACE1' or cal!=hashlib.sha256(camera.read_bytes()).digest():
        raise ValueError('camera or trace mismatch')
    ts=np.array([(a,b) for a,b,_ in frames(inp)],dtype=np.int64)
    with np.load(walk,allow_pickle=False) as log:
        sel=log['vision_selected_ns'].astype(np.int64)
        source=log['source_ns'].astype(np.int64)
        token=int(log['session_ns'])
    if sel.ndim!=2 or sel.shape!=(len(source),4) or not len(source):
        raise ValueError('invalid vision log')
    if np.any(np.diff(sel,axis=1)<0) or np.any(sel[:,-1]>source):
        raise ValueError('unordered or future selected frames')
    exact=np.isin(sel,ts[:,0])
    if not exact[:,-1].any():
        raise ValueError('no exact overlap with this walk')
    return dict(session=token,frames=len(ts),queries=len(sel),
                all_slots_present=int(exact.all(axis=1).sum()),
                present_by_slot=exact.sum(axis=0).tolist(),
                read_age_ms_p50_p95_max=np.percentile((ts[:,1]-ts[:,0])*1e-6,[50,95,100]).round(3).tolist(),
                gaps_gt_50ms=int((np.diff(ts[:,0])>50_000_000).sum()))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    action=ap.add_mutually_exclusive_group(required=True)
    action.add_argument('--stream',type=float,metavar='SECONDS')
    action.add_argument('--check',type=Path)
    ap.add_argument('--walk',type=Path)
    ap.add_argument('--camera',type=Path,default=Path('staging_waist_d455/camera_waist_d455.json'))
    args=ap.parse_args()
    if args.stream is not None:
        stream(sys.stdout.buffer,args.stream,Path('/dev/shm/g1_native_depth/frame.bin'),args.camera)
    else:
        if not args.walk:
            ap.error('the offline audit requires --walk')
        import json
        with args.check.open('rb') as src:
            print(json.dumps(audit(src,args.walk,args.camera)))
