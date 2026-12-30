"""Python binding for the exact same C++ filter as the G1 read-only observer."""
from pathlib import Path
from functools import lru_cache
import ctypes as C
import os
import numpy as np

REPORT = ('code rank points edges matches edge_matches cells lag rms nis dp dtheta '
          'dv dba dbg dbl support_x support_y support_z').split()
STATE = 'x y z qw qx qy qz vx vy vz bax bay baz bgx bgy bgz blx bly blz legs zupts updates resets time epoch'.split()
SAMPLE_SIZE = 43  # monotonic s, wxyz, gyro, accel, 15q, 15dq, 2 optional knee torques


def calibration(k, config):
    k = np.asarray(k)
    if k.shape == (3, 3):
        k = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    out = np.r_[k, config['xyz_m'], np.deg2rad(config['rpy_deg'])].astype('d')
    if out.shape != (10,) or not np.all(np.isfinite(out)):
        raise ValueError('invalid calibration')
    return out


@lru_cache(None)
def library(path):
    lib = C.CDLL(str(path))
    vec = np.ctypeslib.ndpointer(np.float64, 1, flags='C_CONTIGUOUS,ALIGNED')
    raw = np.ctypeslib.ndpointer(np.uint16, 2, flags='C_CONTIGUOUS,ALIGNED')
    p, d, i = C.c_void_p, C.c_double, C.c_int
    for name, result, args in (
        ('abi', i, []), ('create', p, [i]), ('destroy', None, [p]),
        ('push', i, [p, vec]), ('depth', i, [p, d, d, vec, i, i, raw]),
        ('step', i, [p, d]), ('lookup', i, [p, d, vec]), ('state', i, [p, d, vec]),
        ('report', None, [p, vec]), ('min_eig', d, [p])):
        attr = getattr(lib, 'r8_' + name)
        attr.restype, attr.argtypes = result, args
    if lib.r8_abi() != 1:
        raise ValueError('library ABI mismatch')
    return lib


class Stream:
    def __init__(self, mode=2, path=None):
        self.ptr = None
        path = path or os.environ.get('R8_LIB', Path(__file__).resolve().parent / 'build/libr8fusion.so')
        self.lib = library(path)
        self.ptr = self.lib.r8_create(mode)
        if not self.ptr:
            raise ValueError('invalid sensor mode')

    @property
    def handle(self):
        if not self.ptr:
            raise RuntimeError('closed stream')
        return self.ptr

    def close(self):
        if self.ptr:
            self.lib.r8_destroy(self.ptr)
            self.ptr = None

    __del__ = close

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()

    def push(self, sample):
        vec = np.ascontiguousarray(sample, dtype='d')
        if vec.shape != (SAMPLE_SIZE,):
            raise ValueError('bad sample width')
        return self.lib.r8_push(self.handle, vec)

    def depth(self, stamp, arrival, k, pixels):
        k = np.ascontiguousarray(k, dtype='d')
        pixels = np.ascontiguousarray(pixels)
        if k.shape != (10,) or pixels.ndim != 2 or pixels.dtype != np.uint16:
            raise ValueError('expected intrinsics/extrinsics and uint16 millimeters')
        h, w = pixels.shape
        return self.lib.r8_depth(self.handle, stamp, arrival, k, w, h, pixels)

    def step(self, stamp):
        return self.lib.r8_step(self.handle, stamp)

    def state(self, stamp):
        z = np.empty(len(STATE))
        return z if self.lib.r8_state(self.handle, stamp, z) else None

    def lookup(self, stamp):
        z = np.empty(7)
        return z if self.lib.r8_lookup(self.handle, stamp, z) else None

    def report(self):
        z = np.empty(len(REPORT))
        self.lib.r8_report(self.handle, z)
        return dict(zip(REPORT, z))

    def mineig(self):
        return self.lib.r8_min_eig(self.handle)
