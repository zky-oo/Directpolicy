"""D455 geometry and clean collection depth for the waist calibration."""
import hashlib
import json
from pathlib import Path
import sys

import isaacgym  # before torch
import numpy as np
import torch
import torch.nn.functional as F

CAMERA_JSON = Path(__file__).with_name('camera_waist_d455.json')
_camera_bytes = CAMERA_JSON.read_bytes()
CAMERA_POSE_SHA = hashlib.sha256(_camera_bytes).hexdigest()
CAMERA = json.loads(_camera_bytes)
INTRINSICS = CAMERA['native_intrinsics_480x270_flipped']
HFOV = CAMERA['expected_horizontal_fov_deg']
FOCAL_101 = 0.5 * 240.0 / np.tan(np.deg2rad(HFOV) * 0.5)
_yy, _xx = np.mgrid[0:135, 0:240].astype(np.float32)
_dx = INTRINSICS['cx'] + (_xx - 120.0) * (INTRINSICS['fx'] / FOCAL_101)
_dy = INTRINSICS['cy'] + (_yy - 67.5) * (INTRINSICS['fy'] / FOCAL_101)
D455_IN_BOUNDS = (_dx >= 0.) & (_dx < 480.) & (_dy >= 0.) & (_dy < 270.)
D455_FOV_54x96 = (
    F.interpolate(torch.from_numpy(D455_IN_BOUNDS).float()[None, None],
                  size=(54, 96), mode='area')[0, 0].numpy() >= .5
)


def mask_d455(raw_depth, baseline_m=0.095):
    """Apply the flipped native footprint and right-edge disparity to axial metres."""
    depth = np.asarray(raw_depth)
    if depth.ndim != 3 or depth.shape[1:] != (135, 240):
        raise ValueError('raw_depth must have shape (N, 135, 240)')
    baseline = np.asarray(baseline_m, dtype=np.float32)
    if baseline.ndim == 1 and baseline.shape == (depth.shape[0],):
        baseline = baseline[:, None, None]
    elif baseline.ndim != 0:
        raise ValueError('baseline_m must be scalar or have shape (N,)')
    if not np.all(np.isfinite(baseline) & (baseline >= 0.)):
        raise ValueError('baseline_m must be finite and nonnegative')
    blind_edge = 480. - baseline * INTRINSICS['fx'] / np.maximum(depth, .1)
    blind = (depth > .1) & (_dx >= blind_edge)
    return np.where(D455_IN_BOUNDS & ~blind, depth, 0.)


def patch_d455_depth_bank():
    """Install clean resampling and stateless fill with D455 noise levels."""
    sensors = '/var/tmp/g1_reference_continuity_20261121/reference/teacher_recording_v2'
    if sensors not in sys.path:
        sys.path.insert(0, sensors)
    from recording_sensors import DepthBank
    from waist_clean_depth_bank import patch_clean_depth_bank

    if getattr(DepthBank, '_d455_patched', False):
        return DepthBank
    native_init = DepthBank.__init__
    patch_clean_depth_bank()

    def d455_init(self, count, seed, rectangular_occlusion=False, *, augment=True):
        native_init(self, count, seed, rectangular_occlusion=False)
        self._noise_scale = self.rng.uniform(.002, .006, count).astype(np.float32)
        self._drop_prob = self.rng.uniform(.005, .015, count).astype(np.float32)
        if not augment:
            self._noise_scale.fill(0.)
            self._drop_prob.fill(0.)

    DepthBank.__init__ = d455_init
    DepthBank._d455_patched = True
    return DepthBank
