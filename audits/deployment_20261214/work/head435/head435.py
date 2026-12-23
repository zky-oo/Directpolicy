"""Standalone D435i head camera adapter for rotated frame.bin / ROS depth streams.

Isolated offline/verification tool only — does not touch live robot services,
waist D455 configs, or walking control. Head extrinsics from contract.json
remain nominal (standing floor fit / physical calibration pending).
"""
from __future__ import annotations

import argparse
from collections import deque
from functools import lru_cache
import json
import math
from pathlib import Path
import struct
import time
from typing import Any

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "camera_head_d435i.json"

LOCAL_DEPTH = struct.Struct("<8sQHHffff")
LOCAL_DEPTH_MAGIC = b"G1DPDEP1"
NATIVE_WIDTH = 480
NATIVE_HEIGHT = 270
REMAP_WIDTH = 240
REMAP_HEIGHT = 135
MODEL_WIDTH = 96
MODEL_HEIGHT = 54

MIN_DEPTH_M = 0.10
MAX_DEPTH_M = 2.00
POINTMAP_MAX_DEPTH_M = 2.20
TORSO_OFFSET = (-0.0039635, 0.0, 0.044)


def load_head_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load and strictly validate head D435i JSON configuration (fail-closed)."""
    cfg_path = Path(path)
    cfg = json.loads(cfg_path.read_text())
    if cfg.get("mount_location") != "head" or cfg.get("body_link") != "torso_link":
        raise ValueError("Head config requires mount_location='head' and body_link='torso_link'")
    for key in ("xyz_m", "rpy_deg"):
        vec = cfg.get(key)
        if not isinstance(vec, list) or len(vec) != 3 or not all(math.isfinite(float(x)) for x in vec):
            raise ValueError(f"Invalid extrinsics vector {key}")

    flipped = cfg["native_intrinsics_480x270_flipped"]
    upright = cfg["native_intrinsics_480x270_upright"]
    for block_name, blk in (("flipped", flipped), ("upright", upright)):
        if (blk.get("width"), blk.get("height")) != (NATIVE_WIDTH, NATIVE_HEIGHT):
            raise ValueError(f"{block_name} intrinsics require 480x270")
        for kname in ("fx", "fy", "cx", "cy"):
            val = float(blk[kname])
            if not math.isfinite(val) or (kname in ("fx", "fy") and val <= 0.0):
                raise ValueError(f"Invalid {block_name}.{kname}={val}")

    exp_up = unrotate_k_180(
        (flipped["fx"], flipped["fy"], flipped["cx"], flipped["cy"]),
        NATIVE_WIDTH,
        NATIVE_HEIGHT,
    )
    act_up = (float(upright["fx"]), float(upright["fy"]), float(upright["cx"]), float(upright["cy"]))
    if not np.allclose(exp_up, act_up, rtol=0.0, atol=1e-5):
        raise ValueError(f"Head config flipped/upright K mismatch: expected {exp_up}, got {act_up}")

    fov = float(cfg["expected_horizontal_fov_deg"])
    if not (30.0 < fov < 170.0):
        raise ValueError(f"Invalid expected_horizontal_fov_deg={fov}")
    return cfg


def unrotate_k_180(
    k: tuple[float, float, float, float] | list[float],
    width: int = NATIVE_WIDTH,
    height: int = NATIVE_HEIGHT,
) -> tuple[float, float, float, float]:
    """Invert 180-deg image rotation on (fx, fy, cx, cy)."""
    fx, fy, cx, cy = (float(x) for x in k)
    return (fx, fy, float(width - 1) - cx, float(height - 1) - cy)


def unrotate_depth_180(depth_m: np.ndarray) -> np.ndarray:
    """Invert camera.cpp 180-deg pixel rotation, restoring upright head image orientation."""
    arr = np.asarray(depth_m, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D depth array, got shape {arr.shape}")
    return np.ascontiguousarray(arr[::-1, ::-1], dtype=np.float32)


def parse_native_frame_bytes(raw: bytes) -> dict[str, Any]:
    """Parse a native G1DPDEP1 frame.bin buffer strictly without ignoring trailing/short bytes."""
    if len(raw) < LOCAL_DEPTH.size:
        raise ValueError(f"Incomplete local depth header: {len(raw)} < {LOCAL_DEPTH.size}")
    magic, capture_ns, width, height, fx, fy, cx, cy = LOCAL_DEPTH.unpack_from(raw, 0)
    if magic != LOCAL_DEPTH_MAGIC:
        raise ValueError(f"Invalid frame magic: {magic!r}")
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid frame dimensions: {width}x{height}")
    payload_bytes = width * height * 2
    expected_total = LOCAL_DEPTH.size + payload_bytes
    if len(raw) != expected_total:
        raise ValueError(f"Unexpected native frame byte length: {len(raw)} != {expected_total}")
    if not all(math.isfinite(float(v)) for v in (fx, fy, cx, cy)):
        raise ValueError("Non-finite intrinsics in native frame header")
    u16 = np.frombuffer(raw, dtype="<u2", count=width * height, offset=LOCAL_DEPTH.size).reshape(height, width)
    depth_m = u16.astype(np.float32) * np.float32(0.001)
    return {
        "capture_ns": int(capture_ns),
        "width": int(width),
        "height": int(height),
        "k_flipped": (float(fx), float(fy), float(cx), float(cy)),
        "depth_m_flipped": depth_m,
    }


def pack_native_frame_bytes(
    capture_ns: int,
    depth_m: np.ndarray,
    k: tuple[float, float, float, float],
) -> bytes:
    """Pack a G1DPDEP1 frame buffer (used for deterministic offline self-tests)."""
    arr = np.asarray(depth_m, dtype=np.float32)
    h, w = arr.shape
    fx, fy, cx, cy = (float(v) for v in k)
    mm = np.clip(np.rint(np.where(np.isfinite(arr) & (arr > 0.0), arr * 1000.0, 0.0)), 0.0, 65535.0).astype("<u2")
    header = LOCAL_DEPTH.pack(LOCAL_DEPTH_MAGIC, int(capture_ns), w, h, fx, fy, cx, cy)
    return header + mm.tobytes()


@lru_cache(maxsize=4)
def _area_matrix_2_5(src_len: int, dst_len: int) -> np.ndarray:
    """Exact OpenCV INTER_AREA box-averaging matrix for integer*2.5 reduction (e.g. 240->96, 135->54)."""
    scale = src_len / float(dst_len)
    mat = np.zeros((dst_len, src_len), dtype=np.float64)
    for dst_i in range(dst_len):
        s0 = dst_i * scale
        s1 = (dst_i + 1) * scale
        j0 = max(0, int(math.floor(s0)))
        j1 = min(src_len - 1, int(math.floor(s1 - 1e-12)))
        for src_j in range(j0, j1 + 1):
            overlap = min(s1, float(src_j + 1)) - max(s0, float(src_j))
            if overlap > 0.0:
                mat[dst_i, src_j] = overlap / scale
    return mat.astype(np.float32)


def _remap_nearest(src: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    if cv2 is not None:
        return cv2.remap(src, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    h, w = src.shape
    ix = np.rint(map_x).astype(np.int64)
    iy = np.rint(map_y).astype(np.int64)
    in_bounds = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    ix_c = np.clip(ix, 0, w - 1)
    iy_c = np.clip(iy, 0, h - 1)
    out = np.zeros(map_x.shape, dtype=src.dtype)
    out[in_bounds] = src[iy_c[in_bounds], ix_c[in_bounds]]
    return out


def _resize_area_96x54(src: np.ndarray) -> np.ndarray:
    if cv2 is not None:
        return cv2.resize(src, (MODEL_WIDTH, MODEL_HEIGHT), interpolation=cv2.INTER_AREA)
    wy = _area_matrix_2_5(REMAP_HEIGHT, MODEL_HEIGHT)
    wx = _area_matrix_2_5(REMAP_WIDTH, MODEL_WIDTH)
    return (wy @ src.astype(np.float32) @ wx.T).astype(np.float32)


class HeadD435iCamera:
    """Head D435i depth adapter mirroring runtime.py PointMapCamera semantics with 180-deg un-rotation."""

    def __init__(self, config: dict[str, Any] | Path | str = DEFAULT_CONFIG):
        if isinstance(config, (str, Path)):
            self.config = load_head_config(config)
        else:
            self.config = dict(config)
            if self.config.get("mount_location") != "head":
                raise ValueError("HeadD435iCamera refuses non-head config")

        self.input_rotated_180 = bool(self.config.get("input_stream_rotated_180", True))
        expected_block = (
            self.config["native_intrinsics_480x270_flipped"]
            if self.input_rotated_180
            else self.config["native_intrinsics_480x270_upright"]
        )
        self.expected_k = tuple(float(expected_block[k]) for k in ("fx", "fy", "cx", "cy"))
        self.atol_px = float(self.config.get("intrinsics_atol_px", 0.001))

        fov_deg = float(self.config["expected_horizontal_fov_deg"])
        self.focal = float(0.5 * REMAP_WIDTH / np.tan(np.deg2rad(fov_deg * 0.5)))
        focal_96 = float((MODEL_WIDTH * 0.5) / np.tan(np.deg2rad(fov_deg * 0.5)))
        cx_96 = (REMAP_WIDTH / 2.0 + 0.5) * MODEL_WIDTH / float(REMAP_WIDTH) - 0.5
        cy_96 = (REMAP_HEIGHT / 2.0 + 0.5) * MODEL_HEIGHT / float(REMAP_HEIGHT) - 0.5
        self.out_k = (float(focal_96), float(focal_96), float(cx_96), float(cy_96))

        self.frames: deque[tuple[np.ndarray, np.ndarray, tuple[float, float, float, float], int]] = deque(maxlen=1)
        self.native_k: tuple[float, float, float, float] | None = None
        self.upright_k: tuple[float, float, float, float] | None = None
        self.intrinsics: tuple[float, ...] | None = None
        self.remap_maps: tuple[np.ndarray, np.ndarray] | None = None
        self.maps: bool | None = None

        self.last_image = 0
        self.latest_ros_stamp = 0
        self.latest_native_stamp = 0
        self._last_native_stat: tuple[int, int, int] | None = None
        self._native_retry_ns = 0
        self.native_deferred = 0
        self.native_retried = 0
        self.native_future_rejected = 0
        self.received = 0
        self.error = "Waiting for real Depth and CameraInfo"

    def configure(self, k: tuple[float, ...] | list[float], width: int, height: int) -> bool:
        if len(k) == 9:
            native_k = (float(k[0]), float(k[4]), float(k[2]), float(k[5]))
        elif len(k) == 4:
            native_k = (float(k[0]), float(k[1]), float(k[2]), float(k[3]))
        else:
            raise ValueError(f"Expected 4-tuple or 3x3 flattened K (9 elements), got {len(k)}")

        if (
            int(width) != NATIVE_WIDTH
            or int(height) != NATIVE_HEIGHT
            or not all(math.isfinite(v) for v in native_k)
            or native_k[0] <= 0.0
            or native_k[1] <= 0.0
            or not np.allclose(native_k, self.expected_k, rtol=0.0, atol=self.atol_px)
        ):
            self.native_k = self.upright_k = self.intrinsics = self.remap_maps = self.maps = None
            self.frames.clear()
            self.error = (
                f"Native depth calibration {native_k} @ {width}x{height} differs from qualified head D435i "
                f"{self.expected_k} @ {NATIVE_WIDTH}x{NATIVE_HEIGHT}"
            )
            return False

        upright_k = unrotate_k_180(native_k, width, height) if self.input_rotated_180 else native_k
        if self.remap_maps is not None and self.native_k == native_k:
            return True

        fx, fy, cx, cy = upright_k
        y, x = np.mgrid[0:REMAP_HEIGHT, 0:REMAP_WIDTH].astype(np.float32)
        dx = cx + (x - (REMAP_WIDTH * 0.5)) * (fx / self.focal)
        dy = cy + (y - (REMAP_HEIGHT * 0.5)) * (fy / self.focal)
        self.native_k = native_k
        self.upright_k = upright_k
        self.intrinsics = (
            native_k[0], 0.0, native_k[2], 0.0, native_k[1], native_k[3], 0.0, 0.0, 1.0,
            float(width), float(height),
        )
        self.remap_maps = (dx.astype(np.float32, copy=False), dy.astype(np.float32, copy=False))
        self.maps = True
        self.error = ""
        return True

    def on_info(self, msg: Any) -> bool:
        return self.configure(msg.k, msg.width, msg.height)

    def on_image(self, msg: Any, ros_now: int, *, now_ns: int | None = None) -> dict[str, Any] | None:
        now = time.monotonic_ns() if now_ns is None else int(now_ns)
        stamp = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        age = int(ros_now) - stamp
        if self.maps is None or self.intrinsics is None or (int(msg.width), int(msg.height)) != (NATIVE_WIDTH, NATIVE_HEIGHT):
            self.error = "CameraInfo and image shape differ or camera unconfigured"
            return None
        if stamp <= self.latest_ros_stamp or not 0 <= age < 160_000_000:
            self.error = "Depth source timestamp is stale or non-monotonic"
            return None
        self.latest_ros_stamp = stamp
        capture = now - age
        if capture <= self.last_image:
            return None
        if msg.encoding not in ("16UC1", "32FC1"):
            self.error = "Depth encoding requires raw 16UC1 or 32FC1"
            return None
        dtype = np.dtype((">" if msg.is_bigendian else "<") + ("u2" if msg.encoding == "16UC1" else "f4"))
        depth = np.ndarray(
            (msg.height, msg.width),
            dtype=dtype,
            buffer=msg.data,
            strides=(msg.step, dtype.itemsize),
        ).astype(np.float32)
        if msg.encoding == "16UC1":
            depth *= np.float32(0.001)
        return self.add_depth(depth, capture)

    def read_native(
        self,
        path: Path | str,
        *,
        now_ns: int | None = None,
        check_freshness: bool = True,
    ) -> dict[str, Any] | None:
        p = Path(path)
        now = time.monotonic_ns() if now_ns is None else int(now_ns)
        try:
            st = p.stat()
            native_stat = (st.st_ino, st.st_mtime_ns, st.st_size)
            retry = native_stat == self._last_native_stat
            if retry and (not self._native_retry_ns or now < self._native_retry_ns):
                return None
            raw = p.read_bytes()
        except FileNotFoundError:
            return None

        if len(raw) < LOCAL_DEPTH.size:
            self.error = "Incomplete local depth header"
            return None
        self._last_native_stat = native_stat
        self._native_retry_ns = 0

        magic, capture, width, height, fx, fy, cx, cy = LOCAL_DEPTH.unpack_from(raw, 0)
        if capture <= self.latest_native_stamp:
            return None
        age = now - capture
        if check_freshness:
            if magic == LOCAL_DEPTH_MAGIC and (width, height) == (NATIVE_WIDTH, NATIVE_HEIGHT) and age < 0:
                if age >= -33_333_333:
                    self._native_retry_ns = capture
                    self.native_deferred += 1
                else:
                    self.native_future_rejected += 1
                self.error = "Native capture timestamp ahead of monotonic clock"
                return None
            if magic != LOCAL_DEPTH_MAGIC or (width, height) != (NATIVE_WIDTH, NATIVE_HEIGHT) or not 0 <= age < 160_000_000:
                self.error = "Invalid or stale local depth frame"
                return None
        elif magic != LOCAL_DEPTH_MAGIC or (width, height) != (NATIVE_WIDTH, NATIVE_HEIGHT):
            self.error = "Invalid local depth magic or dimensions"
            return None

        if retry:
            self.native_retried += 1
        self.latest_native_stamp = int(capture)
        if not self.configure((fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0), width, height):
            return None
        payload = raw[LOCAL_DEPTH.size :]
        if len(payload) != width * height * 2:
            self.error = "Incomplete local depth image"
            return None
        depth = np.frombuffer(payload, dtype="<u2").reshape(height, width).astype(np.float32) * np.float32(0.001)
        return self.add_depth(depth, int(capture))

    def process_native_bytes(self, raw: bytes) -> dict[str, Any] | None:
        """Offline helper to parse, validate K, un-rotate 180 deg, and remap a G1DPDEP1 frame buffer."""
        parsed = parse_native_frame_bytes(raw)
        fx, fy, cx, cy = parsed["k_flipped"]
        if not self.configure((fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0), parsed["width"], parsed["height"]):
            return None
        return self.add_depth(parsed["depth_m_flipped"], parsed["capture_ns"])

    def add_depth(self, depth_m: np.ndarray, capture_ns: int) -> dict[str, Any] | None:
        if self.remap_maps is None or self.upright_k is None or self.native_k is None:
            self.error = "HeadD435iCamera is not configured with qualified head intrinsics"
            return None
        raw = np.asarray(depth_m, dtype=np.float32)
        if raw.shape != (NATIVE_HEIGHT, NATIVE_WIDTH):
            self.frames.clear()
            self.error = f"Expected ({NATIVE_HEIGHT}, {NATIVE_WIDTH}) depth image, got {raw.shape}"
            return None

        self.received += 1
        upright = unrotate_depth_180(raw) if self.input_rotated_180 else np.ascontiguousarray(raw, dtype=np.float32)
        native_valid = np.isfinite(upright) & (upright > MIN_DEPTH_M) & (upright < MAX_DEPTH_M)
        native_valid_frac = float(native_valid.mean())
        if native_valid_frac < 0.10:
            self.frames.clear()
            self.error = "Fewer than 10% valid depth pixels"
            return None

        remapped = _remap_nearest(upright, *self.remap_maps)
        rem_valid = (np.isfinite(remapped) & (remapped > MIN_DEPTH_M) & (remapped < MAX_DEPTH_M)).astype(np.float32)
        num = _resize_area_96x54(np.where(rem_valid > 0.5, remapped, np.float32(0.0)))
        den = _resize_area_96x54(rem_valid)
        valid = den >= 0.5
        small = np.where(valid, num / np.maximum(den, np.float32(1e-6)), np.float32(MAX_DEPTH_M)).astype(np.float32)
        valid &= (small > MIN_DEPTH_M) & (small < MAX_DEPTH_M)
        model_valid_frac = float(valid.mean())
        if model_valid_frac <= 0.0:
            self.frames.clear()
            self.error = "No valid pixels remain after 101.41-deg FOV remap and 96x54 pooling"
            return None

        self.frames.append((small, valid, self.out_k, int(capture_ns)))
        self.last_image = int(capture_ns)
        self.error = ""
        return {
            "capture_ns": int(capture_ns),
            "depth_96x54": small,
            "valid_96x54": valid,
            "out_k": self.out_k,
            "upright_depth_480x270": upright,
            "upright_k": self.upright_k,
            "flipped_k": self.native_k,
            "native_valid_frac": native_valid_frac,
            "model_valid_frac": model_valid_frac,
        }

    def select(self, now_ns: int) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float], int] | None:
        try:
            frame = self.frames[-1]
        except IndexError:
            return None
        return frame if 0 <= int(now_ns) - frame[3] <= 100_000_000 else None


def _rotation_np(axis: int, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    if axis == 0:
        return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=np.float64)
    if axis == 1:
        return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=np.float64)
    if axis == 2:
        return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64)
    raise ValueError(f"Invalid axis: {axis}")


def heading_rotation_np(quat_xyzw: tuple[float, float, float, float] | np.ndarray) -> tuple[float, np.ndarray]:
    """Map pelvis body frame into pelvis heading frame."""
    x, y, z, w = (float(v) for v in np.asarray(quat_xyzw, dtype=np.float64))
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or norm == 0.0:
        raise ValueError("Invalid pelvis quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    rot = np.array(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
            (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )
    yaw = math.atan2(rot[1, 0], rot[0, 0])
    return yaw, _rotation_np(2, -yaw) @ rot


def torso_fk_np(q_29: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Compute torso_link pose relative to pelvis using waist joints (12, 13, 14)."""
    if q_29 is None:
        return np.array(TORSO_OFFSET, dtype=np.float64), np.eye(3, dtype=np.float64)
    q_arr = np.asarray(q_29, dtype=np.float64)
    yaw, roll, pitch = (q_arr[0], q_arr[1], q_arr[2]) if q_arr.shape[-1] == 3 else (q_arr[12], q_arr[13], q_arr[14])
    first = _rotation_np(2, float(yaw))
    return first @ np.array(TORSO_OFFSET, dtype=np.float64), first @ _rotation_np(0, float(roll)) @ _rotation_np(1, float(pitch))


def camera_pose_np(
    quat_xyzw: tuple[float, float, float, float] | np.ndarray = (0.0, 0.0, 0.0, 1.0),
    q_29: np.ndarray | None = None,
    camera: dict[str, Any] | Path | str = DEFAULT_CONFIG,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute heading-frame camera pose (p_cam_h, R_cam_h, R_h) using head nominal extrinsics."""
    cfg = load_head_config(camera) if isinstance(camera, (str, Path)) else camera
    _, r_h = heading_rotation_np(quat_xyzw)
    torso_p, torso_r = torso_fk_np(q_29)
    cam_xyz = np.asarray(cfg["xyz_m"], dtype=np.float64)
    r, p, y = np.deg2rad(np.asarray(cfg["rpy_deg"], dtype=np.float64))
    cam_rot = _rotation_np(2, y) @ _rotation_np(1, p) @ _rotation_np(0, r)
    p_cam_h = r_h @ (torso_p + torso_r @ cam_xyz)
    r_cam_h = r_h @ torso_r @ cam_rot
    return p_cam_h.astype(np.float32), r_cam_h.astype(np.float32), r_h.astype(np.float32)


def filter_valid_np(depth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Reject borders and 3x3 depth discontinuities matching pointmap_3d.py."""
    valid_b = np.asarray(valid, dtype=bool) & np.isfinite(depth)
    h, w = depth.shape
    filtered = np.zeros_like(valid_b)
    if h < 3 or w < 3:
        return filtered
    center = depth[1:-1, 1:-1]
    dmin = center.copy()
    dmax = center.copy()
    interior = valid_b[1:-1, 1:-1].copy()
    for row, col in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):
        win = np.s_[row : row + h - 2, col : col + w - 2]
        interior &= valid_b[win]
        np.minimum(dmin, depth[win], out=dmin)
        np.maximum(dmax, depth[win], out=dmax)
    filtered[1:-1, 1:-1] = interior & (dmin > 0.38) & ((dmax - dmin) < 0.22)
    return filtered


def project_depth_to_pointmap(
    depth_m: np.ndarray,
    valid: np.ndarray,
    k: tuple[float, float, float, float] | list[float],
    sole_pos_b: np.ndarray | None = None,
    quat_xyzw: tuple[float, float, float, float] | np.ndarray = (0.0, 0.0, 0.0, 1.0),
    q_29: np.ndarray | None = None,
    camera: dict[str, Any] | Path | str = DEFAULT_CONFIG,
) -> np.ndarray:
    """Project (H, W) upright depth_m to (4, H, W) [X_h, Y_h, Z_h_rel, valid] using nominal head extrinsics."""
    depth = np.asarray(depth_m, dtype=np.float32)
    h, w = depth.shape
    fx, fy, cx, cy = (float(v) for v in k)
    p_cam_h, r_cam_h, r_h = camera_pose_np(quat_xyzw, q_29, camera=camera)

    if sole_pos_b is None:
        z_floor_ref = 0.0
    else:
        sole_h = np.asarray(sole_pos_b, dtype=np.float32).reshape(2, 3) @ r_h.T
        z_floor_ref = float(min(sole_h[0, 2], sole_h[1, 2]))

    rows, cols = np.indices((h, w), dtype=np.float32)
    rays = np.stack((np.ones_like(rows), (cx - cols) / fx, (cy - rows) / fy), axis=-1)
    pts_h = depth[..., None] * (rays @ r_cam_h.T) + p_cam_h
    x_h, y_h, z_h = pts_h[..., 0], pts_h[..., 1], pts_h[..., 2]

    mask = filter_valid_np(depth, valid)
    mask &= (depth > MIN_DEPTH_M) & (depth < POINTMAP_MAX_DEPTH_M)
    mask &= ~((x_h < 0.45) & (np.abs(y_h) < 0.26) & (z_h > -0.38))

    out = np.zeros((4, h, w), dtype=np.float32)
    out[0] = np.where(mask, x_h, np.float32(0.0))
    out[1] = np.where(mask, y_h, np.float32(0.0))
    out[2] = np.where(mask, z_h - np.float32(z_floor_ref), np.float32(0.0))
    out[3] = mask.astype(np.float32)
    return out


def summarize_frame(processed: dict[str, Any], pointmap: np.ndarray | None = None) -> dict[str, Any]:
    """Return compact diagnostic summary for a processed head D435i frame."""
    d96 = processed["depth_96x54"]
    v96 = processed["valid_96x54"]
    d_up = processed["upright_depth_480x270"]
    up_mask = np.isfinite(d_up) & (d_up > MIN_DEPTH_M) & (d_up < MAX_DEPTH_M)
    half_h = NATIVE_HEIGHT // 2
    top_med = float(np.median(d_up[:half_h][up_mask[:half_h]])) if up_mask[:half_h].any() else None
    bot_med = float(np.median(d_up[half_h:][up_mask[half_h:]])) if up_mask[half_h:].any() else None
    out: dict[str, Any] = {
        "capture_ns": processed["capture_ns"],
        "extrinsics_status": "nominal_uncalibrated",
        "native_valid_frac": round(processed["native_valid_frac"], 4),
        "model_valid_frac": round(processed["model_valid_frac"], 4),
        "upright_top_half_med_m": round(top_med, 4) if top_med is not None else None,
        "upright_bottom_half_med_m": round(bot_med, 4) if bot_med is not None else None,
        "out_depth_min_m": round(float(d96[v96].min()), 4) if v96.any() else None,
        "out_depth_max_m": round(float(d96[v96].max()), 4) if v96.any() else None,
        "out_k": [round(float(x), 6) for x in processed["out_k"]],
        "upright_k": [round(float(x), 6) for x in processed["upright_k"]],
    }
    if pointmap is not None:
        pm_mask = pointmap[3] > 0.5
        out["pointmap_valid_frac"] = round(float(pm_mask.mean()), 4)
        if pm_mask.any():
            rr, cc = np.where(pm_mask)
            out["pointmap_bbox_rc"] = [int(rr.min()), int(rr.max()), int(cc.min()), int(cc.max())]
            out["pointmap_x_range_m"] = [round(float(pointmap[0][pm_mask].min()), 3), round(float(pointmap[0][pm_mask].max()), 3)]
            out["pointmap_y_range_m"] = [round(float(pointmap[1][pm_mask].min()), 3), round(float(pointmap[1][pm_mask].max()), 3)]
            out["pointmap_z_range_m"] = [round(float(pointmap[2][pm_mask].min()), 3), round(float(pointmap[2][pm_mask].max()), 3)]
    return out


def run_self_test() -> None:
    """Run deterministic self-tests for config validation, 180 un-rotation, fail-closed checks, and 3D projection."""
    import tempfile

    cfg = load_head_config(DEFAULT_CONFIG)
    assert cfg["calibrated"] is False and cfg["live_policy_qualified"] is False
    cam = HeadD435iCamera(cfg)
    assert np.isclose(cam.out_k[0], 39.28055029901985, atol=1e-6)
    assert np.isclose(cam.out_k[2], 47.7, atol=1e-6) and np.isclose(cam.out_k[3], 26.7, atol=1e-6)

    # 1. Fail-closed checks: waist D455 K, unflipped K, wrong shape, non-finite K
    assert not cam.configure((245.432, 0.0, 233.463, 0.0, 245.432, 135.397, 0.0, 0.0, 1.0), 480, 270)
    assert "differs from qualified head D435i" in cam.error and cam.maps is None
    up = cfg["native_intrinsics_480x270_upright"]
    assert not cam.configure((up["fx"], 0.0, up["cx"], 0.0, up["fy"], up["cy"], 0.0, 0.0, 1.0), 480, 270)
    assert not cam.configure((245.99810791, 0.0, 236.49215698, 0.0, 245.99810791, 132.87835693, 0.0, 0.0, 1.0), 640, 480)
    assert not cam.configure((float("nan"), 0.0, 236.49215698, 0.0, 245.99810791, 132.87835693, 0.0, 0.0, 1.0), 480, 270)

    # 2. Synthetic tilted ground in upright head frame -> rotate 180 deg to mimic camera.cpp -> pack frame.bin -> recover
    fl = cfg["native_intrinsics_480x270_flipped"]
    k_flip = (fl["fx"], fl["fy"], fl["cx"], fl["cy"])
    k_up = (up["fx"], up["fy"], up["cx"], up["cy"])
    p_cam_h, r_cam_h, _ = camera_pose_np((0.0, 0.0, 0.0, 1.0), None, cfg)
    sole_b = np.array([[0.0, 0.1, -0.75], [0.0, -0.1, -0.75]], dtype=np.float32)
    rows, cols = np.indices((NATIVE_HEIGHT, NATIVE_WIDTH), dtype=np.float64)
    rays = np.stack((np.ones_like(rows), (k_up[2] - cols) / k_up[0], (k_up[3] - rows) / k_up[1]), axis=-1)
    rays_h = rays @ r_cam_h.astype(np.float64).T
    with np.errstate(divide="ignore", invalid="ignore"):
        depth_up = np.where(rays_h[..., 2] < -0.05, (-0.75 - float(p_cam_h[2])) / rays_h[..., 2], 0.0).astype(np.float32)
    depth_up = np.where((depth_up > MIN_DEPTH_M) & (depth_up < MAX_DEPTH_M), depth_up, np.float32(0.0))

    # Simulate camera.cpp 180-deg pixel inversion
    depth_rot = depth_up[::-1, ::-1].copy()
    raw_bytes = pack_native_frame_bytes(1_000_000_000, depth_rot, k_flip)

    cam2 = HeadD435iCamera(cfg)
    proc = cam2.process_native_bytes(raw_bytes)
    assert proc is not None and cam2.error == ""
    assert np.allclose(proc["upright_k"], k_up, atol=1e-5)
    assert proc["depth_96x54"].shape == (MODEL_HEIGHT, MODEL_WIDTH)
    assert proc["valid_96x54"].dtype == bool and proc["valid_96x54"].mean() > 0.30

    # Verify top of upright frame is farther (horizon/far floor) than bottom (near floor)
    up_rec = proc["upright_depth_480x270"]
    m_top = (up_rec[: NATIVE_HEIGHT // 2] > MIN_DEPTH_M) & (up_rec[: NATIVE_HEIGHT // 2] < MAX_DEPTH_M)
    m_bot = (up_rec[NATIVE_HEIGHT // 2 :] > MIN_DEPTH_M) & (up_rec[NATIVE_HEIGHT // 2 :] < MAX_DEPTH_M)
    assert m_top.any() and m_bot.any()
    assert float(np.median(up_rec[: NATIVE_HEIGHT // 2][m_top])) > float(np.median(up_rec[NATIVE_HEIGHT // 2 :][m_bot]))

    # 3. 3D pointmap projection: recovered plane z_rel should match 0.0 within quantization (<= 5 mm)
    pm = project_depth_to_pointmap(proc["depth_96x54"], proc["valid_96x54"], proc["out_k"], sole_pos_b=sole_b, camera=cfg)
    assert pm.shape == (4, MODEL_HEIGHT, MODEL_WIDTH) and np.isfinite(pm).all()
    pm_m = pm[3] > 0.5
    assert pm_m.sum() > 200
    assert float(np.max(np.abs(pm[2][pm_m]))) < 0.005

    # 4. File freshness + select() + ROS duck-type checks
    with tempfile.TemporaryDirectory() as td:
        fb = Path(td) / "frame.bin"
        fb.write_bytes(raw_bytes)
        cam3 = HeadD435iCamera(cfg)
        proc_f1 = cam3.read_native(fb, now_ns=1_020_000_000, check_freshness=True)
        assert proc_f1 is not None and cam3.latest_native_stamp == 1_000_000_000
        fb.write_bytes(raw_bytes)  # rewrite with duplicate capture_ns
        assert cam3.read_native(fb, now_ns=1_050_000_000, check_freshness=True) is None
        raw_bytes2 = pack_native_frame_bytes(1_040_000_000, depth_rot, k_flip)
        fb.write_bytes(raw_bytes2)
        proc2 = cam3.read_native(fb, now_ns=1_060_000_000, check_freshness=True)
        assert proc2 is not None and cam3.select(1_090_000_000) is not None
        assert cam3.select(1_200_000_000) is None  # > 100 ms expired

        # Future stamp defer & retry
        raw_future = pack_native_frame_bytes(1_110_000_000, depth_rot, k_flip)
        fb.write_bytes(raw_future)
        assert cam3.read_native(fb, now_ns=1_100_000_000, check_freshness=True) is None
        assert cam3.native_deferred == 1
        assert cam3.read_native(fb, now_ns=1_115_000_000, check_freshness=True) is not None
        assert cam3.native_retried == 1

    # 5. ROS duck-typed on_info/on_image equivalence check
    from types import SimpleNamespace
    cam4 = HeadD435iCamera(cfg)
    assert cam4.on_info(SimpleNamespace(k=(k_flip[0], 0.0, k_flip[2], 0.0, k_flip[1], k_flip[3], 0.0, 0.0, 1.0), width=480, height=270))
    ros_payload = pack_native_frame_bytes(1_000_000_000, depth_rot, k_flip)[LOCAL_DEPTH.size :]
    ros_msg = SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0)),
        width=480,
        height=270,
        encoding="16UC1",
        is_bigendian=False,
        step=480 * 2,
        data=ros_payload,
    )
    proc_ros = cam4.on_image(ros_msg, ros_now=1_020_000_000, now_ns=1_020_000_000)
    assert proc_ros is not None and np.allclose(proc_ros["depth_96x54"], proc["depth_96x54"], atol=1e-6)
    assert np.array_equal(proc_ros["valid_96x54"], proc["valid_96x54"])

    print(json.dumps({"self_test": "PASSED", "summary": summarize_frame(proc, pm)}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone D435i head camera adapter (nominal/uncalibrated).")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--frame-bin", type=Path, help="Read a single G1DPDEP1 frame.bin file.")
    ap.add_argument("--check-freshness", action="store_true", help="Enforce monotonic age gates on --frame-bin.")
    ap.add_argument("--npz", type=Path, help="Read packed G1DPDEP1 frames from an offline NPZ ('frames' array).")
    ap.add_argument("--index", type=int, default=0, help="Frame index to inspect in --npz (default 0).")
    ap.add_argument("--all", action="store_true", help="Summarize all frames in --npz.")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    cfg = load_head_config(args.config)
    cam = HeadD435iCamera(cfg)

    if args.frame_bin is not None:
        proc = cam.read_native(args.frame_bin, check_freshness=args.check_freshness)
        if proc is None:
            raise SystemExit(f"Rejected {args.frame_bin}: {cam.error}")
        pm = project_depth_to_pointmap(proc["depth_96x54"], proc["valid_96x54"], proc["out_k"], camera=cfg)
        print(json.dumps(summarize_frame(proc, pm), indent=2))
        return

    if args.npz is not None:
        with np.load(args.npz, allow_pickle=False) as d:
            frames = d["frames"]
            indices = range(len(frames)) if args.all else [args.index]
            results = []
            for idx in indices:
                proc = cam.process_native_bytes(bytes(frames[idx]))
                if proc is None:
                    results.append({"index": int(idx), "ok": False, "error": cam.error})
                else:
                    pm = project_depth_to_pointmap(proc["depth_96x54"], proc["valid_96x54"], proc["out_k"], camera=cfg)
                    row = summarize_frame(proc, pm)
                    row["index"] = int(idx)
                    row["ok"] = True
                    results.append(row)
        print(json.dumps(results[0] if len(results) == 1 else {"count": len(results), "frames": results}, indent=2))
        return

    ap.print_help()


if __name__ == "__main__":
    main()
