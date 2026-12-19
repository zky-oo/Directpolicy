"""Relative anchor estimates from recorded/deployable FK velocity and IMU only."""
import numpy as np


def heading_rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    out = np.zeros((len(yaw), 3, 3))
    out[:, 0, 0] = out[:, 1, 1] = c
    out[:, 0, 1] = -s
    out[:, 1, 0] = s
    out[:, 2, 2] = 1
    return out


def attitude(gravity, yaw):
    up = -gravity / np.maximum(np.linalg.norm(gravity, axis=1, keepdims=True), 1e-12)
    roll = np.arctan2(up[:, 1], up[:, 2])
    pitch = np.arctan2(-up[:, 0], np.hypot(up[:, 1], up[:, 2]))
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    tilt = np.zeros((len(yaw), 3, 3))
    tilt[:, 0, 0], tilt[:, 0, 1], tilt[:, 0, 2] = cp, sp*sr, sp*cr
    tilt[:, 1, 1], tilt[:, 1, 2] = cr, -sr
    tilt[:, 2, 0], tilt[:, 2, 1], tilt[:, 2, 2] = -sp, cp*sr, cp*cr
    return heading_rotation(yaw) @ tilt


class AnchorOdometry:
    """Short-interval integration, with invalid intervals disabling buffer reuse."""
    def __init__(self, count):
        self.position = np.zeros((count, 3))
        self.yaw = np.zeros(count)
        self.anchor = None
        self.previous = None
        self.valid = np.ones(count, bool)

    def update(self, state, velocity_valid, now):
        current_valid = np.asarray(velocity_valid, bool) & (np.linalg.norm(state[:, 58:61], axis=1) > .5)
        if self.previous is not None:
            old, old_valid, then = self.previous
            dt = now - then
            if not 0 < dt <= .05:
                self.valid[:] = False
            else:
                rotation = attitude(old[:, 58:61], self.yaw)
                self.position += np.einsum('bij,bj->bi', rotation, old[:, 61:64]) * dt
                omega = old[:, 64:67] * dt
                angle = np.linalg.norm(omega, axis=1)
                skew = np.zeros_like(rotation)
                skew[:, 0, 1], skew[:, 0, 2] = -omega[:, 2], omega[:, 1]
                skew[:, 1, 0], skew[:, 1, 2] = omega[:, 2], -omega[:, 0]
                skew[:, 2, 0], skew[:, 2, 1] = -omega[:, 1], omega[:, 0]
                a = np.sinc(angle / np.pi)
                b = .5 * np.sinc(angle / (2*np.pi))**2
                updated = rotation @ (np.eye(3)[None] + a[:, None, None]*skew + b[:, None, None]*(skew @ skew))
                self.yaw = np.arctan2(updated[:, 1, 0], updated[:, 0, 0])
            self.valid &= old_valid & current_valid
        self.previous = (state.copy(), current_valid.copy(), float(now))

    def replan(self):
        delta = None
        if self.anchor is not None and self.valid.all():
            pos, yaw = self.anchor
            translation = np.einsum('bij,bj->bi', heading_rotation(yaw).transpose(0, 2, 1), self.position-pos)
            delta = {'translation_old': translation.astype(np.float32),
                     'yaw_delta': ((self.yaw-yaw+np.pi) % (2*np.pi)-np.pi).astype(np.float32)}
        self.anchor = (self.position.copy(), self.yaw.copy())
        self.valid[:] = True
        return delta
