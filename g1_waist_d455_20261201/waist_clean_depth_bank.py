"""Clean resampling and 2 m invalid fill for the waist depth bank."""
import isaacgym  # before torch
import numpy as np
import torch
import torch.nn.functional as functional


def patch_clean_depth_bank():
    import recording_sensors
    DepthBank = recording_sensors.DepthBank
    orig_init = DepthBank.__init__

    def clean_init(self, count, s, rectangular_occlusion=True):
        orig_init(self, count, s, rectangular_occlusion=False)
        self._noise_scale = self.rng.uniform(0.008, 0.025, size=count).astype(np.float32)
        self._drop_prob = self.rng.uniform(0.01, 0.03, size=count).astype(np.float32)

    @staticmethod
    def clean_resize_raw(raw):
        values = torch.as_tensor(raw, dtype=torch.float32)[:, None]
        source_valid = torch.isfinite(values) & (values > .1) & (values < 2.)
        clean = torch.nan_to_num(values, nan=2., posinf=2., neginf=.1).clamp(.1, 2.)
        if raw.shape[-2:] == (54, 96):
            return clean[:, 0].numpy(), source_valid[:, 0].numpy()
        resized = functional.interpolate(clean, size=(54, 96), mode='bicubic', align_corners=False, antialias=True)
        support = functional.interpolate(source_valid.float(), size=(54, 96), mode='area')
        valid = (support >= .5) & (resized > .1) & (resized < 2.)
        return resized[:, 0].clamp(.1, 2.).numpy(), valid[:, 0].numpy()

    def clean_add(self, raw, when, position, quaternion, fov_rad, live):
        resized, geometry_valid = self.resize_raw(raw)
        for eid in np.flatnonzero(live):
            z = resized[eid]
            valid = geometry_valid[eid].copy()
            losses = [int((~valid).sum())]
            noisy = z + self.rng.normal(size=z.shape).astype(np.float32) * self._noise_scale[eid] * np.abs(z)
            noisy_valid = (noisy > .1) & (noisy < 2.)
            losses.append(int((valid & ~noisy_valid).sum()))
            valid &= noisy_valid
            keep = self.rng.random(z.shape) >= self._drop_prob[eid]
            losses.append(int((valid & ~keep).sum()))
            valid &= keep
            losses.append(0)
            losses.append(int(valid.sum()))
            assert sum(losses) == z.size
            filled = np.where(valid, noisy, 2.0)
            focal = 48. / np.tan(float(fov_rad[eid]) / 2)
            source_height, source_width = raw.shape[-2:]
            principal_x = (source_width / 2 + .5) * 96 / source_width - .5
            principal_y = (source_height / 2 + .5) * 54 / source_height - .5
            values = dict(
                depth=np.rint(np.clip(filled, .1, 2.) * 1000).astype(np.uint16),
                depth_valid=valid.astype(np.uint8),
                depth_time=float(when),
                depth_available_time=float(when + 1 / 30),
                depth_camera_pos_w=np.asarray(position[eid], np.float32),
                depth_camera_quat_xyzw=np.asarray(quaternion[eid], np.float32),
                depth_intrinsics=np.array([[focal, 0, principal_x], [0, focal, principal_y], [0, 0, 1]], np.float32),
                depth_reason_fraction=np.asarray(losses, np.float32) / z.size,
                depth_geometry_valid_ratio=float(geometry_valid[eid].mean()),
                depth_native_geometry_fraction=np.asarray([
                    np.mean(raw[eid] <= .1),
                    np.mean((raw[eid] >= 2.) & (raw[eid] < 999.)),
                    np.mean((raw[eid] >= 999.) | ~np.isfinite(raw[eid])),
                    np.mean(np.isfinite(raw[eid]) & (raw[eid] > .1) & (raw[eid] < 2.)),
                ], np.float32),
                ratio=float(valid.mean()),
            )
            for key, value in values.items():
                self.data[eid][key].append(value)

    DepthBank.__init__ = clean_init
    DepthBank.resize_raw = clean_resize_raw
    DepthBank.add = clean_add


