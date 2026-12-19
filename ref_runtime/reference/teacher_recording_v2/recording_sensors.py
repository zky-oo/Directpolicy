"""Measured contact-point grouping and a causal depth sensor record."""
import bisect
import numpy as np


def vec3(value):
    if getattr(value.dtype,'names',None):return np.array([value['x'],value['y'],value['z']],dtype=float)
    return np.asarray(value,dtype=float)


class Contacts:
    def __init__(self,sim,fk):
        from isaacgym import gymapi
        self.sim=sim;self.fk=fk;self.maps=[]
        for env,actor in zip(sim.envs,sim.robot_handles):
            mapping={}
            for k,side in enumerate(['left','right']):
                name=side+'_ankle_roll_link';index=sim.body_names.index(name)
                for domain in [gymapi.DOMAIN_ENV,gymapi.DOMAIN_SIM]:
                    mapping[sim.gym.get_actor_rigid_body_index(env,actor,index,domain)]=(k,name,side)
            self.maps.append(mapping)

    def read(self):
        force=np.zeros((len(self.maps),4));points=[[] for _ in self.maps]
        counts=np.zeros((len(self.maps),2),dtype=np.int32)
        for eid,(env,mapping) in enumerate(zip(self.sim.envs,self.maps)):
            data=self.sim.gym.get_env_rigid_contacts(env)
            for contact in data:
                for side_index in [0,1]:
                    body=int(contact['body%d'%side_index]);other=int(contact['body%d'%(1-side_index)])
                    if body not in mapping or other>=0:continue
                    foot,link,side=mapping[body]
                    load=max(0.,float(contact['lambda']))  # calibrated directly in N
                    point=vec3(contact['localPos%d'%side_index])
                    boundary=self.fk.sole_offsets[side][0]
                    group=foot*2+int(point[0]>=boundary)
                    force[eid,group]+=load;counts[eid,foot]+=1
                    points[eid].append((link,point,load))
        return force.astype(np.float32),points,counts


DEPTH_REASON_NAMES = [
    'geometry_out_of_range_or_missing', 'noise_out_of_range',
    'random_dropout', 'rectangular_occlusion', 'valid',
]


class DepthBank:
    """Causal depth with an auditable, mutually exclusive invalidity budget."""

    def __init__(self, count, seed, rectangular_occlusion=True):
        self.rng = np.random.default_rng(seed)
        keys = ['depth', 'depth_valid', 'depth_time', 'depth_available_time',
                'depth_camera_pos_w', 'depth_camera_quat_xyzw', 'depth_intrinsics',
                'depth_reason_fraction', 'depth_geometry_valid_ratio',
                'depth_native_geometry_fraction', 'ratio']
        self.data = [{key: [] for key in keys} for _ in range(count)]
        self.last = np.full((count, 54, 96), 2., dtype=np.float32)
        self.modes = self.rng.choice([0, 1, 2], size=count, p=[.1, .45, .45])
        if not rectangular_occlusion:
            self.modes[:] = 0

    @staticmethod
    def resize_raw(raw):
        """Match native bicubic antialias geometry sampling, retaining a mask."""
        import torch
        import torch.nn.functional as functional
        values = torch.as_tensor(raw, dtype=torch.float32)[:, None]
        source_valid = torch.isfinite(values) & (values > .1) & (values < 2.)
        clean = torch.nan_to_num(values, nan=2., posinf=2., neginf=.1).clamp(.1, 2.)
        if raw.shape[-2:] == (54, 96):
            return clean[:, 0].numpy(), source_valid[:, 0].numpy()
        resized = functional.interpolate(clean, size=(54, 96), mode='bicubic', align_corners=False, antialias=True)
        support = functional.interpolate(source_valid.float(), size=(54, 96), mode='area')
        valid = (support >= .999) & (resized > .1) & (resized < 2.)
        return resized[:, 0].clamp(.1, 2.).numpy(), valid[:, 0].numpy()

    def add(self, raw, when, position, quaternion, fov_rad, live):
        resized, geometry_valid = self.resize_raw(raw)
        for eid in np.flatnonzero(live):
            z = resized[eid]
            valid = geometry_valid[eid].copy()
            losses = [int((~valid).sum())]
            noisy = z + self.rng.normal(size=z.shape).astype(np.float32) * .1 * np.abs(z)
            noisy_valid = (noisy > .1) & (noisy < 2.)
            losses.append(int((valid & ~noisy_valid).sum()))
            valid &= noisy_valid
            keep = self.rng.random(z.shape) >= .05
            losses.append(int((valid & ~keep).sum()))
            valid &= keep
            occluded = np.zeros(z.shape, dtype=bool)
            if self.modes[eid]:
                scale = .15 if self.modes[eid] == 1 else .4
                width = max(1, round(96 * self.rng.uniform(.05, scale)))
                height = max(1, round(54 * self.rng.uniform(.05, scale)))
                x = int(self.rng.integers(0, 97-width))
                y = int(self.rng.integers(0, 55-height))
                occluded[y:y+height, x:x+width] = True
            losses.append(int((valid & occluded).sum()))
            valid &= ~occluded
            losses.append(int(valid.sum()))
            assert sum(losses) == z.size
            filled = np.where(valid, noisy, self.last[eid])
            self.last[eid] = filled
            focal = 48. / np.tan(float(fov_rad[eid])/2)
            source_height, source_width = raw.shape[-2:]
            principal_x = (source_width/2+.5)*96/source_width-.5
            principal_y = (source_height/2+.5)*54/source_height-.5
            values = dict(
                depth=np.rint(np.clip(filled, .1, 2.)*1000).astype(np.uint16),
                depth_valid=valid.astype(np.uint8), depth_time=float(when),
                depth_available_time=float(when+1/30),
                depth_camera_pos_w=np.asarray(position[eid], np.float32),
                depth_camera_quat_xyzw=np.asarray(quaternion[eid], np.float32),
                depth_intrinsics=np.array([[focal, 0, principal_x], [0, focal, principal_y], [0, 0, 1]], np.float32),
                depth_reason_fraction=np.asarray(losses, np.float32)/z.size,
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

    def select(self, eid, when):
        data = self.data[eid]
        upto = bisect.bisect_right(data['depth_available_time'], when+1e-7)
        choices = [i for i in range(max(0, upto-5), upto) if data['ratio'][i] >= .1]
        if not choices:
            return np.full(4, -1, np.int32), np.full(4, -1, np.float32), -1.
        latest = choices[-1]
        scores = {i: data['ratio'][i]-.1*(when-data['depth_time'][i])*30 for i in choices}
        chosen = sorted([latest] + sorted(choices[:-1], key=scores.get, reverse=True)[:3])
        indices = np.array([-1]*(4-len(chosen)) + chosen, np.int32)
        ages = np.array([-1 if i < 0 else when-data['depth_time'][i] for i in indices], np.float32)
        return indices, ages, float(when-data['depth_time'][latest])


