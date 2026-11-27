"""Verify supervised stop corrections and mix them with the original teacher replay."""

import hashlib
import json
from pathlib import Path
from collections import defaultdict

import h5py
import numpy as np

from policy import HORIZON
from reference_training import ReferenceWindows
from teacher_recording_v2.teacher_dataset import TeacherDataset


class StopReplay:
    def __init__(self, base, correction_manifest, corpus_manifest, corpus, normalizer, sidecar,
                 stair_manifest=None, student_only=False, stone_manifest=None):
        self.base = base
        self.student_only = student_only
        evidence = json.loads((stair_manifest if student_only else correction_manifest).read_text())
        stair = json.loads(stair_manifest.read_text()) if stair_manifest is not None and not student_only else None
        documents = [evidence, stair] if stair is not None else [evidence]
        stone = json.loads(stone_manifest.read_text()) if stone_manifest is not None else None
        if stone is not None:
            documents.append(stone)
        digest = hashlib.sha256(Path(corpus_manifest).read_bytes()).hexdigest()
        if any(d['base_manifest_sha256'] != digest or d['upper_reference_sha256'] != evidence['upper_reference_sha256']
               for d in documents):
            raise ValueError('Corrections use a different base cohort or deployment reference')
        def scene(r):
            return (r['terrain'], r['terrain_seed'], r['friction_static'], r['friction_dynamic'],
                    r['terrain_geometry_sha256'])

        known = {scene(dict(r, terrain='flat') if r['terrain_level']==0 else r) for r in base.episodes}
        held = {r['terrain_seed'] for r in corpus['episodes'] if r['split'] in ('val', 'test')}
        held_geometry = {r['terrain_geometry_sha256'] for r in corpus['episodes'] if r['split'] in ('val', 'test')}
        rows = [r for doc in documents for r in doc['episodes']]
        if student_only:
            rows = [r for r in rows if r['source'] == 'student_success']
            counts = defaultdict(int)
            for row in rows:
                counts[row['terrain']] += 1
            if dict(counts) != {'stairs_up': 125, 'stairs_down': 125}:
                raise ValueError(f'Student success data does not meet both quotas: {dict(counts)}')
        if stair is not None:
            counts = defaultdict(int)
            for row in stair['episodes']:
                counts[row['terrain'], row['source']] += 1
            expected = {(d,k):125 for d in ('stairs_up','stairs_down') for k in ('student_success','teacher_rescue')}
            if dict(counts) != expected:
                raise ValueError(f'Stair replay does not meet the four quotas: {dict(counts)}')
        if stone is not None:
            counts = defaultdict(int)
            for row in stone['episodes']:
                counts[row['terrain_level']] += 1
            if dict(counts) != {3: 75, 4: 125, 5: 125, 6: 175}:
                raise ValueError(f'Stone rescue data does not meet its quotas: {dict(counts)}')
        if len({r['episode_id'] for r in rows}) != len(rows):
            raise ValueError('Duplicate stop correction rollouts')
        for doc in documents:
            for row in doc['episodes']:
                if student_only and row['source'] != 'student_success':
                    continue
                if (row['terrain_seed'] in held or row['split'] != 'train'
                        or (doc is stone and row['terrain_geometry_sha256'] in held_geometry)
                        or (doc is not stone and scene(row) not in known)):
                    raise ValueError(f"Correction leaked outside train: {row['episode_id']}")
                self.verify_episode(row, doc, not student_only and doc is evidence, doc is stone)
        correction = TeacherDataset(dict(corpus, episodes=rows), 'train', normalizer=None,
                                    velocity_dropout=.2, velocity_commands_only=True)
        original = base.dataset
        expected_windows = (sum(row['train_windows'] for row in rows) if student_only
                            else sum(d['windows'] for d in documents))
        if (correction.joint_names != original.joint_names or correction.body_names != original.body_names
                or not np.array_equal(correction.default_joint_pos, original.default_joint_pos)
                or not np.array_equal(correction.action_scales, original.action_scales)
                or len(correction.episodes) != len(rows) or len(correction) != expected_windows):
            raise ValueError('Stop corrections differ from the original action or observation contract')
        # The statistics were already verified by the original training dataset.
        correction.normalizer = normalizer
        self.correction = ReferenceWindows(correction, sidecar)
        if student_only and not all(self.correction.direct):
            raise ValueError('Every student success must carry its recorded upper-body reference')
        self.base_windows = 0 if student_only else len(base)
        if student_only:
            self.selection_sha256 = hashlib.sha256(json.dumps(
                sorted((r['episode_id'], r['sha256']) for r in rows), separators=(',', ':'),
            ).encode()).hexdigest()
        self.num_episodes = len(rows)
        self.num_windows = len(correction)
        self.student_checkpoint_sha256 = documents[-1]['student_checkpoint_sha256']
        self.upper_reference_sha256 = evidence['upper_reference_sha256']
        self.groups = defaultdict(list)
        self.stone_groups = defaultdict(list)
        for index,row in enumerate(correction.episodes):
            source = row.get('source')
            if source == 'stone_teacher_rescue':
                self.stone_groups[row['terrain_level']].append(index)
            else:
                key = (row['terrain'], source) if source else ('flat','stop')
                self.groups[key].append(index)
        self.stair_keys = sorted(key for key in self.groups if key[0]!='flat')

    @staticmethod
    def verify_episode(row, doc, stop, stone=False):
        path = Path(row['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Changed correction: {path}')
        with h5py.File(path, 'r') as f:
            teacher = f['teacher_applied'][:].astype(bool)
            use = np.flatnonzero(f['train_window_valid'][:])
            handoff = f.attrs['teacher_begin']
            student = not stop and row['source']=='student_success'
            if (f.attrs['student_checkpoint_sha256'] != doc['student_checkpoint_sha256']
                    or f.attrs['upper_reference_sha256'] != doc['upper_reference_sha256']
                    or not len(use) or np.any(use+HORIZON >= len(teacher))
                    or row['train_windows'] != len(use)):
                raise ValueError(f'Misaligned correction labels: {path}')
            if student:
                if handoff!=-1 or teacher.any() or row['trigger'] is not None or not row['native_success']:
                    raise ValueError(f'Unqualified student example: {path}')
            elif handoff<9 or teacher[:handoff].any() or not teacher[handoff:].all() or np.any(use < handoff):
                raise ValueError(f'Unqualified teacher continuation: {path}')
            if stop and not np.all(f['command'][handoff:, :3] == 0.):
                raise ValueError(f'Mislabelled stop command: {path}')
            if stone:
                quality = row['correction_quality']
                if (row['terrain'] != 'stepping_stones_columns' or row['source'] != 'stone_teacher_rescue'
                        or not row['source_failed'] or not f.attrs['student_failure_confirmed']
                        or f.attrs['teacher_checkpoint_sha256'] != doc['teacher_checkpoint_sha256']
                        or row['trigger']['event'] <= row['source_anchor']
                        or quality['margin_m'] < .016 or max(quality['target_pixels']) < 6
                        or quality['verified_after_landing_frames'] < 36):
                    raise ValueError(f'Unqualified stone correction: {path}')
            elif not stop and not student and (not row['native_success'] or row['trigger'] is None):
                raise ValueError(f'Unqualified stair rescue: {path}')
            if (f['base_lin_vel'].dtype != np.float32
                    or not np.array_equal(f['state'][:, 61:64], f['base_lin_vel'][:])):
                raise ValueError(f'Correction velocity storage differs from the native recorder: {path}')

    def __len__(self):
        return self.base_windows+len(self.correction)

    def __getitem__(self, item):
        index, pair = item
        if index < self.base_windows:
            return self.base[item]
        return self.correction[index-self.base_windows, pair]

    def sample(self, rng, early, slot=0):
        key = ('flat','stop')
        if self.student_only:
            key = self.stair_keys[slot % len(self.stair_keys)]
        elif self.stair_keys and slot%4!=0:
            key = self.stair_keys[int(rng.integers(len(self.stair_keys)))]
        return self._sample_group(rng, self.groups[key], early)

    def sample_stone(self, rng, level, early):
        return self._sample_group(rng, self.stone_groups[level], early)

    def _sample_group(self, rng, episodes, early):
        episode = episodes[int(rng.integers(len(episodes)))]
        handoff = self.correction.episodes[episode]['teacher_begin']
        begin = self.correction.ends[episode-1] if episode else 0
        anchors = self.correction.dataset.anchors[episode]
        edge = np.searchsorted(anchors, handoff+10)
        if early and edge:
            lo, hi = 0, edge
        else:
            lo, hi = (edge if edge < len(anchors) else 0), len(anchors)
        return self.base_windows+begin+int(rng.integers(lo, hi))
