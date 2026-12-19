"""Recreate recorded terrain cells and translate the collision patches into one scene."""
from __future__ import annotations

import json
import math
from argparse import Namespace
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from isaacgym import gymapi
from holosoma.simulator.shared.terrain import Terrain, terrain_utils

from eval_multiskill_dp import REPO, TEACHER_REF, core
from wave2_presets import install_wave2_terrains


class RecordedHeightfield(Terrain):
    """Use the native sub-terrain generator while leaving the empty spacing unmeshed."""

    def __init__(self, cfg):
        self._cfg = cfg
        self._num_rows = int(cfg.num_rows * cfg.scale_factor)
        self._num_cols = int(cfg.num_cols * cfg.scale_factor)
        self._env_length = int(cfg.terrain_length * cfg.scale_factor)
        self._env_width = int(cfg.terrain_width * cfg.scale_factor)
        self._horizontal_scale = cfg.horizontal_scale
        self._vertical_scale = cfg.vertical_scale * cfg.scale_factor
        self._length_per_env_pixels = int(self._env_length / self._horizontal_scale)
        self._width_per_env_pixels = int(self._env_width / self._horizontal_scale)
        self._border_size = cfg.border_size * cfg.scale_factor
        self._border = max(1, int(self._border_size / self._horizontal_scale))
        self._spacing_size = cfg.spacing_size * cfg.scale_factor
        self._spacing_pixels = int(self._spacing_size / self._horizontal_scale)
        self._max_slope = cfg.max_slope
        self._terrain_types = list(cfg.terrain_config)
        self._terrain_proportions = list(cfg.terrain_config.values())
        self._proportions = list(np.cumsum(self._terrain_proportions))
        self._num_sub_terrains = self._num_rows * self._num_cols
        rows = self._num_rows * self._length_per_env_pixels + (self._num_rows - 1) * self._spacing_pixels + 2 * self._border
        cols = self._num_cols * self._width_per_env_pixels + (self._num_cols - 1) * self._spacing_pixels + 2 * self._border
        self._height_field_raw = np.zeros((rows, cols), dtype=np.int16)
        self._env_origins = np.zeros((self._num_rows, self._num_cols, 3), dtype=np.float64)
        self._terrain_type_grid = np.zeros((self._num_rows, self._num_cols), dtype=np.int64)
        self.curriculum_terrain()

    def crop(self, low, high):
        scale = self._horizontal_scale
        start = np.maximum(0, np.floor((low + self._border_size) / scale).astype(int))
        stop = np.minimum(self._height_field_raw.shape, np.ceil((high + self._border_size) / scale).astype(int) + 1)
        data = np.ascontiguousarray(self._height_field_raw[start[0]:stop[0], start[1]:stop[1]])
        if min(data.shape) < 2:
            raise ValueError(f"Reference route lies outside recorded terrain: {low}, {high}")
        verts, faces, _, _ = terrain_utils.convert_heightfield_to_trimesh(
            data, scale, self._vertical_scale, self._cfg.slope_treshold * self._cfg.scale_factor,
        )
        return verts, faces, start * scale - self._border_size


def mesh_checkpoint(episode):
    path = episode["meta"]["checkpoint"]
    if path is not None and Path(path).is_file():
        return Path(path).resolve()
    key = "low_platforms" if episode["terrain"].startswith("low_platforms") else episode["terrain"]
    return (TEACHER_REF.parent / f"{key}.pt").resolve()


def field_for_group(group, episodes, ckpt_cache):
    first = episodes[0]
    summary = json.loads((group / "recording_summary.json").read_text())
    n = int(summary["num_envs"])
    terrain = first["terrain"]
    seed = first["seed"]
    ckpt_path = mesh_checkpoint(first)
    if ckpt_path not in ckpt_cache:
        ckpt_cache[ckpt_path] = torch.load(ckpt_path, map_location="cpu", weights_only=True)["experiment_config"]
    cfg = core.configure(
        {"experiment_config": ckpt_cache[ckpt_path]}, Namespace(
            repo=REPO, terrain=terrain, num_envs=n, seed=seed, seconds=14.0,
            vx=0.5, friction_static=1.2, friction_dynamic=1.0,
        ),
    ).terrain.terrain_term
    pool = 6 if terrain == "stepping_stones_columns" else 8 if terrain in (
        "gap", "low_platforms", "low_platforms_single",
    ) else 7
    overrides = dict(num_rows=10, num_cols=math.ceil(n / pool), terrain_config={terrain: 1.0})
    if terrain == "gap":
        overrides.update(gap_size_max=0.60, gap_depth_range=[0.4, 1.0])
    if terrain.startswith("low_platforms"):
        overrides["spacing_size"] = 1.0
    # Collection can request a narrower level pool. This increases the number
    # of columns while preserving the RNG order of the earlier columns.
    width = int(cfg.terrain_width * cfg.scale_factor)
    spacing = overrides.get("spacing_size", cfg.spacing_size) * cfg.scale_factor
    last_spawn_y = max(episode["root_start"][1] for episode in episodes)
    last_column = round((last_spawn_y - 0.5 * width) / (width + spacing))
    overrides["num_cols"] = max(overrides["num_cols"], last_column + 1)
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        return RecordedHeightfield(replace(cfg, **overrides))
    finally:
        np.random.set_state(state)


class TerrainReplay:
    def __init__(self, library, groups_per_skill, shard, num_envs):
        self.num_envs = num_envs
        install_wave2_terrains()
        groups_by_kind = defaultdict(lambda: defaultdict(list))
        self.offset = np.zeros((len(library.episodes), 3), dtype=np.float32)
        flat = []
        for i, ep in enumerate(library.episodes):
            if ep["terrain"] == "flat":
                self.offset[i, :2] = np.array([-40.0, -40.0]) - ep["root_start"][:2]
                flat.append(i)
            else:
                groups_by_kind[(ep["terrain"], ep["source"])][Path(ep["path"]).parent].append(i)
        groups_by_skill = defaultdict(list)
        # Interleave source variants before cycling through their groups.
        for (terrain, source), groups in sorted(groups_by_kind.items()):
            groups_by_skill[terrain].append((source, sorted(groups.items())))
        chosen = []
        source_order = {"phase2_raw": 0, "dagger_r5": 1, "dagger_r4": 2,
                        "dagger_r2": 3, "dagger_r1": 4}
        for sources in groups_by_skill.values():
            sources.sort(key=lambda item: source_order.get(item[0], 5))
            ordered = [groups[i] for i in range(max(len(g) for _, g in sources))
                       for _, groups in sources if i < len(groups)]
            count = min(len(ordered), groups_per_skill)
            base_groups = next((g for name, g in sources if name == "phase2_raw"), [])
            subset = [base_groups[shard % len(base_groups)]] if base_groups else []
            for j in range(len(ordered)):
                if len(subset) == count:
                    break
                group = ordered[(shard * count + j) % len(ordered)]
                if all(group[0] != previous[0] for previous in subset):
                    subset.append(group)
            chosen.extend(subset)
        self.active_eps = flat + [i for _, ids in chosen for i in ids]
        self.chosen = chosen
        self.library = library
        print("Collision patch replay", len(chosen), "groups", len(self.active_eps),
              "episodes including", len(flat), "flat", flush=True)

    def add_meshes(self, sim):
        term = sim.terrain_manager.get_state("locomotion_terrain")

        def add(verts, faces, base):
            spec = gymapi.TriangleMeshParams()
            spec.nb_vertices, spec.nb_triangles = len(verts), len(faces)
            spec.static_friction, spec.dynamic_friction = 1.2, 1.0
            spec.restitution = term.restitution
            spec.transform.p = gymapi.Vec3(float(base[0]), float(base[1]), 0.0)
            sim.gym.add_triangle_mesh(
                sim.sim, np.ascontiguousarray(verts, dtype=np.float32).ravel(),
                np.ascontiguousarray(faces, dtype=np.uint32).ravel(), spec,
            )

        flat_extent = 64 + 16 * math.ceil(math.sqrt(self.num_envs))
        add([[-flat_extent, -64, 0], [-16, -64, 0], [-flat_extent, flat_extent, 0], [-16, flat_extent, 0]],
            [[0, 1, 2], [1, 3, 2]], (0, 0))
        ckpt_cache = {}
        patch = 0
        mesh_vertices, mesh_faces = [], []
        vertex_count = 0
        for group, ids in self.chosen:
            field = field_for_group(group, [self.library.episodes[i] for i in ids], ckpt_cache)
            for episode in ids:
                low, high = self.library.episodes[episode]["bounds"]
                verts, faces, old_base = field.crop(low - 1.4, high + 1.4)
                if (verts[:, :2].max(0) > 19.0).any():
                    raise ValueError(f"Route unexpectedly large for {group}")
                new_base = np.array([12 + 22 * (patch % 20), 12 + 22 * (patch // 20)])
                self.offset[episode, :2] = new_base - old_base
                verts[:, :2] += new_base
                mesh_vertices.append(verts)
                mesh_faces.append(faces + vertex_count)
                vertex_count += len(verts)
                patch += 1
                # Batch adjacent patches into static meshes. Hundreds of
                # individual PhysX mesh assets reserve much more GPU memory.
                if len(mesh_vertices) == 20:
                    add(np.concatenate(mesh_vertices), np.concatenate(mesh_faces), (0, 0))
                    mesh_vertices.clear()
                    mesh_faces.clear()
                    vertex_count = 0
        if mesh_vertices:
            add(np.concatenate(mesh_vertices), np.concatenate(mesh_faces), (0, 0))
        print(f"Added {patch} native terrain route patches plus the flat patch", flush=True)
