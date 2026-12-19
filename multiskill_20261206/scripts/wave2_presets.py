"""Wave 2 teacher presets: gap + 0.15-0.50 m legs-only low_platforms (v1 mixed + v2 single-tier).

Does not modify ref_runtime on disk; registers presets in Holosoma's
EXPERIMENT_REGISTRY and patches Terrain._low_platforms_terrain_func /
Terrain._low_platforms_single_terrain_func at import time.
"""
from __future__ import annotations

import sys
from copy import deepcopy
from dataclasses import replace

import numpy as np

REF_DIR = '/data/g1_stairs_work/ref_runtime'
HOLOSOMA_DIR = '/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma'
for p in (HOLOSOMA_DIR, REF_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from holosoma.config_values.experiment import EXPERIMENT_REGISTRY
from holosoma.simulator.shared.terrain import Terrain as _HolosomaTerrain
import rpl_training.config_values.registry  # noqa: F401
from rpl_training.config_values import experiment, reward as rpl_reward, terrain as rpl_terrain


def _build_platform_tile(self, terrain, difficulty: float, allow_two_tiers: bool) -> None:
    """Multi-height flat-topped rectangular platforms (0.15 m to 0.50 m) for bipedal ascent/descent."""
    h_max = 0.15 + 0.35 * float(np.clip(difficulty, 0.0, 1.0))
    n_tiers = 2 if (allow_two_tiers and difficulty > 0.35 and np.random.rand() < 0.6) else 1
    hs = terrain.horizontal_scale
    vs = terrain.vertical_scale
    cx, cy = terrain.length // 2, terrain.width // 2

    terrain.height_field_raw[:] = 0
    ascent_from_center = (np.random.rand() < 0.5)
    inner_half = int(max(1.0, self._cfg.platform_size * 0.5) / hs)
    tier1_half = inner_half + int(np.random.uniform(0.9, 1.4) / hs)
    tier2_half = tier1_half + int(np.random.uniform(0.9, 1.4) / hs)

    h_units = int(round(h_max / vs))
    if ascent_from_center:
        if n_tiers == 2:
            h1 = int(round((0.5 * h_max) / vs))
            terrain.height_field_raw[:] = h_units
            x1a, x1b = max(0, cx - tier1_half), min(terrain.length, cx + tier1_half)
            y1a, y1b = max(0, cy - tier1_half), min(terrain.width, cy + tier1_half)
            terrain.height_field_raw[x1a:x1b, y1a:y1b] = h1
        else:
            terrain.height_field_raw[:] = h_units
        x0a, x0b = max(0, cx - inner_half), min(terrain.length, cx + inner_half)
        y0a, y0b = max(0, cy - inner_half), min(terrain.width, cy + inner_half)
        terrain.height_field_raw[x0a:x0b, y0a:y0b] = 0
    else:
        if n_tiers == 2:
            h1 = int(round((0.5 * h_max) / vs))
            x1a, x1b = max(0, cx - tier2_half), min(terrain.length, cx + tier2_half)
            y1a, y1b = max(0, cy - tier2_half), min(terrain.width, cy + tier2_half)
            terrain.height_field_raw[x1a:x1b, y1a:y1b] = h1
        x0a, x0b = max(0, cx - tier1_half), min(terrain.length, cx + tier1_half)
        y0a, y0b = max(0, cy - tier1_half), min(terrain.width, cy + tier1_half)
        terrain.height_field_raw[x0a:x0b, y0a:y0b] = h_units


def _low_platforms_terrain_func(self, terrain, difficulty: float) -> None:
    _build_platform_tile(self, terrain, difficulty, allow_two_tiers=True)


def _low_platforms_single_terrain_func(self, terrain, difficulty: float) -> None:
    _build_platform_tile(self, terrain, difficulty, allow_two_tiers=False)


def install_wave2_terrains() -> None:
    if not hasattr(_HolosomaTerrain, '_low_platforms_terrain_func'):
        _HolosomaTerrain._low_platforms_terrain_func = _low_platforms_terrain_func
    if not hasattr(_HolosomaTerrain, '_low_platforms_single_terrain_func'):
        _HolosomaTerrain._low_platforms_single_terrain_func = _low_platforms_single_terrain_func


def _make_low_platforms_exp(name: str, terrain_key: str, reward_cfg) -> experiment.ExperimentConfig:
    base = rpl_terrain.terrain_locomotion_multi_falcon_expert.terrain_term
    plat_mix = {k: 0.0 for k in base.terrain_config}
    plat_mix[terrain_key] = 1.0
    plat_terrain = replace(
        rpl_terrain.terrain_locomotion_multi_falcon_expert,
        terrain_term=replace(
            base,
            terrain_config=plat_mix,
            spacing_size=1.0,
            raw_base_height_terrain_mask=[],
            spawn=replace(
                base.spawn,
                xy_offset_range=0.40,
                xy_offset_terrain_mask=[terrain_key],
                xy_offset_range_x_masked=[-0.40, 0.40],
                xy_offset_range_y_masked=[-0.40, 0.40],
            ),
        ),
    )
    plat_cmd = deepcopy(experiment.g1_29dof_rpl_expert.command)
    plat_loco = plat_cmd.setup_terms['locomotion_command'].params
    plat_loco['stand_prob_terrain'] = {**plat_loco.get('stand_prob_terrain', {}), terrain_key: 0.3}
    plat_loco['ang_vel_yaw_terrain_mask'] = [*plat_loco.get('ang_vel_yaw_terrain_mask', []), terrain_key]
    plat_loco['heading_terrain_mask'] = [*plat_loco.get('heading_terrain_mask', []), terrain_key]
    return experiment._falcon_expert(
        name,
        training={'num_envs': 4096},
        terrain=plat_terrain,
        command=plat_cmd,
        observation=experiment.g1_29dof_rpl_history_wolinvel_hm_noise,
        randomization=experiment.g1_29dof_rpl_randomization_expert_stairs,
        reward=reward_cfg,
    )


def register_wave2_experiments() -> None:
    install_wave2_terrains()

    # 1. Gap expert (0.10 - 0.60 m gaps using Holosoma native _gap_terrain_func)
    gap_base = rpl_terrain.terrain_locomotion_multi_falcon_expert.terrain_term
    gap_mix = {name: 0.0 for name in gap_base.terrain_config}
    gap_mix['gap'] = 1.0
    gap_terrain = replace(
        rpl_terrain.terrain_locomotion_multi_falcon_expert,
        terrain_term=replace(
            gap_base,
            terrain_config=gap_mix,
            spacing_size=1.0,
            gap_size_max=0.60,
            gap_depth_range=[0.4, 1.0],
            raw_base_height_terrain_mask=['gap'],
            spawn=replace(gap_base.spawn, xy_offset_range=0.25, xy_offset_terrain_mask=[]),
        ),
    )
    gap_cmd = deepcopy(experiment.g1_29dof_rpl_expert.command)
    gap_loco = gap_cmd.setup_terms['locomotion_command'].params
    gap_loco['stand_prob_terrain'] = {**gap_loco.get('stand_prob_terrain', {}), 'gap': 0.3}
    gap_reward = replace(
        experiment.g1_29dof_rpl_reward_expert_stones,
        terms={
            **experiment.g1_29dof_rpl_reward_expert_stones.terms,
            'penalty_feet_ori': replace(
                experiment.g1_29dof_rpl_reward_expert_stones.terms['penalty_feet_ori'],
                params={
                    **experiment.g1_29dof_rpl_reward_expert_stones.terms['penalty_feet_ori'].params,
                    'terrain_type_mask': [
                        *experiment.g1_29dof_rpl_reward_expert_stones.terms['penalty_feet_ori'].params.get('terrain_type_mask', []),
                        'gap',
                    ],
                },
            ),
        },
    )
    exp_gap = experiment._falcon_expert(
        'g1_29dof_rpl_expert_gap',
        training={'num_envs': 4096},
        terrain=gap_terrain,
        command=gap_cmd,
        observation=experiment.g1_29dof_rpl_history_wolinvel_hm_noise,
        randomization=experiment.g1_29dof_rpl_randomization_expert_stones,
        reward=gap_reward,
    )
    EXPERIMENT_REGISTRY.add('g1_29dof_rpl_expert_gap', exp_gap)

    # 2. Low Platforms v1 (mixed 1-tier & 2-tier 0.15-0.50 m)
    EXPERIMENT_REGISTRY.add(
        'g1_29dof_rpl_expert_low_platforms',
        _make_low_platforms_exp(
            'g1_29dof_rpl_expert_low_platforms',
            'low_platforms',
            experiment.g1_29dof_rpl_reward_expert_stairs,
        ),
    )

    # 3. Low Platforms v2 (single-tier direct 0.15-0.50 m step-up/down with stronger air-time & tracking)
    v2_reward = rpl_reward._falcon_expert_reward(
        {
            'penalty_feet_ori': -0.5,
            'penalty_stumble': -25.0,
            'penalty_contact_no_vel': -1.0,
            'feet_air_time': 2.0,
            'tracking_lin_vel_x': 6.5,
        }
    )
    EXPERIMENT_REGISTRY.add(
        'g1_29dof_rpl_expert_low_platforms_single',
        _make_low_platforms_exp(
            'g1_29dof_rpl_expert_low_platforms_single',
            'low_platforms_single',
            v2_reward,
        ),
    )

    # 4. Low Platforms v3 (multi-tier 1 & 2 tier 0.15-0.50 m with v2_reward)
    EXPERIMENT_REGISTRY.add(
        'g1_29dof_rpl_expert_low_platforms_v3',
        _make_low_platforms_exp(
            'g1_29dof_rpl_expert_low_platforms_v3',
            'low_platforms',
            v2_reward,
        ),
    )

    # 5. Stepping Stones v2 (warm-start fine-tune preset with 4096 envs)
    stones_v2 = experiment._falcon_expert(
        'g1_29dof_rpl_expert_stones_v2',
        training={'num_envs': 4096},
        terrain=replace(
            rpl_terrain.terrain_locomotion_falcon_expert_stones,
            terrain_term=replace(
                rpl_terrain.terrain_locomotion_falcon_expert_stones.terrain_term,
                num_rows=10,
                curriculum=True,
                max_init_terrain_level=6,
            ),
        ),
        observation=experiment.g1_29dof_rpl_history_wolinvel_hm_noise,
        randomization=experiment.g1_29dof_rpl_randomization_expert_stones,
        reward=experiment.g1_29dof_rpl_reward_expert_stones,
    )
    EXPERIMENT_REGISTRY.add('g1_29dof_rpl_expert_stones_v2', stones_v2)


if __name__ == '__main__':
    register_wave2_experiments()
    print('WAVE2_PRESETS:', [k for k in EXPERIMENT_REGISTRY.keys() if 'gap' in k or 'low_platforms' in k or 'stones_v2' in k])
