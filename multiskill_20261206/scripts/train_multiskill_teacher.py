from __future__ import annotations

import sys

REF_DIR = '/data/g1_stairs_work/ref_runtime'
HOLOSOMA_DIR = '/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma'
SCRIPTS_DIR = '/data/g1_stairs_work/multiskill_20261206/scripts'
for p in (SCRIPTS_DIR, HOLOSOMA_DIR, REF_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from holosoma.config_values.experiment import EXPERIMENT_REGISTRY
from holosoma.train_agent import main as holosoma_main
import rpl_training.config_values.registry  # noqa: F401
from rpl_training.config_values import experiment, terrain
from wave2_presets import register_wave2_experiments

terrain_stairs_down = terrain._falcon_expert_terrain(
    {'stairs_up': 0.0, 'stairs_down': 1.0},
    step_width_range=[0.25, 0.30],
)
g1_29dof_rpl_expert_stairs_down = experiment._falcon_expert(
    'g1_29dof_rpl_expert_stairs_down',
    training={'num_envs': 4096},
    terrain=terrain_stairs_down,
)
EXPERIMENT_REGISTRY.add('g1_29dof_rpl_expert_stairs_down', g1_29dof_rpl_expert_stairs_down)
register_wave2_experiments()

if __name__ == '__main__':
    holosoma_main()
