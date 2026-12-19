"""Stage 1: Strong Physics DR PPO Fine-Tuning for G1 Stairs Teachers."""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import replace
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REF_DIR = "/data/g1_stairs_work/ref_runtime"
HOLOSOMA_DIR = "/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma"
MULTI_SCRIPTS_DIR = "/data/g1_stairs_work/multiskill_20261206/scripts"
DR_SCRIPTS_DIR = "/data/g1_stairs_work/sim2real_dr_20261215/scripts"
for _p in (DR_SCRIPTS_DIR, MULTI_SCRIPTS_DIR, HOLOSOMA_DIR, REF_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from holosoma.config_types.experiment import ExperimentConfig
from holosoma.config_types.randomization import RandomizationTermCfg
from holosoma.config_types.reward import MultiAgentRewardTermCfg
from holosoma.config_values.experiment import EXPERIMENT_REGISTRY
import rpl_training.config_values.registry  # noqa: F401
from rpl_training.config_values import experiment, terrain

EXPECTED_TEACHER_SHA256 = "e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5"
PILOT100_CKPT = "/data/g1_stairs_work/sim2real_dr_20261215/teachers/sim2real_dr_20261215/20261216_034451-joint_stairs_dr_run2_pilot-locomotion/model_75097.pt"
EXPECTED_PILOT100_SHA256 = "1895ef767d5d019d05edbd62e183640797af5c2d706ab452ae3eea0e9424a97c"
R3_200_CKPT = "/data/g1_stairs_work/sim2real_dr_20261215/teachers/sim2real_dr_20261215/20261216_095644-joint_stairs_dr_run3_dr500-locomotion/model_75197.pt"
EXPECTED_R3_200_SHA256 = "0a6afd7fe022b2a7a08a7de37d695c2a1092f4d04cd9dda1035b91d67c04eb63"
TEACHER_BASE_DIR = "/data/g1_stairs_work/sim2real_dr_20261215/teachers"
ACCEPTED_CKPTS = {
    "g1_29dof_rpl_expert_stairs_down_dr": "/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stairs_down.pt",
    "g1_29dof_rpl_expert_stairs_up_dr": "/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stairs_up.pt",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_stairs_dr_experiment(name: str, terrain_mix: dict[str, float]) -> ExperimentConfig:
    """Build a strong-DR PPO fine-tuning ExperimentConfig for stairs_down or stairs_up."""
    stairs_terrain = terrain._falcon_expert_terrain(
        terrain_mix,
        step_width_range=[0.25, 0.30],
    )

    # Disable domain_rand_scale_curriculum & penalty_curriculum so full DR (including
    # 50 Hz delay [1, 2]) and full torque/vel limit penalties apply from iter 0 of fine-tuning.
    dr_curriculum = deepcopy(experiment.g1_29dof_rpl_curriculum_expert)
    dr_curriculum.setup_terms["domain_rand_scale_curriculum"].params["enabled"] = False
    dr_curriculum.setup_terms["penalty_curriculum"].params["enabled"] = False

    # Preserve friction_range=[-0.6, 1.0], randomize_base_com_startup=True,
    # height_measurements_xy_offset=True, and all reset/step terms from expert_stairs.
    dr_rand = deepcopy(experiment.g1_29dof_rpl_randomization_expert_stairs)
    st = dr_rand.setup_terms
    st["actuator_randomizer_state"].params.update(
        {
            "enable_pd_gain": True,
            "kp_range": [0.75, 1.10],
            "kd_range": [0.80, 1.25],
            "enable_rfi_lim": True,
            "rfi_lim_range": [0.5, 1.5],
        }
    )
    st["setup_torque_rfi"].params.update(
        {
            "enabled": True,
            "rfi_lim": 0.08,
        }
    )
    # Issue #1 fix: startup-safe deferred bias + reset reconstruction before randomize_dof_state.
    st["setup_dof_pos_bias"] = RandomizationTermCfg(
        func="dr_custom_terms:DeferredDofPosBiasRandomizer",
        params={"enabled": True, "dof_pos_bias_range": [-0.015, 0.015]},
    )
    # NOTE: ctrl_delay_step_range is in 50 Hz policy steps (20-40 ms), verified in joint_control.py.
    st["setup_action_delay_buffers"].params.update(
        {
            "enabled": True,
            "ctrl_delay_step_range": [1, 2],
            "upper_body_ctrl_delay": True,
            "lower_body_ctrl_delay": True,
        }
    )
    st["push_randomizer_state"].params.update(
        {
            "enabled": True,
            "push_interval_s": [5, 10],
            "max_push_vel": [0.45, 0.45],
        }
    )
    st["mass_randomizer"].params.update(
        {
            "enable_link_mass": True,
            "link_mass_range": [0.85, 1.25],
            "enable_base_mass": True,
            "added_mass_range": [-1.0, 4.0],
        }
    )

    # Issue #1 + #2 reset_terms fix:
    # - Prepend setup_dof_pos_bias before randomize_dof_state
    # - Explicitly pass enabled=True, rfi_lim=0.08 to configure_torque_rfi so reset_all() keeps RFI active
    rt = OrderedDict()
    rt["setup_dof_pos_bias"] = RandomizationTermCfg(
        func="dr_custom_terms:DeferredDofPosBiasRandomizer",
    )
    for k, v in dr_rand.reset_terms.items():
        if k == "setup_dof_pos_bias":
            continue
        if k == "configure_torque_rfi":
            rt[k] = replace(v, params={"enabled": True, "rfi_lim": 0.08})
        else:
            rt[k] = v
    dr_rand = replace(dr_rand, reset_terms=dict(rt))

    base_reward = experiment.g1_29dof_rpl_reward_expert_stairs
    terms = dict(base_reward.terms)
    terms["limits_lower_body_dof_vel"] = replace(
        terms["limits_lower_body_dof_vel"],
        weight=-2.0,
    )
    # Issue #4 fix: soft lower-body leg velocity penalty starting at 14.5 rad/s.
    terms["limits_lower_body_dof_vel_soft"] = MultiAgentRewardTermCfg(
        func="dr_custom_terms:limits_lower_body_dof_vel_soft",
        weight=-0.5,
        params={"vel_threshold": 14.5, "max_excess": 4.0},
        tags=["penalty_curriculum"],
        ma_reward_group="lower_body",
    )
    terms["limits_lower_body_torque"] = replace(
        terms["limits_lower_body_torque"],
        weight=-0.05,
        params={**terms["limits_lower_body_torque"].params, "torque_softness": 0.85},
    )
    terms["penalty_feet_contact_forces"] = replace(
        terms["penalty_feet_contact_forces"],
        weight=-0.02,
    )
    dr_reward = replace(base_reward, terms=terms)

    short_name = "stairs_down_dr" if terrain_mix.get("stairs_down", 0.0) >= 0.5 else "stairs_up_dr"
    default_ckpt = ACCEPTED_CKPTS.get(name, ACCEPTED_CKPTS["g1_29dof_rpl_expert_stairs_down_dr"])
    pinned_algo = replace(
        experiment.g1_29dof_rpl_expert.algo,
        config=replace(
            experiment.g1_29dof_rpl_expert.algo.config,
            num_learning_iterations=1000,
            save_interval=250,
        ),
    )
    pinned_logger = replace(
        experiment.g1_29dof_rpl_expert.logger,
        base_dir=TEACHER_BASE_DIR,
    )

    exp = experiment._falcon_expert(
        name,
        training={
            "num_envs": 4096,
            "project": "sim2real_dr_20261215",
            "checkpoint": default_ckpt,
        },
        algo=pinned_algo,
        logger=pinned_logger,
        terrain=stairs_terrain,
        observation=experiment.g1_29dof_rpl_history_wolinvel,
        curriculum=dr_curriculum,
        randomization=dr_rand,
        reward=dr_reward,
    )
    return replace(exp, training=replace(exp.training, name=short_name))


ANKLE4_DOF_NAMES = (
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
)


def build_run2_joint_stairs_experiment(
    *,
    stage: str = "pilot100",
    iterations: int | None = None,
    start_ckpt_override: str | None = None,
) -> ExperimentConfig:
    """Build Stage 1 Run 2 joint up/down stairs teacher ExperimentConfig."""
    if stage not in (
        "pilot100",
        "pilot1b",
        "dr500",
        "dr500_r3",
        "dr500_r3a_ctrl320",
        "dr500_r3a_tail415",
        "dr500_r3b_ctrl",
        "dr500_r3b_nonfoot",
        "dr500_r3c_ee_off",
        "dr500_r3c_ee_on",
    ):
        raise ValueError(f"Unsupported stage: {stage!r}")
    is_r3_family = stage in (
        "dr500_r3",
        "dr500_r3a_ctrl320",
        "dr500_r3a_tail415",
        "dr500_r3b_ctrl",
        "dr500_r3b_nonfoot",
        "dr500_r3c_ee_off",
        "dr500_r3c_ee_on",
    )
    is_r3a_stage = stage in (
        "dr500_r3a_ctrl320",
        "dr500_r3a_tail415",
        "dr500_r3b_ctrl",
        "dr500_r3b_nonfoot",
        "dr500_r3c_ee_off",
        "dr500_r3c_ee_on",
    )

    stairs_terrain = terrain._falcon_expert_terrain(
        {"stairs_up": 0.50, "stairs_down": 0.50},
        step_width_range=[0.25, 0.30],
    )
    stairs_terrain = replace(
        stairs_terrain,
        terrain_term=replace(
            stairs_terrain.terrain_term,
            curriculum=True,
            max_init_terrain_level=7,
        ),
    )

    # Explicitly disable all four inherited scaling/penalty/DR curricula so command & force scales stay 1.0.
    dr_curriculum = deepcopy(experiment.g1_29dof_rpl_curriculum_expert)
    for cname in (
        "command_scale_curriculum",
        "force_scale_curriculum",
        "domain_rand_scale_curriculum",
        "penalty_curriculum",
    ):
        if cname in dr_curriculum.setup_terms:
            dr_curriculum.setup_terms[cname].params["enabled"] = False

    dr_rand = deepcopy(experiment.g1_29dof_rpl_randomization_expert_stairs)
    st = dr_rand.setup_terms
    if stage == "dr500" or is_r3_family:
        st["actuator_randomizer_state"].params.update(
            {
                "enable_pd_gain": False,
                "kp_range": [1.0, 1.0],
                "kd_range": [1.0, 1.0],
                "enable_rfi_lim": False,
                "rfi_lim_range": [1.0, 1.0],
            }
        )
        st["setup_torque_rfi"].params.update({"enabled": True, "rfi_lim": 0.08})
        st["setup_dof_pos_bias"].params.update({"enabled": False})
        st["setup_action_delay_buffers"].params.update(
            {
                "enabled": False,
                "ctrl_delay_step_range": [0, 0],
                "upper_body_ctrl_delay": False,
                "lower_body_ctrl_delay": False,
            }
        )
        st["push_randomizer_state"].params.update({"enabled": False})
        st.pop("mass_randomizer", None)
        st["cohort_mass_randomizer"] = RandomizationTermCfg(
            func="dr_custom_terms:randomize_cohort_mass_startup",
            params={"base_mass_body_name": "pelvis", "enabled": True},
        )
        st["correlated_cohort_dr"] = RandomizationTermCfg(
            func="dr_custom_terms:CorrelatedHarshCohortRandomizer",
            params={
                "enabled": True,
                "rfi_lim": 0.08,
                "clean_delay_ticks": 10,
                "moderate_delay_choices": [10, 15],
                "harsh_delay_choices": [15, 20],
            },
        )
        rt = OrderedDict()
        for k, v in dr_rand.reset_terms.items():
            if k in (
                "setup_dof_pos_bias",
                "actuator_randomizer_state",
                "push_randomizer_state",
                "randomize_push_schedule",
                "randomize_action_delay",
                "configure_torque_rfi",
            ):
                continue
            rt[k] = v
        rt["correlated_cohort_dr"] = RandomizationTermCfg(
            func="dr_custom_terms:CorrelatedHarshCohortRandomizer",
        )
        step_t = OrderedDict()
        step_t["correlated_cohort_dr"] = RandomizationTermCfg(
            func="dr_custom_terms:CorrelatedHarshCohortRandomizer",
        )
        dr_rand = replace(dr_rand, setup_terms=dict(st), reset_terms=dict(rt), step_terms=dict(step_t))
    else:
        st["actuator_randomizer_state"].params.update(
            {
                "enable_pd_gain": False,
                "kp_range": [0.9, 1.1],
                "kd_range": [0.9, 1.1],
                "enable_rfi_lim": False,
                "rfi_lim_range": [0.5, 1.5],
            }
        )
        st["setup_torque_rfi"].params.update({"enabled": False, "rfi_lim": 0.0})
        st["setup_dof_pos_bias"].params.update({"enabled": False})
        st["setup_action_delay_buffers"].params.update(
            {
                "enabled": True,
                "ctrl_delay_step_range": [0, 1],
                "upper_body_ctrl_delay": True,
                "lower_body_ctrl_delay": True,
            }
        )
        st["push_randomizer_state"].params.update({"enabled": False})
        st["mass_randomizer"].params.update(
            {
                "enable_link_mass": True,
                "link_mass_range": [0.9, 1.2],
                "enable_base_mass": True,
                "added_mass_range": [-1.0, 3.0],
            }
        )
        rt = OrderedDict()
        for k, v in dr_rand.reset_terms.items():
            if k == "setup_dof_pos_bias":
                continue
            if k == "configure_torque_rfi":
                rt[k] = replace(v, params={"enabled": False, "rfi_lim": 0.0})
            else:
                rt[k] = v
        dr_rand = replace(dr_rand, reset_terms=dict(rt))

    # Run 2 rewards: reinforce heading & y/wz tracking, gentle ankle-only soft velocity & leg12 hard limit.
    base_reward = experiment.g1_29dof_rpl_reward_expert_stairs
    terms = dict(base_reward.terms)
    terms["tracking_lin_vel_x"] = replace(terms["tracking_lin_vel_x"], weight=6.0)
    terms["tracking_lin_vel_y"] = replace(terms["tracking_lin_vel_y"], weight=2.0)
    terms["tracking_ang_vel"] = replace(terms["tracking_ang_vel"], weight=5.0)
    terms["tracking_heading"] = replace(
        terms["tracking_heading"],
        weight=2.0,
        params={
            **dict(terms["tracking_heading"].params or {}),
            "terrain_type_mask": ["stepping_stones_columns", "stairs_up", "stairs_down"],
        },
    )
    terms["terrain_progress"] = replace(terms["terrain_progress"], weight=2.0)
    terms["limits_lower_body_dof_vel"] = MultiAgentRewardTermCfg(
        func="dr_custom_terms:limits_leg12_dof_vel",
        weight=-0.25,
        params={},
        tags=["penalty_curriculum"],
        ma_reward_group="lower_body",
    )
    if is_r3_family:
        terms["tracking_lin_vel_x"] = replace(terms["tracking_lin_vel_x"], weight=6.5)
        terms["tracking_lin_vel_y"] = replace(terms["tracking_lin_vel_y"], weight=2.5)
        terms["tracking_heading"] = replace(
            terms["tracking_heading"],
            weight=4.0,
            params={
                "tracking_sigma": 0.10,
                "terrain_type_mask": ["stairs_up", "stairs_down"],
            },
        )
        terms["penalty_lateral_drift"] = MultiAgentRewardTermCfg(
            func="dr_custom_terms:penalty_lateral_drift",
            weight=-1.5,
            params={"deadband_m": 0.5, "max_excess_m": 4.0},
            tags=["penalty_curriculum"],
            ma_reward_group="lower_body",
        )
        terms["limits_lower_body_dof_vel_soft"] = MultiAgentRewardTermCfg(
            func="dr_custom_terms:limits_lower_body_dof_vel_soft",
            weight=-0.08,
            params={
                "vel_threshold": 14.5,
                "max_excess": 8.0,
                "joint_names": list(ANKLE4_DOF_NAMES),
                "use_substep_mean": True,
            },
            tags=["penalty_curriculum"],
            ma_reward_group="lower_body",
        )
        terms["limits_hip_knee_dof_vel_soft"] = MultiAgentRewardTermCfg(
            func="dr_custom_terms:limits_hip_knee_dof_vel_soft",
            weight=-2.0,
            params={
                "vel_threshold": 13.0,
                "max_excess": 10.0,
                "quad_coef": 0.5,
            },
            tags=["penalty_curriculum"],
            ma_reward_group="lower_body",
        )
        terms["limits_lower_body_torque_substep"] = MultiAgentRewardTermCfg(
            func="dr_custom_terms:limits_lower_body_torque_substep",
            weight=-1.5,
            params={"torque_softness": 0.80, "quad_coef": 2.0},
            tags=["penalty_curriculum"],
            ma_reward_group="lower_body",
        )
        if stage == "dr500_r3a_tail415":
            terms["penalty_feet_contact_forces_substep"] = MultiAgentRewardTermCfg(
                func="dr_custom_terms:penalty_feet_contact_forces_substep_tail",
                weight=-2.5,
                params={"threshold": 415.0, "scale": 60.0},
                tags=["penalty_curriculum"],
                ma_reward_group="lower_body",
            )
        else:
            terms["penalty_feet_contact_forces_substep"] = MultiAgentRewardTermCfg(
                func="dr_custom_terms:penalty_feet_contact_forces_substep",
                weight=-0.025,
                params={"max_contact_force": 320.0},
                tags=["penalty_curriculum"],
                ma_reward_group="lower_body",
            )
        if stage in ("dr500_r3b_ctrl", "dr500_r3b_nonfoot", "dr500_r3c_ee_off", "dr500_r3c_ee_on"):
            # Serialized weight stays 0.0 so saved checkpoints remain cleanly loadable by unmodified eval/diag
            # scripts that do not install the training 500 Hz non-foot substep hook; training activates
            # weight=-3.0 in RewardManager strictly after attaching the substep capture hook.
            terms["penalty_nonfoot_contact_substep"] = MultiAgentRewardTermCfg(
                func="dr_custom_terms:penalty_nonfoot_contact_substep",
                weight=0.0,
                params={
                    "deadband_n": 5.0,
                    "impulse_scale_ns": 12.0,
                    "knee_shin_weight": 1.0,
                    "core_upper_weight": 2.0,
                },
                tags=["penalty_curriculum"],
                ma_reward_group="lower_body",
            )
        if stage == "dr500_r3b_ctrl":
            default_iters, default_save, actor_lr, critic_lr_cfg, entropy_coef, exp_name, run_name, start_ckpt = (
                100,
                50,
                1.0e-5,
                3.0e-5,
                0.0,
                "g1_29dof_rpl_expert_joint_stairs_dr_run3b_ctrl",
                "joint_stairs_dr_run3b_ctrl",
                start_ckpt_override or R3_200_CKPT,
            )
        elif stage == "dr500_r3b_nonfoot":
            default_iters, default_save, actor_lr, critic_lr_cfg, entropy_coef, exp_name, run_name, start_ckpt = (
                100,
                50,
                1.0e-5,
                3.0e-5,
                0.0,
                "g1_29dof_rpl_expert_joint_stairs_dr_run3b_nonfoot",
                "joint_stairs_dr_run3b_nonfoot",
                start_ckpt_override or R3_200_CKPT,
            )
        elif stage == "dr500_r3c_ee_off":
            default_iters, default_save, actor_lr, critic_lr_cfg, entropy_coef, exp_name, run_name, start_ckpt = (
                100,
                50,
                1.0e-5,
                3.0e-5,
                0.0,
                "g1_29dof_rpl_expert_joint_stairs_dr_run3c_ee_off",
                "joint_stairs_dr_run3c_ee_off",
                start_ckpt_override or R3_200_CKPT,
            )
        elif stage == "dr500_r3c_ee_on":
            default_iters, default_save, actor_lr, critic_lr_cfg, entropy_coef, exp_name, run_name, start_ckpt = (
                100,
                50,
                1.0e-5,
                3.0e-5,
                0.0,
                "g1_29dof_rpl_expert_joint_stairs_dr_run3c_ee_on",
                "joint_stairs_dr_run3c_ee_on",
                start_ckpt_override or R3_200_CKPT,
            )
        elif stage == "dr500_r3a_ctrl320":
            default_iters, default_save, actor_lr, critic_lr_cfg, entropy_coef, exp_name, run_name, start_ckpt = (
                100,
                50,
                1.0e-5,
                3.0e-5,
                0.0,
                "g1_29dof_rpl_expert_joint_stairs_dr_run3a_ctrl320",
                "joint_stairs_dr_run3a_ctrl320",
                start_ckpt_override or R3_200_CKPT,
            )
        elif stage == "dr500_r3a_tail415":
            default_iters, default_save, actor_lr, critic_lr_cfg, entropy_coef, exp_name, run_name, start_ckpt = (
                100,
                50,
                1.0e-5,
                3.0e-5,
                0.0,
                "g1_29dof_rpl_expert_joint_stairs_dr_run3a_tail415",
                "joint_stairs_dr_run3a_tail415",
                start_ckpt_override or R3_200_CKPT,
            )
        else:
            default_iters, default_save, actor_lr, critic_lr_cfg, entropy_coef, exp_name, run_name, start_ckpt = (
                400,
                100,
                2.0e-5,
                5.0e-5,
                0.0,
                "g1_29dof_rpl_expert_joint_stairs_dr_run3_dr500",
                "joint_stairs_dr_run3_dr500",
                start_ckpt_override or ACCEPTED_CKPTS["g1_29dof_rpl_expert_stairs_down_dr"],
            )
    elif stage == "dr500":
        terms["limits_lower_body_dof_vel_soft"] = MultiAgentRewardTermCfg(
            func="dr_custom_terms:limits_lower_body_dof_vel_soft",
            weight=-0.08,
            params={
                "vel_threshold": 14.5,
                "max_excess": 8.0,
                "joint_names": list(ANKLE4_DOF_NAMES),
                "use_substep_mean": True,
            },
            tags=["penalty_curriculum"],
            ma_reward_group="lower_body",
        )
        terms["limits_hip_knee_dof_vel_soft"] = MultiAgentRewardTermCfg(
            func="dr_custom_terms:limits_hip_knee_dof_vel_soft",
            weight=-0.15,
            params={
                "vel_threshold": 14.0,
                "max_excess": 8.0,
            },
            tags=["penalty_curriculum"],
            ma_reward_group="lower_body",
        )
        default_iters, default_save, actor_lr, entropy_coef, exp_name, run_name, start_ckpt = (
            600,
            100,
            2.0e-5,
            0.002,
            "g1_29dof_rpl_expert_joint_stairs_dr_run2_dr500",
            "joint_stairs_dr_run2_dr500",
            start_ckpt_override or ACCEPTED_CKPTS["g1_29dof_rpl_expert_stairs_down_dr"],
        )
    elif stage == "pilot1b":
        terms["limits_lower_body_dof_vel_soft"] = MultiAgentRewardTermCfg(
            func="dr_custom_terms:limits_lower_body_dof_vel_soft",
            weight=-0.25,
            params={
                "vel_threshold": 14.0,
                "max_excess": 12.0,
                "joint_names": list(ANKLE4_DOF_NAMES),
                "use_substep_mean": True,
            },
            tags=["penalty_curriculum"],
            ma_reward_group="lower_body",
        )
        terms["limits_hip_knee_dof_vel_soft"] = MultiAgentRewardTermCfg(
            func="dr_custom_terms:limits_hip_knee_dof_vel_soft",
            weight=-0.10,
            params={
                "vel_threshold": 14.0,
                "max_excess": 8.0,
            },
            tags=["penalty_curriculum"],
            ma_reward_group="lower_body",
        )
        default_iters, default_save, actor_lr, entropy_coef, exp_name, run_name, start_ckpt = (
            150,
            50,
            2.0e-5,
            0.0,
            "g1_29dof_rpl_expert_joint_stairs_dr_run2_pilot1b",
            "joint_stairs_dr_run2_pilot1b",
            PILOT100_CKPT,
        )
    else:
        terms["limits_lower_body_dof_vel_soft"] = MultiAgentRewardTermCfg(
            func="dr_custom_terms:limits_lower_body_dof_vel_soft",
            weight=-0.15,
            params={
                "vel_threshold": 14.5,
                "max_excess": 4.0,
                "joint_names": list(ANKLE4_DOF_NAMES),
            },
            tags=["penalty_curriculum"],
            ma_reward_group="lower_body",
        )
        default_iters, default_save, actor_lr, entropy_coef, exp_name, run_name, start_ckpt = (
            100,
            25,
            1.0e-5,
            0.0,
            "g1_29dof_rpl_expert_joint_stairs_dr_run2_pilot",
            "joint_stairs_dr_run2_pilot",
            ACCEPTED_CKPTS["g1_29dof_rpl_expert_stairs_down_dr"],
        )

    if is_r3_family:
        terms["limits_lower_body_torque"] = replace(
            terms["limits_lower_body_torque"],
            weight=0.0,
            params={**dict(terms["limits_lower_body_torque"].params or {}), "torque_softness": 0.85},
        )
        terms["penalty_feet_contact_forces"] = replace(
            terms["penalty_feet_contact_forces"],
            weight=0.0,
        )
    else:
        terms["limits_lower_body_torque"] = replace(
            terms["limits_lower_body_torque"],
            weight=-0.04 if stage == "dr500" else -0.02,
            params={**dict(terms["limits_lower_body_torque"].params or {}), "torque_softness": 0.85},
        )
        terms["penalty_feet_contact_forces"] = replace(
            terms["penalty_feet_contact_forces"],
            weight=-0.015 if stage == "dr500" else -0.01,
        )
    dr_reward = replace(base_reward, terms=terms)

    total_iters = int(iterations if iterations is not None else default_iters)
    pinned_algo = replace(
        experiment.g1_29dof_rpl_expert.algo,
        config=replace(
            experiment.g1_29dof_rpl_expert.algo.config,
            load_optimizer=True,
            schedule="fixed",
            entropy_coef=float(entropy_coef),
            use_symmetry=True,
            actor_learning_rate=actor_lr,
            critic_learning_rate=critic_lr_cfg if is_r3_family else 5.0e-5,
            num_learning_iterations=total_iters,
            save_interval=default_save,
        ),
    )
    pinned_logger = replace(
        experiment.g1_29dof_rpl_expert.logger,
        base_dir=TEACHER_BASE_DIR,
    )

    simulator_cfg = experiment.g1_29dof_rpl_expert.simulator
    if stage == "dr500" or is_r3_family:
        simulator_cfg = replace(
            simulator_cfg,
            config=replace(
                simulator_cfg.config,
                sim=replace(simulator_cfg.config.sim, fps=500, control_decimation=10),
            ),
        )
    command_cfg = deepcopy(experiment.g1_29dof_rpl_expert.command)
    if is_r3_family:
        lp = dict(command_cfg.setup_terms["locomotion_command"].params or {})
        cr = dict(lp.get("command_ranges") or {})
        cr["lin_vel_x"] = [0.30, 0.70]
        cr["lin_vel_y"] = [0.0, 0.0]
        cr["ang_vel_yaw"] = [0.0, 0.0]
        cr["heading"] = [0.0, 0.0]
        lp["command_ranges"] = cr
        lp["heading_p_gain"] = 0.0
        lp["stand_prob"] = 0.08
        lp["stand_prob_terrain"] = {"stairs_up": 0.08, "stairs_down": 0.08}
        lp["falcon_stance_resample"] = False
        lp["lin_vel_x_terrain_ranges"] = None
        command_cfg.setup_terms["locomotion_command"] = replace(
            command_cfg.setup_terms["locomotion_command"],
            params=lp,
        )
    train_dict = {
        "num_envs": 4096,
        "project": "sim2real_dr_20261215",
        "checkpoint": start_ckpt,
    }
    if is_r3a_stage:
        train_dict["seed"] = 20261215
    exp = experiment._falcon_expert(
        exp_name,
        training=train_dict,
        algo=pinned_algo,
        simulator=simulator_cfg,
        logger=pinned_logger,
        terrain=stairs_terrain,
        observation=experiment.g1_29dof_rpl_history_wolinvel,
        command=command_cfg,
        curriculum=dr_curriculum,
        randomization=dr_rand,
        reward=dr_reward,
    )
    return replace(exp, training=replace(exp.training, name=run_name))


def _build_stratified_terrain_levels(num_envs: int, device: Any) -> Any:
    """Build exact 25/40/25/10% stratified terrain levels across levels 0..9."""
    import torch

    n02 = int(round(0.25 * num_envs))
    n35 = int(round(0.40 * num_envs))
    n67 = int(round(0.25 * num_envs))
    n89 = max(0, num_envs - (n02 + n35 + n67))

    def _spread(levels_pool: list[int], count: int) -> list[int]:
        if count <= 0:
            return []
        return [levels_pool[i % len(levels_pool)] for i in range(count)]

    vals = (
        _spread([0, 1, 2], n02)
        + _spread([3, 4, 5], n35)
        + _spread([6, 7], n67)
        + _spread([8, 9], n89)
    )
    rng = torch.Generator(device="cpu").manual_seed(20261216)
    perm = torch.randperm(len(vals), generator=rng)
    return torch.tensor(vals, dtype=torch.long)[perm].to(device=device)


def install_training_substep_delay_wrapper(default_delay_ticks: int = 10, max_delay_ticks: int = 20) -> None:
    """Install per-env 500 Hz substep FIFO delay wrapper on JointPositionActionTerm for training."""
    import torch
    from holosoma.managers.action.terms.joint_control import JointPositionActionTerm

    orig_process = getattr(JointPositionActionTerm, "_orig_dr_train_process", JointPositionActionTerm.process_actions)
    orig_apply = getattr(JointPositionActionTerm, "_orig_dr_train_apply", JointPositionActionTerm.apply_actions)
    orig_reset = getattr(JointPositionActionTerm, "_orig_dr_train_reset", JointPositionActionTerm.reset)
    JointPositionActionTerm._orig_dr_train_process = orig_process
    JointPositionActionTerm._orig_dr_train_apply = orig_apply
    JointPositionActionTerm._orig_dr_train_reset = orig_reset

    def _ensure_train_buffers(self) -> None:
        if getattr(self, "_substep_history", None) is None:
            dev = self.env.device
            n_envs = int(self.env.num_envs)
            self._substep_history = torch.zeros(
                n_envs, int(max_delay_ticks) + 1, self._action_dim, dtype=torch.float32, device=dev
            )
            self._substep_delay_steps = torch.full(
                (n_envs,), int(default_delay_ticks), dtype=torch.long, device=dev
            )
            self._substep_env_ids = torch.arange(n_envs, dtype=torch.long, device=dev)

    def delayed_process(self, actions: torch.Tensor) -> None:
        orig_process(self, actions)
        _ensure_train_buffers(self)
        self._substep_target = self._actions_after_delay.clone()
        self.env._substep_ff_cursor = 0
        nf_buf = getattr(self.env, "_substep_nonfoot_norm_excess_sum", None)
        if nf_buf is not None:
            nf_buf.zero_()
            self.env._substep_nonfoot_count = 0

    def delayed_apply(self) -> None:
        _ensure_train_buffers(self)
        if hasattr(self, "_substep_target"):
            self._substep_history[:, 1:] = self._substep_history[:, :-1].clone()
            self._substep_history[:, 0] = self._substep_target
            d = torch.clamp(self._substep_delay_steps, 0, int(max_delay_ticks))
            delayed = self._substep_history[self._substep_env_ids, d]
            self._actions_after_delay.copy_(delayed)
        orig_apply(self)

    def delayed_reset(self, env_ids=None) -> None:
        orig_reset(self, env_ids)
        _ensure_train_buffers(self)
        if env_ids is None:
            self._substep_history.zero_()
        else:
            self._substep_history[env_ids] = 0.0

    JointPositionActionTerm.process_actions = delayed_process
    JointPositionActionTerm.apply_actions = delayed_apply
    JointPositionActionTerm.reset = delayed_reset


def install_relative_checkpoint_patch(
    *,
    save_deltas: tuple[int, ...] | None = None,
    run2_controls: bool = False,
    preflight_only: bool = False,
    actor_lr_lower: float = 1.0e-5,
    actor_lr_upper: float = 5.0e-6,
    critic_lr: float = 5.0e-5,
    ankle_scale_ramp: bool = True,
    dr500_schedule: bool = False,
    dr500_r3_schedule: bool = False,
    fixed_full_dr_alpha: bool = False,
    enable_nonfoot_substep_hook: bool = False,
    nonfoot_train_weight: float = 0.0,
    enable_reset_ee_mask: bool = False,
    enable_ee_reset_telemetry: bool = False,
) -> None:
    """Patch PPOMultiActorCritic.__init__/learn for relative checkpointing and Run 2/3 controls."""
    from holosoma.agents.ppo.ppo_ma import PPOMultiActorCritic

    def _reset_nf_stats(nf_stats: dict[str, Any], collect_samples: bool = False) -> None:
        nf_stats.clear()
        nf_stats.update(
            {
                "ticks": 0,
                "env_ticks": 0,
                "nonzero_ticks": 0,
                "term_ticks": 0,
                "fall_ticks": 0,
                "timeout_ticks": 0,
                "term_nonzero_ticks": 0,
                "sum_J_weighted": 0.0,
                "sum_J_knee_shin": 0.0,
                "sum_J_core_upper": 0.0,
                "sum_raw_pen": 0.0,
                "max_J_weighted": 0.0,
                "max_raw_pen": 0.0,
                "sum_lb_rew": 0.0,
                "sum_lb_rew_abs": 0.0,
                "collect_samples": bool(collect_samples),
                "j_samples": [] if collect_samples else None,
                "p_samples": [] if collect_samples else None,
            }
        )

    def _reset_ee_stats(es: dict[str, Any]) -> None:
        es["steps"] = 0
        es["masked_envs_total"] = 0
        es["bad_F_dist_gt_2m_total"] = 0
        es["tau_vs_root_max_Nm"] = 0.0
        es["mask_remaining_max"] = 0
        es["masked_F_max_N"] = 0.0
        es["masked_obs_max_N"] = 0.0
        es["unmasked_F_nonzero_hands"] = 0
        es["unmasked_total_hands"] = 0

    def _ensure_env_substep_hooks(env: Any, dev: Any) -> None:
        import torch

        if not run2_controls:
            return
        nf_groups = getattr(env, "_r3b_nf_groups", None)
        if enable_nonfoot_substep_hook and nf_groups is None:
            from dr_custom_terms import penalty_nonfoot_contact_substep, resolve_nonfoot_body_groups

            nf_term_cfg = env.reward_manager.cfg.terms.get("penalty_nonfoot_contact_substep")
            nf_params = dict((nf_term_cfg.params if nf_term_cfg is not None else None) or {})
            nf_deadband = float(nf_params.get("deadband_n", 5.0))
            nf_scale = float(nf_params.get("impulse_scale_ns", 12.0))
            nf_w_ks = float(nf_params.get("knee_shin_weight", 1.0))
            nf_w_cu = float(nf_params.get("core_upper_weight", 2.0))
            nf_groups = resolve_nonfoot_body_groups(env, nf_w_ks, nf_w_cu)
            env._r3b_nf_groups = nf_groups
            env._r3b_nf_term_cfg = nf_term_cfg
            env._substep_nonfoot_norm_excess_sum = torch.zeros(
                (int(env.num_envs), len(nf_groups["nonfoot_indices"])),
                dtype=torch.float32,
                device=dev,
            )
            env._substep_nonfoot_deadband_n = nf_deadband
            env._substep_nonfoot_count = 0
            nf_stats: dict[str, Any] = {}
            _reset_nf_stats(nf_stats, collect_samples=False)
            env._r3b_nf_stats = nf_stats

            if not getattr(env, "_r3b_nf_rew_wrapped", False):
                rm = env.reward_manager
                if abs(float(nonfoot_train_weight)) > 0.0:
                    if nf_term_cfg is None:
                        raise RuntimeError("Missing penalty_nonfoot_contact_substep cfg")
                    if "penalty_nonfoot_contact_substep" not in rm._term_names:
                        nf_func = rm._resolve_function(nf_term_cfg.func)
                        active_nf_cfg = replace(nf_term_cfg, weight=float(nonfoot_train_weight))
                        rm._term_funcs["penalty_nonfoot_contact_substep"] = nf_func
                        rm._term_names.append("penalty_nonfoot_contact_substep")
                        rm._term_cfgs.append(active_nf_cfg)
                        rm._episode_sums["penalty_nonfoot_contact_substep"] = torch.zeros(
                            env.num_envs, dtype=torch.float, device=rm.device
                        )
                        rm._episode_sums_raw["penalty_nonfoot_contact_substep"] = torch.zeros(
                            env.num_envs, dtype=torch.float, device=rm.device
                        )
                    env._r3b_nf_activated_before_first_reset = True
                else:
                    env._r3b_nf_activated_before_first_reset = False

                orig_compute_reward = env._compute_reward
                nf_in_rm = "penalty_nonfoot_contact_substep" in rm._term_names
                if abs(float(nonfoot_train_weight)) == 0.0:
                    assert not nf_in_rm, "control term with train weight 0.0 should not be active in RewardManager"
                else:
                    assert nf_in_rm, "non-zero penalty_nonfoot_contact_substep missing from RewardManager"
                    assert abs(float(rm.get_term_cfg("penalty_nonfoot_contact_substep").weight) - float(nonfoot_train_weight)) < 1e-9

                def wrapped_compute_reward():
                    orig_compute_reward()
                    if not nf_in_rm:
                        with torch.no_grad():
                            penalty_nonfoot_contact_substep(
                                env,
                                deadband_n=nf_deadband,
                                impulse_scale_ns=nf_scale,
                                knee_shin_weight=nf_w_ks,
                                core_upper_weight=nf_w_cu,
                            )
                    j_w = env._last_nonfoot_J_weighted
                    raw_p = env._last_nonfoot_pen_raw
                    j_ks = env._last_nonfoot_J_knee_shin
                    j_cu = env._last_nonfoot_J_core_upper
                    if not (torch.isfinite(j_w).all() and torch.isfinite(raw_p).all()):
                        raise RuntimeError("Non-finite value detected in penalty_nonfoot_contact_substep")
                    t_mask = env.reset_buf > 0
                    to_mask = env.time_out_buf > 0
                    fall_mask = t_mask & (~to_mask)
                    lb_rew = env.extras["rewards_ma"]["lower_body"]
                    nf_stats["ticks"] += 1
                    nf_stats["env_ticks"] += int(j_w.numel())
                    nf_stats["nonzero_ticks"] += int((j_w > 0.0).sum().item())
                    nf_stats["term_ticks"] += int(t_mask.sum().item())
                    nf_stats["fall_ticks"] += int(fall_mask.sum().item())
                    nf_stats["timeout_ticks"] += int(to_mask.sum().item())
                    nf_stats["term_nonzero_ticks"] += int(((j_w > 0.0) & t_mask).sum().item())
                    nf_stats["sum_J_weighted"] += float(j_w.sum().item())
                    nf_stats["sum_J_knee_shin"] += float(j_ks.sum().item())
                    nf_stats["sum_J_core_upper"] += float(j_cu.sum().item())
                    nf_stats["sum_raw_pen"] += float(raw_p.sum().item())
                    nf_stats["max_J_weighted"] = max(nf_stats["max_J_weighted"], float(j_w.max().item()))
                    nf_stats["max_raw_pen"] = max(nf_stats["max_raw_pen"], float(raw_p.max().item()))
                    nf_stats["sum_lb_rew"] += float(lb_rew.sum().item())
                    nf_stats["sum_lb_rew_abs"] += float(lb_rew.abs().sum().item())
                    if nf_stats.get("collect_samples"):
                        nf_stats["j_samples"].append(j_w.detach().cpu())
                        nf_stats["p_samples"].append(raw_p.detach().cpu())

                env._compute_reward = wrapped_compute_reward
                env._r3b_nf_rew_wrapped = True

        if (enable_reset_ee_mask or enable_ee_reset_telemetry) and not getattr(env, "_r3c_ee_hooked", False):
            env._ee_force_skip_mask = torch.zeros(int(env.num_envs), dtype=torch.bool, device=dev)
            env._r3c_ee_reset_all_records = []
            env._r3c_ee_in_reset_all = False
            env._r3c_ee_pending_reset_rec = None
            ee_stats: dict[str, Any] = {}
            _reset_ee_stats(ee_stats)
            env._r3c_ee_iter_stats = ee_stats

            orig_reset_envs_idx = env.reset_envs_idx
            orig_reset_all = env.reset_all

            def wrapped_reset_envs_idx(env_ids, target_states=None, target_buf=None):
                res = orig_reset_envs_idx(env_ids, target_states=target_states, target_buf=target_buf)
                if enable_reset_ee_mask and env_ids is not None and len(env_ids) > 0:
                    env._ee_force_skip_mask[env_ids] = True
                return res

            def wrapped_reset_all():
                idx = len(env._r3c_ee_reset_all_records) + 1
                env._r3c_ee_in_reset_all = True
                env._r3c_ee_pending_reset_rec = {
                    "call_idx": idx,
                    "label": "constructor_reset_all" if idx == 1 else ("learn_relative_reset_all" if idx == 2 else f"reset_all_{idx}"),
                }
                try:
                    out_r = orig_reset_all()
                finally:
                    env._r3c_ee_in_reset_all = False
                    rec_r = env._r3c_ee_pending_reset_rec
                    env._r3c_ee_pending_reset_rec = None
                    if rec_r is not None:
                        env._r3c_ee_reset_all_records.append(rec_r)
                return out_r

            def wrapped_physics_step():
                env.render()
                if env.ee_forces_enabled:
                    env._calculate_ee_forces()
                else:
                    env._clear_ee_forces()

                mask_snap = None
                mask_before = 0
                mask_after = 0
                if enable_reset_ee_mask:
                    mask_snap = env._ee_force_skip_mask.clone()
                    mask_before = int(mask_snap.sum().item())
                    if mask_before > 0:
                        env.apply_force_tensor[mask_snap] = 0.0
                        env.left_ee_apply_force[mask_snap] = 0.0
                        env.right_ee_apply_force[mask_snap] = 0.0
                    env._ee_force_skip_mask.zero_()
                    mask_after = int(env._ee_force_skip_mask.sum().item())

                li = int(env.left_hand_link_index)
                ri = int(env.right_hand_link_index)
                F_app = env.apply_force_tensor[:, [li, ri], :].detach()
                P = env.apply_force_pos_tensor[:, [li, ri], :].detach()
                root_xyz = env.simulator.robot_root_states[:, :3].detach().unsqueeze(1)
                f_norm = torch.norm(F_app, dim=-1)
                diff_root = torch.norm(P - root_xyz, dim=-1)
                tau_root_max = float(torch.norm(torch.cross(P - root_xyz, F_app, dim=-1), dim=-1).max().item())
                nz = f_norm > 1.0e-6
                bad_force_cnt = int((nz & (diff_root > 2.0)).sum().item())

                obs_l = torch.norm(env.left_ee_apply_force.detach(), dim=-1)
                obs_r = torch.norm(env.right_ee_apply_force.detach(), dim=-1)
                obs_both = torch.stack([obs_l, obs_r], dim=-1)

                if mask_snap is not None and mask_before > 0:
                    masked_f_max = float(f_norm[mask_snap].max().item())
                    masked_obs_max = float(obs_both[mask_snap].max().item())
                    um = ~mask_snap
                    um_envs = int(um.sum().item())
                    um_nz = int(nz[um].sum().item()) if um_envs > 0 else 0
                    um_tot = int(nz[um].numel()) if um_envs > 0 else 0
                else:
                    masked_f_max = 0.0 if mask_snap is not None else None
                    masked_obs_max = 0.0 if mask_snap is not None else None
                    um_nz = int(nz.sum().item())
                    um_tot = int(nz.numel())

                if env._r3c_ee_in_reset_all and env._r3c_ee_pending_reset_rec is not None:
                    env._r3c_ee_pending_reset_rec.update({
                        "ee_forces_enabled": bool(env.ee_forces_enabled),
                        "masked_envs": mask_before,
                        "mask_remaining_after_consume": mask_after,
                        "applied_F_nonzero_hands": int(nz.sum().item()),
                        "applied_F_nonzero_and_dist_gt_2m": bad_force_cnt,
                        "applied_tau_vs_root_max_Nm": round(tau_root_max, 4),
                        "masked_applied_F_max_N": masked_f_max,
                        "masked_obs_cache_max_N": masked_obs_max,
                    })
                elif not env._r3c_ee_in_reset_all:
                    es = env._r3c_ee_iter_stats
                    es["steps"] += 1
                    es["masked_envs_total"] += mask_before
                    es["bad_F_dist_gt_2m_total"] += bad_force_cnt
                    es["tau_vs_root_max_Nm"] = max(es["tau_vs_root_max_Nm"], tau_root_max)
                    es["mask_remaining_max"] = max(es["mask_remaining_max"], mask_after)
                    if masked_f_max is not None:
                        es["masked_F_max_N"] = max(es["masked_F_max_N"], masked_f_max)
                    if masked_obs_max is not None:
                        es["masked_obs_max_N"] = max(es["masked_obs_max_N"], masked_obs_max)
                    es["unmasked_F_nonzero_hands"] += um_nz
                    es["unmasked_total_hands"] += um_tot

                for _ in range(env.simulator.simulator_config.sim.control_decimation):
                    env._apply_force_in_physics_step()
                    env.simulator.simulate_at_each_physics_step()

            env.reset_envs_idx = wrapped_reset_envs_idx
            env.reset_all = wrapped_reset_all
            env._physics_step = wrapped_physics_step
            env._r3c_ee_hooked = True

        if dr500_r3_schedule and not getattr(env.simulator, "_dr3_ff_hooked", False):
            sim = env.simulator
            decim = max(1, int(round(float(env.dt) / float(env.sim_dt))))
            feet_idx = env.feet_indices
            n_envs = int(env.num_envs)
            buf = torch.zeros((n_envs, decim, int(len(feet_idx))), dtype=torch.float32, device=dev)
            env._substep_foot_force_norms = buf
            env._substep_ff_cursor = 0
            orig_sim_step = sim.simulate_at_each_physics_step
            nf_idx_t = nf_groups["nonfoot_idx_t"] if nf_groups is not None else None

            def sim_step_capture():
                orig_sim_step()
                sim.gym.refresh_net_contact_force_tensor(sim.sim)
                idx_s = min(int(getattr(env, "_substep_ff_cursor", 0)), decim - 1)
                buf[:, idx_s, :] = torch.norm(sim.contact_forces[:, feet_idx, :], dim=-1)
                env._substep_ff_cursor = idx_s + 1
                nf_acc = getattr(env, "_substep_nonfoot_norm_excess_sum", None)
                if nf_acc is not None and nf_idx_t is not None:
                    nf_norm = torch.norm(sim.contact_forces[:, nf_idx_t, :], dim=-1)
                    nf_acc.add_(torch.clamp(nf_norm - float(env._substep_nonfoot_deadband_n), min=0.0))
                    env._substep_nonfoot_count = int(getattr(env, "_substep_nonfoot_count", 0)) + 1

            sim.simulate_at_each_physics_step = sim_step_capture
            sim._dr3_ff_hooked = True

    orig_ppo_init = getattr(PPOMultiActorCritic, "_orig_dr_init", PPOMultiActorCritic.__init__)
    PPOMultiActorCritic._orig_dr_init = orig_ppo_init

    def init_with_substep_hooks(self, env, config, log_dir, device="cpu", multi_gpu_cfg=None):
        _ensure_env_substep_hooks(env, device)
        orig_ppo_init(self, env, config, log_dir, device=device, multi_gpu_cfg=multi_gpu_cfg)

    PPOMultiActorCritic.__init__ = init_with_substep_hooks

    def learn_relative(self) -> None:
        import torch

        self._train_mode()

        init_stds: dict[str, torch.Tensor] = {}
        _ensure_env_substep_hooks(self.env, self.device)
        nf_groups = getattr(self.env, "_r3b_nf_groups", None)
        nf_term_cfg = self.env.reward_manager.cfg.terms.get("penalty_nonfoot_contact_substep")
        nf_stats = getattr(self.env, "_r3b_nf_stats", {})

        def _live_nonfoot_weight() -> float:
            if "penalty_nonfoot_contact_substep" in self.env.reward_manager._term_names:
                return float(self.env.reward_manager.get_term_cfg("penalty_nonfoot_contact_substep").weight)
            return 0.0

        def _penalty_curriculum_info() -> dict[str, Any]:
            pc = self.env.curriculum_manager.get_term("penalty_curriculum")
            if pc is None:
                return {"present": False, "enabled": False, "current_scale": 1.0}
            return {
                "present": True,
                "enabled": bool(getattr(pc, "enabled", False)),
                "current_scale": float(getattr(pc, "current_scale", 1.0)),
            }

        if run2_controls:
            # Post-load LR override & actor.std freeze
            lr_actor_map = {"lower_body": float(actor_lr_lower), "upper_body": float(actor_lr_upper)}
            for key in self.keys:
                a_lr = lr_actor_map[key]
                c_lr = float(critic_lr)
                for pg in self.actor_optimizers[key].param_groups:
                    pg["lr"] = a_lr
                for pg in self.critic_optimizers[key].param_groups:
                    pg["lr"] = c_lr
                self.actor_learning_rates[key] = a_lr
                self.critic_learning_rates[key] = c_lr
                self.actors[key].std.requires_grad_(False)
                init_stds[key] = self.actors[key].std.detach().clone()

            # Stratified terrain levels (25/40/25/10%) before initial reset_all without demoting levels
            state = self.env.terrain_manager.get_state("locomotion_terrain")
            strat_levels = _build_stratified_terrain_levels(int(self.env.num_envs), self.device)
            all_ids = torch.arange(int(self.env.num_envs), device=self.device, dtype=torch.long)
            state._terrain_levels[all_ids] = strat_levels
            state._max_terrain_levels[all_ids] = strat_levels
            state.refresh_env_origins(all_ids)
            if fixed_full_dr_alpha:
                self.env._dr_cohort_alpha = 1.0
            elif dr500_r3_schedule:
                self.env._dr_cohort_alpha = 0.30
            elif dr500_schedule:
                self.env._dr_cohort_alpha = 0.25
            t_curr = self.env.curriculum_manager._class_terms.get("terrain_curriculum")
            orig_tc = bool(getattr(t_curr, "enabled", True)) if t_curr is not None else None
            if t_curr is not None:
                t_curr.enabled = False
            try:
                obs_dict = self.env.reset_all()
            finally:
                if t_curr is not None and orig_tc is not None:
                    t_curr.enabled = orig_tc
            self.env._ankle_soft_vel_scale = (1.0 / 3.0) if ankle_scale_ramp else 1.0
        else:
            obs_dict = self.env.reset_all()

        if self.config.init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )
        for obs_key in obs_dict:
            obs_dict[obs_key] = obs_dict[obs_key].to(self.device)

        if run2_controls and self.is_main_process:
            state = self.env.terrain_manager.get_state("locomotion_terrain")
            hist = torch.bincount(state.terrain_levels.detach().cpu(), minlength=10).tolist()
            cmd_h = getattr(self.env, "command_height_scale", None)
            waist_s = getattr(self.env, "waist_command_scale", None)
            upper_s = getattr(self.env, "upper_body_motion_scale", None)
            force_s = getattr(self.env, "apply_force_scale", None)
            diag = {
                "actor_lr": {k: float(self.actor_optimizers[k].param_groups[0]["lr"]) for k in self.keys},
                "critic_lr": {k: float(self.critic_optimizers[k].param_groups[0]["lr"]) for k in self.keys},
                "actor_std_mean": {k: round(float(self.actors[k].std.mean().item()), 6) for k in self.keys},
                "actor_std_requires_grad": {k: bool(self.actors[k].std.requires_grad) for k in self.keys},
                "command_height_scale_minmax": [float(cmd_h.min().item()), float(cmd_h.max().item())] if cmd_h is not None else None,
                "waist_command_scale_minmax": [float(waist_s.min().item()), float(waist_s.max().item())] if waist_s is not None else None,
                "upper_body_motion_scale_minmax": [float(upper_s.min().item()), float(upper_s.max().item())] if upper_s is not None else None,
                "apply_force_scale_minmax": [float(force_s.min().item()), float(force_s.max().item())] if force_s is not None else None,
                "terrain_level_histogram_0_to_9": hist,
                "terrain_mix": {k: float(v) for k, v in self.env.terrain_manager.cfg.terrain_term.terrain_config.items()},
                "ankle_soft_vel_scale_init": float(getattr(self.env, "_ankle_soft_vel_scale", 1.0)),
                "sim_dt": float(self.env.sim_dt),
                "env_dt": float(self.env.dt),
                "control_decimation": int(round(float(self.env.dt) / float(self.env.sim_dt))),
            }
            if dr500_schedule or dr500_r3_schedule:
                c_ids = self.env._dr_cohort_ids.detach().cpu()
                p_mass = self.env._cohort_pelvis_added_mass.detach().cpu()
                term = self.env.action_manager.get_term("joint_control")
                kp_s = term._kp_scale.detach().cpu()
                kd_s = term._kd_scale.detach().cpu()
                rfi_s = term._rfi_lim_scale.detach().cpu()
                d_s = term._substep_delay_steps.detach().cpu()
                cohort_stats = {}
                for cid, cname in ((0, "clean"), (1, "moderate"), (2, "harsh")):
                    m = c_ids == cid
                    cohort_stats[cname] = {
                        "count": int(m.sum().item()),
                        "pelvis_added_mass_mean_kg": round(float(p_mass[m].mean().item()), 4),
                        "pelvis_added_mass_minmax_kg": [round(float(p_mass[m].min().item()), 4), round(float(p_mass[m].max().item()), 4)],
                        "kp_minmax": [round(float(kp_s[m].min().item()), 4), round(float(kp_s[m].max().item()), 4)],
                        "kd_minmax": [round(float(kd_s[m].min().item()), 4), round(float(kd_s[m].max().item()), 4)],
                        "rfi_scale_minmax": [round(float(rfi_s[m].min().item()), 4), round(float(rfi_s[m].max().item()), 4)],
                        "delay_500hz_ticks_set": sorted(set(int(x) for x in d_s[m].tolist())),
                    }
                diag["dr_cohort_alpha_init"] = float(self.env._dr_cohort_alpha)
                diag["cohort_stats"] = cohort_stats
            if dr500_r3_schedule:
                cmd = self.env.command_manager.commands.detach().cpu()
                moving = cmd[:, 4] > 0.5
                diag["cmd_vx_moving_minmax"] = (
                    [round(float(cmd[moving, 0].min().item()), 4), round(float(cmd[moving, 0].max().item()), 4)]
                    if moving.any()
                    else None
                )
                diag["cmd_wz_abs_max"] = float(cmd[:, 2].abs().max().item())
                diag["cmd_heading_abs_max"] = float(cmd[:, 3].abs().max().item())
                diag["stand_frac"] = round(float((~moving).float().mean().item()), 4)
                diag["substep_foot_force_shape"] = list(self.env._substep_foot_force_norms.shape)
            ff_term = self.env.reward_manager.cfg.terms.get("penalty_feet_contact_forces_substep")
            t_cfg = self.env.training_config
            diag["seed"] = int(t_cfg.seed)
            diag["start_checkpoint"] = str(t_cfg.checkpoint)
            diag["fixed_full_dr_alpha"] = bool(fixed_full_dr_alpha)
            diag["foot_force_term"] = (
                {
                    "func": str(ff_term.func),
                    "weight": float(ff_term.weight),
                    "params": dict(ff_term.params or {}),
                }
                if ff_term is not None
                else None
            )
            diag["penalty_curriculum_runtime"] = _penalty_curriculum_info()
            diag["nonfoot_contact_term"] = (
                {
                    "func": str(nf_term_cfg.func),
                    "serialized_ckpt_weight": float(nf_term_cfg.weight),
                    "target_train_weight": float(nonfoot_train_weight),
                    "effective_weight_in_reward_manager": _live_nonfoot_weight(),
                    "activated_before_first_reset": bool(getattr(self.env, "_r3b_nf_activated_before_first_reset", False)),
                    "activated_at_abs_iter": int(self.current_learning_iteration),
                    "params": dict(nf_term_cfg.params or {}),
                    "active_in_reward_manager": "penalty_nonfoot_contact_substep" in self.env.reward_manager._term_names,
                    "feet_indices": nf_groups["feet_indices"] if nf_groups is not None else None,
                    "feet_names": nf_groups["feet_names"] if nf_groups is not None else None,
                    "knee_shin_count": len(nf_groups["knee_shin_indices"]) if nf_groups is not None else None,
                    "core_upper_count": len(nf_groups["core_upper_indices"]) if nf_groups is not None else None,
                    "nonfoot_count": len(nf_groups["nonfoot_indices"]) if nf_groups is not None else None,
                }
                if nf_term_cfg is not None
                else None
            )
            if enable_reset_ee_mask or enable_ee_reset_telemetry:
                ee_reset_recs = list(getattr(self.env, "_r3c_ee_reset_all_records", []))
                diag["ee_reset_mask_config"] = {
                    "enable_reset_ee_mask": bool(enable_reset_ee_mask),
                    "enable_ee_reset_telemetry": bool(enable_ee_reset_telemetry),
                    "reset_all_calls_captured": len(ee_reset_recs),
                    "reset_all_ee_audit": ee_reset_recs,
                }
                if enable_reset_ee_mask:
                    assert len(ee_reset_recs) >= 2, f"Expected >=2 reset_all calls captured, got {len(ee_reset_recs)}"
                    for rec_r in ee_reset_recs:
                        assert int(rec_r["masked_envs"]) == int(self.env.num_envs), rec_r
                        assert int(rec_r["mask_remaining_after_consume"]) == 0, rec_r
                        assert int(rec_r["applied_F_nonzero_and_dist_gt_2m"]) == 0, rec_r
                        assert float(rec_r["masked_applied_F_max_N"]) == 0.0, rec_r
                        assert float(rec_r["masked_obs_cache_max_N"]) == 0.0, rec_r
            print("RUN2_STEP0_DIAG:", json.dumps(diag, indent=2), flush=True)
            if dr500_r3_schedule:
                assert diag["cmd_wz_abs_max"] == 0.0, diag["cmd_wz_abs_max"]
                assert diag["cmd_heading_abs_max"] == 0.0, diag["cmd_heading_abs_max"]
                assert diag["cmd_vx_moving_minmax"] is not None
                assert 0.30 - 1e-4 <= diag["cmd_vx_moving_minmax"][0] and diag["cmd_vx_moving_minmax"][1] <= 0.70 + 1e-4
                assert 0.04 <= diag["stand_frac"] <= 0.14, diag["stand_frac"]
                assert diag["substep_foot_force_shape"] == [int(self.env.num_envs), 10, 2]
            if dr500_schedule or dr500_r3_schedule:
                assert abs(diag["sim_dt"] - 0.002) < 1e-6, diag["sim_dt"]
                assert diag["control_decimation"] == 10, diag["control_decimation"]
                cs = diag["cohort_stats"]
                assert abs(cs["clean"]["pelvis_added_mass_mean_kg"]) < 1e-6
                assert 2.0 <= cs["harsh"]["pelvis_added_mass_mean_kg"] <= 3.0
                assert cs["clean"]["kp_minmax"] == [1.0, 1.0] and cs["clean"]["kd_minmax"] == [1.0, 1.0]
                assert cs["clean"]["rfi_scale_minmax"] == [0.0, 0.0] and cs["clean"]["delay_500hz_ticks_set"] == [10]
                assert cs["harsh"]["kp_minmax"][0] < 1.0 and cs["harsh"]["kd_minmax"][1] > 1.0
                assert cs["harsh"]["rfi_scale_minmax"][0] > 0.0
                if fixed_full_dr_alpha:
                    assert abs(diag["dr_cohort_alpha_init"] - 1.0) < 1e-9, diag["dr_cohort_alpha_init"]
                    assert cs["harsh"]["rfi_scale_minmax"] == [1.0, 1.0], cs["harsh"]["rfi_scale_minmax"]
                    assert cs["moderate"]["rfi_scale_minmax"] == [0.5, 0.5], cs["moderate"]["rfi_scale_minmax"]
                    assert cs["harsh"]["delay_500hz_ticks_set"] == [15, 20], cs["harsh"]["delay_500hz_ticks_set"]
                    assert cs["harsh"]["kp_minmax"][0] < 0.78 and cs["harsh"]["kd_minmax"][1] > 1.22, cs["harsh"]
            assert abs(diag["actor_lr"]["lower_body"] - float(actor_lr_lower)) < 1e-10
            assert abs(diag["actor_lr"]["upper_body"] - float(actor_lr_upper)) < 1e-10
            assert abs(diag["critic_lr"]["lower_body"] - float(critic_lr)) < 1e-10
            assert not any(diag["actor_std_requires_grad"].values())
            for k_sc in (
                "command_height_scale_minmax",
                "waist_command_scale_minmax",
                "upper_body_motion_scale_minmax",
                "apply_force_scale_minmax",
            ):
                if diag[k_sc] is not None:
                    assert diag[k_sc] == [1.0, 1.0], f"{k_sc} expected [1.0, 1.0], got {diag[k_sc]}"
            assert sum(hist) == int(self.env.num_envs) and min(hist) > 0, f"Bad terrain histogram: {hist}"
            if enable_nonfoot_substep_hook and getattr(self, "_experiment_config", None) is not None:
                ser_w = float(self._experiment_config.reward.terms["penalty_nonfoot_contact_substep"].weight)
                assert ser_w == 0.0, f"Serialized checkpoint weight must stay 0.0, got {ser_w}"

        if preflight_only:
            if enable_reset_ee_mask or enable_ee_reset_telemetry:
                es_cur = getattr(self.env, "_r3c_ee_iter_stats", None)
                if es_cur is not None:
                    _reset_ee_stats(es_cur)
            if enable_nonfoot_substep_hook:
                _reset_nf_stats(nf_stats, collect_samples=True)
                sm_obs = {k: v.to(self.device) for k, v in obs_dict.items()}
                with torch.inference_mode():
                    for _ in range(20):
                        acts_d = {}
                        for k_act in self.keys:
                            a_in = torch.cat([sm_obs[ok] for ok in self.actor_obs_keys[k_act]], dim=1)
                            acts_d[k_act] = self.actors[k_act].act_inference({"actor_obs": a_in})
                        a_full = self._concat_actions(acts_d)
                        sm_obs, _, _, _ = self.env.step({"actions": a_full})
                        sm_obs = {k: v.to(self.device) for k, v in sm_obs.items()}
                j_cat = torch.cat(nf_stats["j_samples"]).float()
                p_cat = torch.cat(nf_stats["p_samples"]).float()
                et = max(1, int(nf_stats["env_ticks"]))
                w_eff = _live_nonfoot_weight()
                dt_s = float(self.env.dt)
                hyp_w = -3.0
                smoke_out = {
                    "ticks_checked": int(nf_stats["ticks"]),
                    "env_ticks": int(nf_stats["env_ticks"]),
                    "nonzero_ticks": int(nf_stats["nonzero_ticks"]),
                    "nonzero_frac": round(float(nf_stats["nonzero_ticks"]) / et, 5),
                    "term_ticks": int(nf_stats["term_ticks"]),
                    "term_nonzero_ticks": int(nf_stats["term_nonzero_ticks"]),
                    "J_weighted_mean_Ns": round(float(j_cat.mean().item()), 5),
                    "J_weighted_p95_Ns": round(float(torch.quantile(j_cat, 0.95).item()), 5),
                    "J_weighted_p99_Ns": round(float(torch.quantile(j_cat, 0.99).item()), 5),
                    "J_weighted_max_Ns": round(float(j_cat.max().item()), 5),
                    "J_knee_shin_mean_Ns": round(float(nf_stats["sum_J_knee_shin"]) / et, 5),
                    "J_core_upper_mean_Ns": round(float(nf_stats["sum_J_core_upper"]) / et, 5),
                    "raw_pen_mean": round(float(p_cat.mean().item()), 5),
                    "raw_pen_p95": round(float(torch.quantile(p_cat, 0.95).item()), 5),
                    "raw_pen_max": round(float(p_cat.max().item()), 5),
                    "configured_weight": float(nf_term_cfg.weight) if nf_term_cfg is not None else 0.0,
                    "effective_weight": w_eff,
                    "penalty_curriculum_runtime": _penalty_curriculum_info(),
                    "serialized_ckpt_weight_verified": float(self._experiment_config.reward.terms["penalty_nonfoot_contact_substep"].weight) if getattr(self, "_experiment_config", None) is not None else None,
                    "effective_step_pen_mean": round(w_eff * float(p_cat.mean().item()) * dt_s, 6),
                    "hypothetical_w_neg3_step_pen_mean": round(hyp_w * float(p_cat.mean().item()) * dt_s, 6),
                    "lower_body_step_rew_mean": round(float(nf_stats["sum_lb_rew"]) / et, 5),
                    "lower_body_step_rew_abs_mean": round(float(nf_stats["sum_lb_rew_abs"]) / et, 5),
                    "feet_names": nf_groups["feet_names"],
                    "knee_shin_names": nf_groups["knee_shin_names"],
                    "core_upper_count": len(nf_groups["core_upper_names"]),
                }
                print("RUN3B_SMOKE_STATS:", json.dumps(smoke_out, indent=2), flush=True)
            if enable_reset_ee_mask or enable_ee_reset_telemetry:
                es_cur = getattr(self.env, "_r3c_ee_iter_stats", {})
                um_tot = max(1, int(es_cur.get("unmasked_total_hands", 0)))
                ee_pf = {
                    "enable_reset_ee_mask": bool(enable_reset_ee_mask),
                    "smoke_steps": int(es_cur.get("steps", 0)),
                    "masked_envs_total": int(es_cur.get("masked_envs_total", 0)),
                    "bad_F_dist_gt_2m_total": int(es_cur.get("bad_F_dist_gt_2m_total", 0)),
                    "tau_vs_root_max_Nm": round(float(es_cur.get("tau_vs_root_max_Nm", 0.0)), 4),
                    "mask_remaining_max": int(es_cur.get("mask_remaining_max", 0)),
                    "masked_F_max_N": round(float(es_cur.get("masked_F_max_N", 0.0)), 6),
                    "masked_obs_max_N": round(float(es_cur.get("masked_obs_max_N", 0.0)), 6),
                    "unmasked_F_nonzero_frac": round(float(es_cur.get("unmasked_F_nonzero_hands", 0)) / um_tot, 5),
                    "fall_ticks": int(nf_stats.get("fall_ticks", 0)),
                }
                if enable_reset_ee_mask:
                    assert ee_pf["bad_F_dist_gt_2m_total"] == 0, ee_pf
                    assert ee_pf["masked_F_max_N"] == 0.0, ee_pf
                    assert ee_pf["masked_obs_max_N"] == 0.0, ee_pf
                    assert ee_pf["mask_remaining_max"] == 0, ee_pf
                    assert 0.70 <= ee_pf["unmasked_F_nonzero_frac"] <= 0.80, ee_pf
                print("RUN3C_PREFLIGHT_EE_STATS:", json.dumps(ee_pf, indent=2), flush=True)
            print("RUN2_PREFLIGHT_OK", flush=True)
            return

        if run2_controls and self.is_main_process:
            (Path(self.log_dir) / "run_metadata.json").write_text(json.dumps(diag, indent=2))

        start_iter = int(self.current_learning_iteration)
        total_iters = int(self.config.num_learning_iterations)
        save_interval = max(1, int(self.config.save_interval))
        milestones = set(int(x) for x in save_deltas) if save_deltas else None
        manifest = {
            "start_abs_iter": start_iter,
            "total_delta_iters": total_iters,
            "save_interval": save_interval,
            "milestones": sorted(milestones) if milestones else None,
            "nonfoot_contact_term": diag.get("nonfoot_contact_term") if run2_controls else None,
            "penalty_curriculum_runtime": diag.get("penalty_curriculum_runtime") if run2_controls else None,
            "checkpoints": {},
        }

        def _record_and_save(abs_it: int, delta_it: int) -> None:
            pt_name = f"model_{abs_it:05d}.pt"
            pt_path = Path(self.log_dir) / pt_name
            onnx_path = Path(self.log_dir) / f"model_{abs_it:05d}.onnx"
            self.save(str(pt_path))
            self.export(onnx_file_path=str(onnx_path))
            manifest["checkpoints"][f"+{delta_it}"] = {
                "abs_iter": int(abs_it),
                "delta_iters": int(delta_it),
                "filename": pt_name,
                "path": str(pt_path),
                "sha256": sha256_file(pt_path) if pt_path.is_file() else None,
            }
            (Path(self.log_dir) / "checkpoints_manifest.json").write_text(json.dumps(manifest, indent=2))

        saved_deltas = set()
        for it in range(start_iter, start_iter + total_iters):
            self.current_learning_iteration = it
            delta_it = (it - start_iter) + 1
            if run2_controls:
                if fixed_full_dr_alpha and dr500_r3_schedule:
                    # Resumed Stage-1 single-variable ablation: keep full alpha=1.0 and constant low LR from iter 1
                    self.env._dr_cohort_alpha = 1.0
                    lr_map = {"lower_body": float(actor_lr_lower), "upper_body": float(actor_lr_upper)}
                    c_lr = float(critic_lr)
                    for k_lr in self.keys:
                        for pg in self.actor_optimizers[k_lr].param_groups:
                            pg["lr"] = lr_map[k_lr]
                        for pg in self.critic_optimizers[k_lr].param_groups:
                            pg["lr"] = c_lr
                        self.actor_learning_rates[k_lr] = lr_map[k_lr]
                        self.critic_learning_rates[k_lr] = c_lr
                elif dr500_r3_schedule:
                    # Faster DR ramp: 0..60: 0.30->0.80; 60..120: 0.80->1.00; 120..400: 1.00
                    d0 = delta_it - 1
                    if d0 <= 60:
                        self.env._dr_cohort_alpha = 0.30 + 0.50 * (float(d0) / 60.0)
                    elif d0 <= 120:
                        self.env._dr_cohort_alpha = 0.80 + 0.20 * (float(d0 - 60) / 60.0)
                    else:
                        self.env._dr_cohort_alpha = 1.0
                    # Polish LR decay after iter 250
                    if delta_it > 250:
                        lr_map = {"lower_body": 1.0e-5, "upper_body": 2.5e-6}
                        c_lr = 3.0e-5
                    else:
                        lr_map = {"lower_body": float(actor_lr_lower), "upper_body": float(actor_lr_upper)}
                        c_lr = float(critic_lr)
                    for k_lr in self.keys:
                        for pg in self.actor_optimizers[k_lr].param_groups:
                            pg["lr"] = lr_map[k_lr]
                        for pg in self.critic_optimizers[k_lr].param_groups:
                            pg["lr"] = c_lr
                        self.actor_learning_rates[k_lr] = lr_map[k_lr]
                        self.critic_learning_rates[k_lr] = c_lr
                elif dr500_schedule:
                    # Progressive DR ramp: 0..100: 0.25->0.75; 100..200: 0.75->1.00; 200+: 1.00
                    d0 = delta_it - 1
                    if d0 <= 100:
                        self.env._dr_cohort_alpha = 0.25 + 0.50 * (float(d0) / 100.0)
                    elif d0 <= 200:
                        self.env._dr_cohort_alpha = 0.75 + 0.25 * (float(d0 - 100) / 100.0)
                    else:
                        self.env._dr_cohort_alpha = 1.0
                    # Polish LR decay after iter 400
                    if delta_it > 400:
                        lr_map = {"lower_body": 1.0e-5, "upper_body": 2.5e-6}
                        c_lr = 3.0e-5
                    else:
                        lr_map = {"lower_body": float(actor_lr_lower), "upper_body": 5.0e-6}
                        c_lr = 5.0e-5
                    for k_lr in self.keys:
                        for pg in self.actor_optimizers[k_lr].param_groups:
                            pg["lr"] = lr_map[k_lr]
                        for pg in self.critic_optimizers[k_lr].param_groups:
                            pg["lr"] = c_lr
                        self.actor_learning_rates[k_lr] = lr_map[k_lr]
                        self.critic_learning_rates[k_lr] = c_lr
                if ankle_scale_ramp:
                    if delta_it <= 50:
                        self.env._ankle_soft_vel_scale = 1.0 / 3.0
                    elif delta_it <= 100:
                        self.env._ankle_soft_vel_scale = 2.0 / 3.0
                    else:
                        self.env._ankle_soft_vel_scale = 1.0
                else:
                    self.env._ankle_soft_vel_scale = 1.0
            if self.is_multi_gpu:
                self._synchronize_curriculum_metrics()
            if enable_nonfoot_substep_hook:
                _reset_nf_stats(nf_stats, collect_samples=False)
            if enable_reset_ee_mask or enable_ee_reset_telemetry:
                es_cur = getattr(self.env, "_r3c_ee_iter_stats", None)
                if es_cur is not None:
                    es_cur["steps"] = 0
                    es_cur["masked_envs_total"] = 0
                    es_cur["bad_F_dist_gt_2m_total"] = 0
                    es_cur["tau_vs_root_max_Nm"] = 0.0
                    es_cur["mask_remaining_max"] = 0
                    es_cur["masked_F_max_N"] = 0.0
                    es_cur["masked_obs_max_N"] = 0.0
                    es_cur["unmasked_F_nonzero_hands"] = 0
                    es_cur["unmasked_total_hands"] = 0
            with self.logging_helper.record_collection_time():
                obs_dict = self._rollout_step(obs_dict)
            if enable_nonfoot_substep_hook and self.is_main_process:
                et = max(1, int(nf_stats["env_ticks"]))
                t_row = {
                    "abs_iter": int(it),
                    "delta_iter": int(delta_it),
                    "ticks": int(nf_stats["ticks"]),
                    "env_ticks": int(nf_stats["env_ticks"]),
                    "nonzero_frac": round(float(nf_stats["nonzero_ticks"]) / et, 5),
                    "term_ticks": int(nf_stats["term_ticks"]),
                    "term_nonzero_ticks": int(nf_stats["term_nonzero_ticks"]),
                    "J_weighted_mean_Ns": round(float(nf_stats["sum_J_weighted"]) / et, 5),
                    "J_knee_shin_mean_Ns": round(float(nf_stats["sum_J_knee_shin"]) / et, 5),
                    "J_core_upper_mean_Ns": round(float(nf_stats["sum_J_core_upper"]) / et, 5),
                    "J_weighted_max_Ns": round(float(nf_stats["max_J_weighted"]), 4),
                    "raw_pen_mean": round(float(nf_stats["sum_raw_pen"]) / et, 5),
                    "raw_pen_max": round(float(nf_stats["max_raw_pen"]), 5),
                    "effective_weight": _live_nonfoot_weight(),
                    "lb_step_rew_mean": round(float(nf_stats["sum_lb_rew"]) / et, 5),
                }
                with (Path(self.log_dir) / "nonfoot_train_telemetry.jsonl").open("a", encoding="utf-8") as tf:
                    tf.write(json.dumps(t_row) + "\n")
                if delta_it == 1 or delta_it % 10 == 0 or delta_it == total_iters:
                    print("RUN3B_ITER_TELEM:", json.dumps(t_row), flush=True)
            if (enable_reset_ee_mask or enable_ee_reset_telemetry) and self.is_main_process:
                es_cur = getattr(self.env, "_r3c_ee_iter_stats", {})
                um_tot = max(1, int(es_cur.get("unmasked_total_hands", 0)))
                c_row = {
                    "abs_iter": int(it),
                    "delta_iter": int(delta_it),
                    "enable_reset_ee_mask": bool(enable_reset_ee_mask),
                    "rollout_steps": int(es_cur.get("steps", 0)),
                    "masked_envs_total": int(es_cur.get("masked_envs_total", 0)),
                    "bad_F_dist_gt_2m_total": int(es_cur.get("bad_F_dist_gt_2m_total", 0)),
                    "tau_vs_root_max_Nm": round(float(es_cur.get("tau_vs_root_max_Nm", 0.0)), 4),
                    "mask_remaining_max": int(es_cur.get("mask_remaining_max", 0)),
                    "masked_F_max_N": round(float(es_cur.get("masked_F_max_N", 0.0)), 6),
                    "masked_obs_max_N": round(float(es_cur.get("masked_obs_max_N", 0.0)), 6),
                    "unmasked_F_nonzero_frac": round(float(es_cur.get("unmasked_F_nonzero_hands", 0)) / um_tot, 5),
                    "fall_ticks": int(nf_stats.get("fall_ticks", 0)),
                    "timeout_ticks": int(nf_stats.get("timeout_ticks", 0)),
                    "term_ticks": int(nf_stats.get("term_ticks", 0)),
                    "J_weighted_mean_Ns": round(float(nf_stats.get("sum_J_weighted", 0.0)) / max(1, int(nf_stats.get("env_ticks", 1))), 5),
                    "J_weighted_max_Ns": round(float(nf_stats.get("max_J_weighted", 0.0)), 4),
                }
                if enable_reset_ee_mask:
                    assert c_row["bad_F_dist_gt_2m_total"] == 0, c_row
                    assert c_row["masked_F_max_N"] == 0.0, c_row
                    assert c_row["masked_obs_max_N"] == 0.0, c_row
                    assert c_row["mask_remaining_max"] == 0, c_row
                with (Path(self.log_dir) / "ee_reset_train_telemetry.jsonl").open("a", encoding="utf-8") as ef:
                    ef.write(json.dumps(c_row) + "\n")
                if delta_it == 1 or delta_it % 10 == 0 or delta_it == total_iters:
                    print("RUN3C_ITER_TELEM:", json.dumps(c_row), flush=True)
            with self.logging_helper.record_learn_time():
                loss_dict = self._training_step()
            if run2_controls:
                for key in self.keys:
                    drift = float((self.actors[key].std.detach() - init_stds[key]).abs().max().item())
                    if drift >= 1e-6:
                        raise RuntimeError(f"Frozen actor[{key}].std drifted by {drift}")
            if self.is_main_process:
                self._post_epoch_logging(it, loss_dict)
            should_save = (delta_it in milestones) if milestones is not None else (delta_it % save_interval == 0)
            if should_save and self.is_main_process:
                _record_and_save(it, delta_it)
                saved_deltas.add(delta_it)

        if self.is_main_process and total_iters not in saved_deltas:
            _record_and_save(self.current_learning_iteration, total_iters)

    learn_relative._dr_relative_patched = True
    PPOMultiActorCritic.learn = learn_relative


def validate_preflight(cfg: ExperimentConfig) -> None:
    """Validate direction, checkpoint path/hash, isolated output dir, and idle GPU."""
    mix = cfg.terrain.terrain_term.terrain_config
    name = str(cfg.training.name or "")
    if "joint_stairs" in name:
        assert float(mix.get("stairs_up", 0.0)) == 0.5 and float(mix.get("stairs_down", 0.0)) == 0.5, mix
    elif "stairs_down" in name:
        assert float(mix.get("stairs_down", 0.0)) == 1.0 and float(mix.get("stairs_up", 0.0)) == 0.0, mix
    elif "stairs_up" in name:
        assert float(mix.get("stairs_up", 0.0)) == 1.0 and float(mix.get("stairs_down", 0.0)) == 0.0, mix
    else:
        raise ValueError(f"Unexpected training.name for stairs DR teacher: {name!r}")

    ckpt_str = cfg.training.checkpoint
    if not ckpt_str:
        raise ValueError("training.checkpoint must not be None")
    ckpt_path = Path(ckpt_str).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing starting checkpoint: {ckpt_path}")
    if ckpt_path == Path(PILOT100_CKPT).resolve():
        expected_sha = EXPECTED_PILOT100_SHA256
    elif ckpt_path == Path(R3_200_CKPT).resolve():
        expected_sha = EXPECTED_R3_200_SHA256
    else:
        expected_sha = EXPECTED_TEACHER_SHA256
    actual_sha = sha256_file(ckpt_path)
    if actual_sha != expected_sha:
        raise ValueError(f"Checkpoint SHA mismatch for {ckpt_path}: {actual_sha} != {expected_sha}")

    out_base = Path(str(cfg.logger.base_dir)).resolve()
    req_base = Path(TEACHER_BASE_DIR).resolve()
    if out_base != req_base and req_base not in out_base.parents:
        raise ValueError(f"logger.base_dir must be inside {req_base}, got {out_base}")

    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    target_gpu = int(cuda_vis.split(",")[0])
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    for line in raw.strip().splitlines():
        idx_s, mem_s, util_s = [x.strip() for x in line.split(",")]
        if int(idx_s) == target_gpu:
            if int(mem_s) >= 500 or int(util_s) != 0:
                raise RuntimeError(f"Target GPU {target_gpu} is not idle: mem={mem_s} MiB, util={util_s}%")
            break
    else:
        raise RuntimeError(f"Target GPU {target_gpu} not found in nvidia-smi")


def register_dr_teacher_experiments() -> None:
    presets = {
        "g1_29dof_rpl_expert_stairs_down_dr": {"stairs_up": 0.0, "stairs_down": 1.0},
        "g1_29dof_rpl_expert_stairs_up_dr": {"stairs_up": 1.0, "stairs_down": 0.0},
    }
    for name, mix in presets.items():
        EXPERIMENT_REGISTRY.add(name, build_stairs_dr_experiment(name, mix))
    EXPERIMENT_REGISTRY.add("g1_29dof_rpl_expert_joint_stairs_dr_run2_pilot", build_run2_joint_stairs_experiment(stage="pilot100"))
    EXPERIMENT_REGISTRY.add("g1_29dof_rpl_expert_joint_stairs_dr_run2_pilot1b", build_run2_joint_stairs_experiment(stage="pilot1b"))
    EXPERIMENT_REGISTRY.add("g1_29dof_rpl_expert_joint_stairs_dr_run2_dr500", build_run2_joint_stairs_experiment(stage="dr500"))
    EXPERIMENT_REGISTRY.add("g1_29dof_rpl_expert_joint_stairs_dr_run3_dr500", build_run2_joint_stairs_experiment(stage="dr500_r3"))
    EXPERIMENT_REGISTRY.add("g1_29dof_rpl_expert_joint_stairs_dr_run3a_ctrl320", build_run2_joint_stairs_experiment(stage="dr500_r3a_ctrl320"))
    EXPERIMENT_REGISTRY.add("g1_29dof_rpl_expert_joint_stairs_dr_run3a_tail415", build_run2_joint_stairs_experiment(stage="dr500_r3a_tail415"))
    EXPERIMENT_REGISTRY.add("g1_29dof_rpl_expert_joint_stairs_dr_run3b_ctrl", build_run2_joint_stairs_experiment(stage="dr500_r3b_ctrl"))
    EXPERIMENT_REGISTRY.add("g1_29dof_rpl_expert_joint_stairs_dr_run3b_nonfoot", build_run2_joint_stairs_experiment(stage="dr500_r3b_nonfoot"))
    EXPERIMENT_REGISTRY.add("g1_29dof_rpl_expert_joint_stairs_dr_run3c_ee_off", build_run2_joint_stairs_experiment(stage="dr500_r3c_ee_off"))
    EXPERIMENT_REGISTRY.add("g1_29dof_rpl_expert_joint_stairs_dr_run3c_ee_on", build_run2_joint_stairs_experiment(stage="dr500_r3c_ee_on"))


register_dr_teacher_experiments()


def build_cfg_for_direction(
    direction: str,
    *,
    mode: str = "run1",
    num_envs: int | None = None,
    iterations: int | None = None,
    save_interval: int | None = None,
    start_ckpt: str | None = None,
) -> ExperimentConfig:
    if mode in (
        "run2_pilot",
        "run2_pilot1b",
        "run2_dr500",
        "run3_dr500",
        "run3a_ctrl320",
        "run3a_tail415",
        "run3b_ctrl",
        "run3b_nonfoot",
        "run3c_ee_off",
        "run3c_ee_on",
    ):
        if direction != "joint":
            raise ValueError(f"{mode} requires direction='joint', got {direction!r}")
        stage_map = {
            "run2_pilot": "pilot100",
            "run2_pilot1b": "pilot1b",
            "run2_dr500": "dr500",
            "run3_dr500": "dr500_r3",
            "run3a_ctrl320": "dr500_r3a_ctrl320",
            "run3a_tail415": "dr500_r3a_tail415",
            "run3b_ctrl": "dr500_r3b_ctrl",
            "run3b_nonfoot": "dr500_r3b_nonfoot",
            "run3c_ee_off": "dr500_r3c_ee_off",
            "run3c_ee_on": "dr500_r3c_ee_on",
        }
        cfg = build_run2_joint_stairs_experiment(
            stage=stage_map[mode],
            iterations=iterations,
            start_ckpt_override=start_ckpt,
        )
    else:
        preset_map = {
            "stairs_down": ("g1_29dof_rpl_expert_stairs_down_dr", {"stairs_up": 0.0, "stairs_down": 1.0}),
            "stairs_up": ("g1_29dof_rpl_expert_stairs_up_dr", {"stairs_up": 1.0, "stairs_down": 0.0}),
        }
        if direction not in preset_map:
            raise ValueError(f"Unsupported direction: {direction!r}")
        name, mix = preset_map[direction]
        cfg = build_stairs_dr_experiment(name, mix)

    if num_envs is not None:
        cfg = replace(cfg, training=replace(cfg.training, num_envs=int(num_envs)))
    if iterations is not None or save_interval is not None:
        algo_cfg = cfg.algo.config
        cfg = replace(
            cfg,
            algo=replace(
                cfg.algo,
                config=replace(
                    algo_cfg,
                    num_learning_iterations=int(iterations if iterations is not None else algo_cfg.num_learning_iterations),
                    save_interval=int(save_interval if save_interval is not None else algo_cfg.save_interval),
                ),
            ),
        )
    return cfg


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stage 1 strong-DR teacher fine-tuning")
    parser.add_argument("--direction", default="joint", choices=["joint", "stairs_down", "stairs_up"])
    parser.add_argument(
        "--mode",
        default="run1",
        choices=[
            "run1",
            "run2_pilot",
            "run2_pilot1b",
            "run2_dr500",
            "run3_dr500",
            "run3a_ctrl320",
            "run3a_tail415",
            "run3b_ctrl",
            "run3b_nonfoot",
            "run3c_ee_off",
            "run3c_ee_on",
        ],
    )
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--save-interval", type=int, default=None)
    parser.add_argument("--start-ckpt", type=str, default=None)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cfg = build_cfg_for_direction(
        args.direction,
        mode=args.mode,
        num_envs=args.num_envs,
        iterations=args.iterations,
        save_interval=args.save_interval,
        start_ckpt=args.start_ckpt,
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "direction": args.direction,
                    "mode": args.mode,
                    "name": cfg.training.name,
                    "checkpoint": cfg.training.checkpoint,
                    "seed": int(cfg.training.seed),
                    "actor_lr": float(cfg.algo.config.actor_learning_rate),
                    "critic_lr": float(cfg.algo.config.critic_learning_rate),
                    "foot_force_term": (
                        {
                            "func": str(cfg.reward.terms["penalty_feet_contact_forces_substep"].func),
                            "weight": float(cfg.reward.terms["penalty_feet_contact_forces_substep"].weight),
                            "params": dict(cfg.reward.terms["penalty_feet_contact_forces_substep"].params or {}),
                        }
                        if "penalty_feet_contact_forces_substep" in cfg.reward.terms
                        else None
                    ),
                    "nonfoot_contact_term": (
                        {
                            "func": str(cfg.reward.terms["penalty_nonfoot_contact_substep"].func),
                            "serialized_ckpt_weight": float(cfg.reward.terms["penalty_nonfoot_contact_substep"].weight),
                            "active_train_weight": -3.0 if args.mode == "run3b_nonfoot" else 0.0,
                            "params": dict(cfg.reward.terms["penalty_nonfoot_contact_substep"].params or {}),
                        }
                        if "penalty_nonfoot_contact_substep" in cfg.reward.terms
                        else None
                    ),
                    "ee_reset_mask_enabled": args.mode == "run3c_ee_on",
                    "ee_reset_telemetry_enabled": args.mode in ("run3c_ee_off", "run3c_ee_on"),
                    "num_envs": cfg.training.num_envs,
                    "sim_fps": int(cfg.simulator.config.sim.fps),
                    "control_decimation": int(cfg.simulator.config.sim.control_decimation),
                    "iterations": cfg.algo.config.num_learning_iterations,
                    "save_interval": cfg.algo.config.save_interval,
                    "schedule": cfg.algo.config.schedule,
                    "entropy_coef": cfg.algo.config.entropy_coef,
                    "terrain_mix": dict(cfg.terrain.terrain_term.terrain_config),
                    "max_init_terrain_level": cfg.terrain.terrain_term.max_init_terrain_level,
                    "curricula_enabled": {
                        k: v.params.get("enabled") for k, v in cfg.curriculum.setup_terms.items()
                    },
                    "heading_mask": cfg.reward.terms["tracking_heading"].params.get("terrain_type_mask"),
                    "soft_vel_weight": cfg.reward.terms["limits_lower_body_dof_vel_soft"].weight,
                    "soft_vel_joints": cfg.reward.terms["limits_lower_body_dof_vel_soft"].params.get("joint_names"),
                    "base_dir": str(cfg.logger.base_dir),
                },
                indent=2,
            )
        )
        return

    from holosoma.train_agent import train

    validate_preflight(cfg)
    if args.mode == "run2_pilot":
        install_relative_checkpoint_patch(
            save_deltas=(25, 50, 100),
            run2_controls=True,
            preflight_only=bool(args.preflight_only),
            actor_lr_lower=1.0e-5,
            ankle_scale_ramp=True,
        )
    elif args.mode == "run2_pilot1b":
        install_relative_checkpoint_patch(
            save_deltas=(50, 100, 150),
            run2_controls=True,
            preflight_only=bool(args.preflight_only),
            actor_lr_lower=2.0e-5,
            ankle_scale_ramp=False,
        )
    elif args.mode == "run2_dr500":
        install_training_substep_delay_wrapper(default_delay_ticks=10, max_delay_ticks=20)
        install_relative_checkpoint_patch(
            save_deltas=(100, 200, 300, 400, 500, 600),
            run2_controls=True,
            preflight_only=bool(args.preflight_only),
            actor_lr_lower=2.0e-5,
            ankle_scale_ramp=False,
            dr500_schedule=True,
        )
    elif args.mode == "run3_dr500":
        install_training_substep_delay_wrapper(default_delay_ticks=10, max_delay_ticks=20)
        install_relative_checkpoint_patch(
            save_deltas=(100, 200, 300, 400),
            run2_controls=True,
            preflight_only=bool(args.preflight_only),
            actor_lr_lower=2.0e-5,
            ankle_scale_ramp=False,
            dr500_r3_schedule=True,
        )
    elif args.mode in ("run3a_ctrl320", "run3a_tail415", "run3b_ctrl", "run3b_nonfoot", "run3c_ee_off", "run3c_ee_on"):
        install_training_substep_delay_wrapper(default_delay_ticks=10, max_delay_ticks=20)
        install_relative_checkpoint_patch(
            save_deltas=(50, 100),
            run2_controls=True,
            preflight_only=bool(args.preflight_only),
            actor_lr_lower=1.0e-5,
            actor_lr_upper=2.5e-6,
            critic_lr=3.0e-5,
            ankle_scale_ramp=False,
            dr500_r3_schedule=True,
            fixed_full_dr_alpha=True,
            enable_nonfoot_substep_hook=args.mode in ("run3b_ctrl", "run3b_nonfoot", "run3c_ee_off", "run3c_ee_on"),
            nonfoot_train_weight=-3.0 if args.mode == "run3b_nonfoot" else 0.0,
            enable_reset_ee_mask=(args.mode == "run3c_ee_on"),
            enable_ee_reset_telemetry=args.mode in ("run3c_ee_off", "run3c_ee_on"),
        )
    else:
        install_relative_checkpoint_patch()
    train(cfg)


if __name__ == "__main__":
    main()
