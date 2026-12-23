# DirectPolicy · All-terrain locomotion for Unitree G1

[简体中文](README.md) · **English** · [R6 experiment index](r6_allterrain_20261219/README.md) · [Independent audits](audits/)

DirectPolicy predicts **29 joint position targets** for a Unitree G1 from waist-mounted RealSense D455 depth, proprioception and velocity commands. One student handles flat ground, stair ascent and descent, slopes, gaps, low platforms and stepping stones. The central research question is whether the robot can recover alternating steps and hold its heading after a foot lands away from its intended position.

**Research status · 2026-12-23**

R5 is the source of a previously deployed policy. S400 is the simulation baseline. The latest frozen candidate, `fusion_plus1600`, passed six more nominal trials and one fewer trial under asymmetric low friction than S400. Straight-line tracking on stairs remains a concern. No hardware improvement has been demonstrated. Training and evaluation have stopped.

[Control loop](#control) · [Training](#training) · [Reproduction](#reproduce) · [Results and limits](#results) · [Code map](#map)

<a id="control"></a>
## From depth to joint targets

```mermaid
flowchart LR
  D["Waist depth and capture pose"] --> P["4 sparse PointMap frames"]
  S["Proprioception, command, upper-body reference"] --> T["Conditional Transformer"]
  P --> T
  T --> A["Two DDIM steps · 20 actions"]
  A --> F["Recursive fusion of the first 4 actions"]
  F --> C["Delay, position and rate limits, PD projection"]
  C --> G["G1 or simulator"]
  G --> D
  G --> S
```

| Component | What the policy uses |
|---|---|
| [Sparse visual memory](g1_waist_heightmap_20261201/plan_b_pointmap/pointmap_sparse.py) | Select four frames approximately 0.54, 0.36, 0.18 and 0 m behind the current position. Fall back to timestamps when distance history is short. Align depth to the current heading and retain validity and frame age. The PointMap tensor per sample has shape `[4, 4, 54, 96]`. |
| [State and commands](multiskill_20261206/scripts/train_dp_ddp_r5.py) | The data interface carries 10 ticks of history. The [model](g1_waist_heightmap_20261201/plan_b_pointmap/pointmap_cmdcfg.py) encodes the most recent 4 by default. Inputs include the previous target `last_target`, velocity validity, commands and an upper-body reference. The deployment task covers forward motion and turning. Commanded lateral motion is a separate diagnostic. |
| [Two-step diffusion](g1_waist_heightmap_20261201/plan_b_pointmap/pointmap_cmdcfg.py) | Replan every 20 ms. Two DDIM steps jointly predict actions and future states. The `20 × 29` action sequence spans 0.4 s. Training uses terrain height scans to supervise footholds. The online policy builds PointMaps from depth. |
| [Execution and feedback](multiskill_20261206/scripts/pointmap_student_runtime.py) | Retain a four-tick prefix. Align its first three positions with the last three of the previous fused prefix. At steady commands the new plan contributes 75% when moving or turning and 25% when standing. Command changes attenuate the old plan. Apply the current target and replan on the next tick. |

The [simulated onboard controller](il_r2_20261215/scripts/onboard_r2.py) processes low-level commands at 500 Hz while the policy runs at 50 Hz. Align policy outputs, delayed and clipped targets, low-level commands and measured joint positions separately when diagnosing failures. They can differ substantially at the same timestamp.

<a id="training"></a>
## Training workflow

### 1. From specialist teachers to one student

1. **Train and screen the teachers.** Train [terrain-specific reinforcement learning policies](multiskill_20261206/scripts/train_multiskill_teacher.py) and [screen them](ref_runtime/reference/teacher_screening/screen_teachers.py) in simulation. Teachers can use privileged state. One student serves all seven terrains at inference.
2. **Record demonstrations.** The [collector](multiskill_20261206/scripts/collect_multiskill_depth.py) writes observations, camera calibration, actions and timestamps to HDF5 episodes. [Audit the data](multiskill_20261206/scripts/audit_phase2_dataset.py) and build samples using the training index and normalization statistics. An anchor at `t` uses history from `t−9…t`, targets actions at `t…t+19` and reads the state following the last action.
3. **Iterate on imitation learning.** Start with [distributed training](multiskill_20261206/scripts/train_dp_ddp.py), then use [DAgger](multiskill_20261206/scripts/collect_multiskill_dagger_r5.py) to collect states the student visits in closed loop and the teacher's corrections. Neighboring windows can describe the same recovery event.
4. **Distill guidance.** The [R5 distillation launcher](multiskill_20261206/dp_final_r5_distill/launch.sh) initializes teacher and student from R4. A frozen teacher uses classifier-free guidance (CFG) at scale 1.25 on the second denoising step to train a single-branch student. The [other R5 launcher](multiskill_20261206/dp_final_r5/launch.sh) runs a separate 6,000-step experiment from R4.

### 2. Checkpoint lineage

| Checkpoint | Starts from | Updates in stage | SHA-256 prefix | Main change |
|---|---|---:|---|---|
| [R5 distill](multiskill_20261206/scripts/stage4_distill_r5.py) | R4 | 2,400 | `c3864af936e3` | Distill the two-step inference path |
| [R6C R1](r6_allterrain_20261219/r6c_r1/scripts/train_r6c_single_gpu.py) | R5 distill | 2,000 | `1101e6cd8e71` | Add corrections under perturbed dynamics with student history |
| [R6D S400](r6_allterrain_20261219/r6d/train_p10_s400_v2/run.sh) | R6C R1 | 400 | `f01ec85b8a72` | Set left and right foot friction before actor creation and align the control loop |
| [R6E-Fix fusion_plus1600](r6_allterrain_20261219/r6e_fix/scripts/r6e_fix_fusion_large_queue.py) | S400 | 1,600 | `05494cb0f56b` | Recursive fusion, deployment command sampling and extra low-ground-friction stair ascent data |

This lineage adds 4,000 updates after R5. R6C R2, the other R6D endpoints and both 600-step experiments are comparison branches. The earlier [Sim2Real DR teacher fine-tuning and distillation experiments](sim2real_dr_20261215/scripts/) have their own workflow.

### 3. One R6E-Fix update cycle

- **Collect and filter.** Freeze S400 for collection. Record executed student history separately from teacher labels. The [recovery logic](r6_allterrain_20261219/r6e_fix/scripts/r6e_fix_recovery.py) distinguishes scheduled and risk-triggered takeovers, immediate recovery and delayed recovery. Domain randomization (DR) covers delay, friction, mass, center of mass and PD gains across batches.
- **Index and sample.** The [merged index](r6_allterrain_20261219/r6e_fix/scripts/build_r6e_fix_indices.py) grew from 4,803 to 4,888 episodes with 85 additional stair ascent trajectories on low-friction ground. The [sampler](r6_allterrain_20261219/r6e_fix/scripts/r6e_fix_deploy_candidate_sampler.py) prioritizes zero lateral commands, turns and recovery windows while limiting repeats. Preflight excludes evaluation seeds and checks the checkpoint and sampling plan.
- **Optimize and probe.** The [trainer](r6_allterrain_20261219/r6e_fix/scripts/train_r6e_fix_single_gpu.py) combines diffusion prediction, [adjacent-plan consistency](r6_allterrain_20261219/r6e_fix/scripts/r6e_fix_action_fusion.py), [foothold geometry](g1_waist_heightmap_20261201/foothold_loss.py) and flat-ground fidelity to frozen R5. Batch size 64, gradient accumulation 2, peak learning rate `5e-6` and 40 warmup steps give 204,800 primary draws over 1,600 updates, including repeats. Probe every 400 steps with CFG off and with second-step CFG.
- **Freeze and compare.** Use the final exponential moving average (EMA) weights at step 1,600. Pair with a fresh S400 run by seed, environment ID, difficulty and condition. Compare completion, survival, heading and lateral displacement. The evaluation set did not select an intermediate checkpoint.

<a id="reproduce"></a>
## Reproduction and review

### Inspect the protocol

With Git and Python 3, you can inspect the CPU-only summary tool's input contract without installing a simulator.

```bash
git clone https://github.com/zky-oo/Directpolicy.git
cd Directpolicy
python3 -B r6_allterrain_20261219/r6e_fix/scripts/summarize_r5_latest_612261.py --help
```

If the original `queue/r5_latest_612261_state.json` and `evals_r5_vs_fusion_plus1600_612261/` are available under the R6E-Fix directory, run the following from the repository root. The first Python command summarizes completed results. The second checks hashes and pairing, then reports straight-line tracking separately.

```bash
cd r6_allterrain_20261219/r6e_fix
python3 -B scripts/summarize_r5_latest_612261.py
python3 -B ../../audits/R6E-audit/r5_latest_review.py
```

### Prepare a training environment

The repository contains source, launch configurations and review tools. Reproducing the experiments also requires the following external resources.

| Resource | What to provide |
|---|---|
| Runtime | Linux, an NVIDIA GPU, CUDA-compatible PyTorch, Isaac Gym, Holosoma, Warp, NumPy and h5py. Review absolute paths, GPU IDs and cache locations in the [environment setup](g1_waist_heightmap_20261201/stage3_env.sh) and [launcher](multiskill_20261206/scripts/run_3090_data.sh). |
| Simulation and training | Robot and terrain assets, specialist policy checkpoints, HDF5 episodes, train and validation indices, normalization statistics and separate probe samples. |
| Experiment replay | Initialization and reference checkpoints, sampling hashes from preflight, archived results and queue state. These artifacts, raw hardware logs and TensorRT engines are excluded from the public repository. |

<details>
<summary>Recompute the candidate sampling plan with the original environment and assets</summary>

This example assumes the original directory layout and also excludes the later R5 comparison seeds. It writes the plan and audit to a fresh directory and takes zero optimizer steps. The trainer imports Isaac Gym at module load time.

```bash
set -eu
base=/data/g1_stairs_work
r6="$base/r6_allterrain_20261219"
fix="$r6/r6e_fix"
out=$(mktemp -d "$fix/plan-review.XXXXXXXX")
bash "$base/multiskill_20261206/scripts/run_3090_data.sh" \
  "$base/hsgym/bin/python3" "$fix/scripts/train_r6e_fix_single_gpu.py" \
  --merged-index "$fix/dataset_index_v3/r6e_fix_merged_index.json" \
  --init-from "$r6/r6d/train_p10_s400_v2/student_final.pt" \
  --expected-init-sha256 f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546 \
  --r5-ref "$base/multiskill_20261206/dp_final_r5_distill/student_final.pt" \
  --expected-plan-sha256-json "$fix/cpu_audit/fusion_plus1600_v3/deploy_candidate_plan_parity.json" \
  --forbidden-eval-seeds '61221101..61221107,61222101..61222107,61223101..61223107,61224101..61224107,61225101..61225107,61226101..61226107' \
  --steps 1600 --batch-size 64 --grad-accum 2 --peak-lr 5e-6 --warmup 40 \
  --p-uncond 0.15 --pair-ratio 0.5 --probe-interval 400 --seed 20261223 \
  --sampler-mode deploy_candidate --adj-fusion-mode deploy_recursive \
  --output "$out" --audit-plan-only
```

Check `$out/sampling_audit.json` and `$out/deploy_acceptance_verdict.json` for blocking reasons. Compare SHA-256 hashes for `primary_ids`, `episode_idx`, `anchor_tick` and `want_pair`. Then inspect `stage3_preflight_1600`, `stage4_train_once` and the evaluation stage in the [original queue](r6_allterrain_20261219/r6e_fix/scripts/r6e_fix_fusion_large_queue.py). The `--dry-run-verify` path checks forward passes, gradients and probes. Actual training requires deployment sampling checks and explicit enablement. Historical queues can launch collection, training and evaluation automatically. Check devices and output directories first.

</details>

<a id="results"></a>
## Results and limitations

### Complete seven-terrain comparison · S400 vs the latest candidate

Seeds `61225101…61225107`, one per terrain, with 16 environments per terrain. Both nominal and asymmetric low-friction settings use 20 and 30 ms delays. The primary evaluation uses noisy depth and CFG off. Counts below are passes in paired simulations. Subsets overlap.

| Scope | Trials per model | S400 | Latest | Net |
|---|---:|---:|---:|---:|
| Primary | 448 | 404 | 409 | +5 |
| Nominal | 224 | 205 | 211 | +6 |
| Asymmetric low friction | 224 | 199 | 198 | −1 |
| Stair descent | 64 | 63 | 63 | 0 |
| Highest non-flat difficulty | 88 | 65 | 66 | +1 |
| Separate CFG diagnostic on flat ground and stair descent | 32 | 28 | 27 | −1 |

The candidate gained 12 passes and lost 7. Stair ascent contributed two net passes and stepping stones three. Low platforms gained three in nominal conditions and lost three under low friction. Excluding the 12 flat trials with lateral commands gives 404/436 and 409/436. Ground and both foot friction settings changed together, so their individual effects remain unresolved. The four conditions reuse terrain layouts. The 448 pairs do not represent 448 independent terrains.

### Interrupted direct comparison · R5 vs the latest candidate

This later comparison changed seeds and used a [25° nominal slope cap](r6_allterrain_20261219/r6e_fix/scripts/r6e_fix_slopes_cap.py). It stopped after 16 of 56 result files, covering 128 pairs. The supplemental check requires an original pass, peak absolute yaw relative to the initial heading ≤ 20° and peak absolute lateral displacement ≤ 0.5 m throughout the episode. It measures straight-line tracking and was never used for checkpoint selection or hardware acceptance.

| Terrain | R5 original | Latest original | R5 with tracking check | Latest with tracking check |
|---|---:|---:|---:|---:|
| Stair descent | 64/64 | 64/64 | 42/64 | 34/64 |
| Slopes | 56/64 | 60/64 | 10/64 | 13/64 |

**How can a large heading error still pass?** For the primary non-flat routes, the [base evaluator](multiskill_20261206/scripts/eval_multiskill_dp.py) latches goal attainment at any tick when the robot has traveled far enough and is within 3.5 m laterally. The final check also requires survival, sufficient minimum base height and bounded joint-limit excess. The [diagnostic layer](r6_allterrain_20261219/r6e/scripts/eval_r6e_diag.py) records peak yaw and lateral drift without using either as a full-episode veto. One passing descent by the latest candidate reached 56.88° of yaw error.

These results are from simulation. Non-flat trials used straight commands only. Slip is a proxy based on the horizontal speed of the loaded sole center. Commanded turns on non-flat terrain, tangential slip at contact points and hardware performance of the latest candidate remain unverified.

<a id="map"></a>
## Code map

| Topic | Entry points |
|---|---|
| Robot parameters, reference pose and teacher tools | [Hardware contract](g1_hardware_dp_20261123/contract.json) · [Upper-body reference](g1_reference_continuity_20261121/) · [Shared runtime](ref_runtime/) |
| Cameras and earlier models | [Head camera](g1_head_stairs_20261127/) · [Waist D455](g1_waist_d455_20261201/) · [Heightmaps and PointMaps](g1_waist_heightmap_20261201/) |
| Early experiments, handback and system identification | [RL fine-tuning](sim2real_20261215/) · [First IL round](il_20261215/) · [Fifth IL round](il_r5_20261215/) · [Frozen R5 diagnostics](sim2real_dr_20261215/r5_sysid_20261219/scripts/) |
| Training, evaluation and export | [Multi-skill base](multiskill_20261206/scripts/) · [R6 versions](r6_allterrain_20261219/) · [TensorRT export](multiskill_20261206/scripts/export_multiskill_trt.py) |
| Historical deployment code and independent reviews | [Controller snapshots](audits/deployment_20261214/snapshots/) · [R5](audits/R5-independent/) · [R6E](audits/R6E-audit/) |

The historical snapshots contain several candidate implementations. Running on hardware requires a separate, complete deployment package.
