# DirectPolicy — Unitree G1 全地形端到端两步扩散策略

面向 **Unitree G1 29-DoF** 人形机器人的端到端全身扩散运动控制策略（DirectPolicy）代码仓库。系统以腰部 RealSense D455 4 帧稀疏 3D PointMap 为视觉记忆，采用 2 步 DDIM 扩散策略、Stage-4 CFG 自蒸馏单分支 `D_c`、Sim2Real 动力学域随机化（DR）教师微调，以及 R6 全地形抗锁死 DAgger 采集与训练管线。

> **2026-12-23** 同步训练机项目源码和本地复核工具。详见 [R6E-Fix 训练链和冻结评估入口](r6_allterrain_20261219/README.md) 与 [独立复核及历史部署快照](audits/README.md)。

## 核心架构与控制规格

- **控制频率与动作分块**　50 Hz 策略控制，`HORIZON = 20`，4 步执行前缀与 overlap 融合，输出 **29-DoF** 全身关节目标。常规仿真子步为 5 ms，R6 机载控制链评估使用 500 Hz 时钟。
- **视觉记忆（`g1_waist_heightmap_20261201/plan_b_pointmap/pointmap_sparse.py`）**：腰部 RealSense D455 深度输入，维护 **4 帧稀疏 3D PointMap** 关键帧记忆（兼容在线/离线统一有界历史缓冲区）。
- **扩散采样与蒸馏（`cmdcfg_v3.py` / `stage4_distill_r5.py`）**：`cosine_zero_snr_v2` 噪声调度，**2 步 DDIM**（`99 → 49 → -1`），结合 `FootholdLoss` 落脚点约束与 Stage-4 CFG 自蒸馏单分支 `D_c`。
- **Sim2Real 鲁棒性**：覆盖 20–30 ms 动作/推理延迟（`4–6` 个物理子步）、PD 增益 / 质量 / CoM / 摩擦域随机化（DR）、水平推力扰动及抗锁死教师接管恢复机制。

## 目录结构总览

| 目录 | 定位与内容 | 代表入口脚本 |
|---|---|---|
| [`r6_allterrain_20261219/`](r6_allterrain_20261219/) | **R6 到 R6E-Fix** 全地形 DAgger、部署动作融合和冻结配对评估 | `train_r6e_fix_single_gpu.py`、`eval_r6e_diag_regular.py` |
| [`audits/`](audits/) | 独立复算、真机记录分析和历史控制代码 | `R6E-audit/r5_latest_review.py` |
| [`g1_hardware_dp_20261123/`](g1_hardware_dp_20261123/) | 硬件参数和策略导出 | `contract.json`、`export_policy.py` |
| [`sim2real_dr_20261215/`](sim2real_dr_20261215/scripts/) | **Sim2Real DR 主线**：DR 教师训练、压力门控、DP 蒸馏、Gate 2 评测、Run 3D–3F 诊断与 `r5_sysid_20261219/` | `train_dr_teachers.py`、`eval_teacher_dr_stress.py`、`train_dp_dr_distill.py`、`eval_gate2_suite.py`、`run3f/train_run3f.py` |
| [`multiskill_20261206/`](multiskill_20261206/scripts/) | **多技能 DirectPolicy 基座**：DDP 预训练、DAgger、Stage 0/4 CFG 自蒸馏、RL 微调、导出及 Group A/B 消融 | `train_dp_ddp_r5.py`、`stage4_distill_r5.py`、`eval_multiskill_dp.py`、`export_multiskill_trt.py` |
| [`sim2real_20261215/`](sim2real_20261215/) | 早期 Sim2Real RL 微调、压力评测、启动脚本与 `summary.md` | `scripts/train_dp_rl_sim2real.py`、`scripts/eval_sim2real_stress.py` |
| [`il_20261215/`](il_20261215/) – [`il_r5_20261215/`](il_r5_20261215/) | IL 切换与交接实验（r1–r5）：采集、训练、验证脚本及报告 | `il_r5_20261215/scripts/collect_il5_hook.py`、`r5_core.py` |
| [`ref_runtime/`](ref_runtime/) | 共享核心运行时：`rpl_training/`（环境/观测/奖励/课程配置）、`reference/`（录制/筛选/转移）、`src/`、`eval/`、`train/` 与 `teacher_screening/body_joint_mapping.json` | `rpl_training/train_agent.py`、`reference/teacher_screening/screen_teachers.py` |
| [`g1_waist_heightmap_20261201/`](g1_waist_heightmap_20261201/) | `foothold_loss.py`、`local_heightmap.py`、`eval_foothold_suite.py`、`stage3_env.sh` 及 `plan_b_pointmap/` 核心与单测 | `plan_b_pointmap/pointmap_cmdcfg.py`、`pointmap_sparse.py` |
| [`g1_waist_d455_20261201/`](g1_waist_d455_20261201/) | 腰部 D455 相机/指令配置、深度库、子步延迟及训练通用工具 | `waist_camera.py`、`waist_training_common.py`、`substep_delay.py` |
| [`g1_head_stairs_20261127/`](g1_head_stairs_20261127/) | `camera.json`、`cmdcfg_*.py`、`substep_delay.py` 及 AST 依赖闭包引用的底层模块 | `cmdcfg_v3.py`、`cmdcfg_policy.py` |
| [`g1_reference_continuity_20261121/`](g1_reference_continuity_20261121/) | 固定上身参考配置和历史运行代码，保留原始导入目录 | `reference_pose.json` |

## 主要训练与评估入口

### 1. R6 全地形 Sim2Real DAgger

- [最新 R6E-Fix 训练、评估和复核入口](r6_allterrain_20261219/README.md)
- 早期 R6 脚本位于 `r6_allterrain_20261219/scripts/`。

- 采集带延迟（20–30 ms）、PD/质量/CoM/摩擦 DR、水平推力扰动及抗锁死教师恢复的 HDF5 数据：`collect_r6_sim2real_dagger.py`
- 单卡训练 R6 全地形扩散策略（防锁死 `last_target` 正则、视觉槽位缓存增强、`p_uncond=0.15`）：`train_r6_single_gpu.py`

### 2. Sim2Real DR 教师与 DP 蒸馏（`sim2real_dr_20261215/scripts/`）

- DR 教师训练与压力门控：`train_dr_teachers.py`、`eval_teacher_dr_stress.py`、`run3f/train_run3f.py`、`run3f/preflight_run3f.py`
- 深度/DAgger 采集、DP 蒸馏与 Gate 2 套件评估：`collect_dr_depth.py`、`collect_dr_dagger.py`、`train_dp_dr_distill.py`、`eval_gate2_suite.py`
- 系统辨识与物理诊断：`r5_sysid_20261219/scripts/`、`run3f_diagnostics/`、`run3e_followup/`、`tests_dp_review/test_dp_review_fixes.py`

### 3. Multi-Skill DirectPolicy 基座（`multiskill_20261206/scripts/`）

- 教师训练与数据采集：`train_multiskill_teacher.py`、`collect_multiskill_depth.py`、`collect_multiskill_dagger_r5.py`
- 策略训练、Stage-4 自蒸馏、RL 与导出：`train_dp_ddp_r5.py`、`stage4_distill_r5.py`、`train_dp_rl_r7.py`、`export_multiskill_trt.py`
- 统一评测与消融：`eval_multiskill_dp.py`、`group_a/`、`group_b/`、`ablations/`、`native_reval/`

## 环境依赖与未托管资产

运行脚本需在训练主机/仿真环境中外部提供：

- **仿真与运行环境**：Linux CUDA GPU、Python（`hsgym` 环境）、PyTorch、Isaac Gym、`ref_runtime/thirdparty/holosoma`
- **已排除的大文件与运行产物**（不纳入 Git）：
  - 模型权重与导出文件：`*.pt`、`*.pth`、`*.onnx`、`*.engine`、`*.ckpt`、`teachers/`、`checkpoints/`、`dp_*/`、`snapshots/`
  - 数据集、日志与评测输出：`*.h5`、`*.hdf5`、`*.npz`、`*.npy`、`datasets/`、`evals/`、`logs/`、`results/`、`diag/`、`runs/`、`run3e_followup/outputs/`、`*.mp4`、`*.log`
  - 大体积清单/归一化文件：`normalizer.json`、`il_20261215/manifests/pre_switch_splits.json`、`il_r4_20261215/r4_handback_summary.json`
  - 第三方依赖、缓存、备份及凭据：`holosoma`、`hsgym`、`isaacgym`、`cache/`、`tmp/`、`._*`、`__pycache__/`、`*.bak*`、`.env*`、`.netrc`、密钥/token 文件

> 部分运行目录保留了启动和复核脚本，未提交运行产物。脚本内保留远端训练机路径 `/data/g1_stairs_work/...`。跨目录迁移时请同步调整 `sys.path` 与启动脚本环境变量。
