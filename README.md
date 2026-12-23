# DirectPolicy · Unitree G1 全地形运动控制

**简体中文** · [English](README.en.md) · [R6 实验索引](r6_allterrain_20261219/README.md) · [独立复核](audits/)

DirectPolicy 让 Unitree G1 根据腰部 RealSense D455 深度图、机体状态和速度指令，直接生成 **29 个关节的位置目标**。同一套学生策略处理平地、上楼、下楼、斜坡、沟隙、低平台和梅花桩。本项目研究当脚落在预期位置之外时，机器人能否结合后续观测和动作历史恢复换脚、保持航向。

**研究状态 · 2026-12-23**

R5 是历史机载策略的来源，S400 是仿真研究基线，`fusion_plus1600` 是最新冻结候选。候选在标称仿真条件下多通过 6 局，在低摩擦不对称条件下少通过 1 局。下楼直行质量仍有回退，尚未证明真机表现改善。训练和评估均已停止。

[控制链](#control) · [训练流程](#training) · [运行与复核](#reproduce) · [结果与边界](#results) · [代码地图](#map)

<a id="control"></a>
## 从深度图到关节目标

```mermaid
flowchart LR
  D["腰部深度与采集时姿态"] --> P["4 帧稀疏 PointMap"]
  S["本体历史、指令、上身参考"] --> T["条件 Transformer"]
  P --> T
  T --> A["两步 DDIM · 20 拍动作"]
  A --> F["4 拍前缀递归融合"]
  F --> C["延迟、限幅、限速、PD 投影"]
  C --> G["G1 或仿真环境"]
  G --> D
  G --> S
```

| 环节 | 实际使用的信息 |
|---|---|
| [稀疏视觉记忆](g1_waist_heightmap_20261201/plan_b_pointmap/pointmap_sparse.py) | 按已走距离回看约 0.54、0.36、0.18 和 0 m。历史不足时按时间回退。将采集时的深度投影到当前航向坐标系，保留有效性和帧龄。单样本 PointMap 形状为 `[4, 4, 54, 96]`。 |
| [状态与指令](multiskill_20261206/scripts/train_dp_ddp_r5.py) | 数据接口提供 10 拍历史，[当前模型](g1_waist_heightmap_20261201/plan_b_pointmap/pointmap_cmdcfg.py)默认编码最近 4 拍。输入包括上一拍目标 `last_target`、速度有效标志、指令和上身参考。部署关注前进与转向，主动侧移仅单列诊断。 |
| [两步扩散](g1_waist_heightmap_20261201/plan_b_pointmap/pointmap_cmdcfg.py) | 每 20 ms 重规划一次。两步 DDIM 联合预测关节目标和未来状态。动作序列为 `20 × 29`，覆盖 0.4 s。地形高度扫描用于训练时约束落脚，在线策略从深度构造 PointMap。 |
| [执行与反馈](multiskill_20261206/scripts/pointmap_student_runtime.py) | 保存 4 拍前缀，前 3 拍与上一份已融合计划的后 3 拍对齐。稳定移动或转向时新计划占 75%，站立时占 25%。变令时减小旧计划权重。每拍取当前目标，随后再次规划。 |

[机载控制链仿真](il_r2_20261215/scripts/onboard_r2.py)以 500 Hz 处理低层指令，策略频率为 50 Hz。分析故障时要分别对齐策略输出、延迟和裁剪后的目标、低层实际下发值以及关节实测值。它们可以在同一时刻相差很大。

<a id="training"></a>
## 训练流程

### 1. 从专长教师得到统一学生

1. **训练和筛选教师**　按地形[训练强化学习教师](multiskill_20261206/scripts/train_multiskill_teacher.py)，再用[筛选工具](ref_runtime/reference/teacher_screening/screen_teachers.py)验证。教师可访问仿真特权信息。推理时由一个学生策略覆盖七种地形。
2. **采集示范**　[记录深度和轨迹](multiskill_20261206/scripts/collect_multiskill_depth.py)，将观测、相机标定、动作和时间戳按回合写入 HDF5。[检查数据](multiskill_20261206/scripts/audit_phase2_dataset.py)后按训练索引和归一化参数构造样本。锚点 `t` 使用 `t−9…t` 的历史，监督 `t…t+19` 的动作，并读取末动作后的状态。
3. **迭代模仿学习**　用[多卡训练](multiskill_20261206/scripts/train_dp_ddp.py)得到学生，再让学生闭环运行，通过 [DAgger](multiskill_20261206/scripts/collect_multiskill_dagger_r5.py) 收集它实际访问的状态及教师纠正。数据聚合能增加恢复示例，但相邻窗口可能都来自同一次失误。
4. **蒸馏引导能力**　[R5 蒸馏入口](multiskill_20261206/dp_final_r5_distill/launch.sh)以 R4 初始化教师和学生，用冻结教师的第二步无分类器引导（CFG，倍率 1.25）训练单分支学生。[另一个 R5 启动脚本](multiskill_20261206/dp_final_r5/launch.sh)从 R4 单独训练 6,000 步，属于平行实验。

### 2. 从 R5 到最新候选

| 权重 | 从何处继续 | 本段优化步 | SHA-256 前缀 | 本段重点 |
|---|---|---:|---|---|
| [R5 distill](multiskill_20261206/scripts/stage4_distill_r5.py) | R4 | 2,400 | `c3864af936e3` | 两步推理路径蒸馏 |
| [R6C R1](r6_allterrain_20261219/r6c_r1/scripts/train_r6c_single_gpu.py) | R5 distill | 2,000 | `1101e6cd8e71` | 加入学生历史与动力学扰动下的纠正数据 |
| [R6D S400](r6_allterrain_20261219/r6d/train_p10_s400_v2/run.sh) | R6C R1 | 400 | `f01ec85b8a72` | 创建机器人实例前设置左右足摩擦，改进控制链对齐 |
| [R6E-Fix fusion_plus1600](r6_allterrain_20261219/r6e_fix/scripts/r6e_fix_fusion_large_queue.py) | S400 | 1,600 | `05494cb0f56b` | 递归动作融合、部署指令采样、低地面摩擦上楼补采 |

R5 之后沿这条路径累计更新 4,000 步。R6C R2、R6D 的其他终点和两版 600 步实验都是对照分支。早期 [Sim2Real DR 教师微调与蒸馏](sim2real_dr_20261215/scripts/)也有独立训练流程。

### 3. R6E-Fix 如何完成一轮更新

- **采集和筛选**　冻结 S400，分别记录学生实际执行历史与教师标签。在[接管和恢复判定](r6_allterrain_20261219/r6e_fix/scripts/r6e_fix_recovery.py)中区分定时接管、风险触发、立即恢复与延迟恢复。动力学域随机化（DR）覆盖延迟、摩擦、质量、质心和 PD 参数等因素，各批配置不同。
- **建索引和采样**　[合并索引](r6_allterrain_20261219/r6e_fix/scripts/build_r6e_fix_indices.py)从 4,803 条轨迹增加至 4,888 条，新增 85 条低地面摩擦上楼记录。[采样器](r6_allterrain_20261219/r6e_fix/scripts/r6e_fix_deploy_candidate_sampler.py)优先覆盖零侧移、转向和恢复窗口，并限制重复。训练前排除评估种子，校验权重与抽样计划。
- **优化与检查**　[训练器](r6_allterrain_20261219/r6e_fix/scripts/train_r6e_fix_single_gpu.py)组合扩散预测、[相邻计划一致性](r6_allterrain_20261219/r6e_fix/scripts/r6e_fix_action_fusion.py)、[落脚几何](g1_waist_heightmap_20261201/foothold_loss.py)和相对冻结 R5 的平地保真损失。批量 64，梯度累积 2 次，峰值学习率 `5e-6`，预热 40 步。1,600 步共 204,800 次主抽样，含重复。每 400 步检查关闭 CFG 与第二步 CFG 两种模式。
- **冻结评估**　固定第 1,600 步的 EMA 权重，和同期 S400 在相同种子、环境号、难度和工况下配对。比较闭环完成、存活、航向和横向偏移。没有用评估集挑选中间权重。

<a id="reproduce"></a>
## 运行与复核

### 只读查看

在有 Git 和 Python 3 的环境中，下面的命令可查看纯 CPU 汇总工具的输入格式，无需安装仿真器。

```bash
git clone https://github.com/zky-oo/Directpolicy.git
cd Directpolicy
python3 -B r6_allterrain_20261219/r6e_fix/scripts/summarize_r5_latest_612261.py --help
```

如果已在原目录放回 `queue/r5_latest_612261_state.json` 和 `evals_r5_vs_fusion_plus1600_612261/`，可从仓库根目录复核最后一轮已完成的配对。第一条 Python 命令汇总结果，第二条核对哈希与配对并单列直行质量。

```bash
cd r6_allterrain_20261219/r6e_fix
python3 -B scripts/summarize_r5_latest_612261.py
python3 -B ../../audits/R6E-audit/r5_latest_review.py
```

### 准备训练环境

仓库提供源码、启动参数和审查工具。复现实验还需要以下外部资源。

| 资源 | 需要准备的内容 |
|---|---|
| 运行环境 | Linux、NVIDIA GPU、CUDA 兼容的 PyTorch、Isaac Gym、Holosoma、Warp、NumPy、h5py。检查 [环境设置](g1_waist_heightmap_20261201/stage3_env.sh) 和 [启动包装脚本](multiskill_20261206/scripts/run_3090_data.sh) 中的绝对路径、GPU 编号与缓存目录。 |
| 仿真与训练数据 | 机器人和地形资产、分地形教师权重、HDF5 轨迹、训练和验证索引、归一化文件、独立探针样本。 |
| 复现实验 | 对应的初始与参考权重、预检生成的采样摘要、历史结果与队列状态。公开仓库没有打包这些文件、真机原始日志或 TensorRT 引擎。 |

<details>
<summary>已有原始训练环境和资产时，如何只复算最新候选的采样计划</summary>

以下示例沿用原目录布局，额外排除后来 R5 对照使用的种子。命令会在新建目录下写入计划和审计结果，优化步数为零。训练器在导入阶段就依赖 Isaac Gym。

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

先读取 `$out/sampling_audit.json` 和 `$out/deploy_acceptance_verdict.json`，检查阻断原因，再比对 `primary_ids`、`episode_idx`、`anchor_tick` 和 `want_pair` 四个数组的 SHA-256。接着查阅[原始编排](r6_allterrain_20261219/r6e_fix/scripts/r6e_fix_fusion_large_queue.py)中的 `stage3_preflight_1600`、`stage4_train_once` 及评估阶段。`--dry-run-verify` 用于检查前向、梯度与探针。实际训练另需通过部署采样门槛并显式启用训练。历史队列可自动采集、训练和评估，执行前需核对输出目录及设备。

</details>

<a id="results"></a>
## 结果与边界

### 完整七地形对照 · S400 与最新候选

`61225101…61225107`，每个地形 1 个种子、16 个环境，分别测试标称和低摩擦不对称条件下的 20 与 30 ms 延迟。深度加噪，主测关闭 CFG。各行是同期配对的合格局数，子集有重叠。

| 范围 | 每版局数 | S400 | 最新候选 | 净变化 |
|---|---:|---:|---:|---:|
| 主测总计 | 448 | 404 | 409 | +5 |
| 标称 | 224 | 205 | 211 | +6 |
| 低摩擦不对称 | 224 | 199 | 198 | −1 |
| 下楼 | 64 | 63 | 63 | 0 |
| 非平地最高难度 | 88 | 65 | 66 | +1 |
| 单列 CFG 诊断，平地和下楼 | 32 | 28 | 27 | −1 |

主测中 12 对由失败转为合格，7 对反向变化。净增来自上楼 2 局和梅花桩 3 局。低平台总数持平，标称多过 3 局、低摩擦少过 3 局。去掉平地 12 局含主动侧移的指令，两版分别为 404/436 和 409/436。低摩擦组同时更改地面和左右足摩擦，无法分离各自的贡献。相同地形在四种工况下重复使用，448 对不等于 448 个独立地形。

### 中止的直接对照 · R5 与最新候选

后来使用不同种子和[名义坡角上限 25°](r6_allterrain_20261219/r6e_fix/scripts/r6e_fix_slopes_cap.py)，只完成 16/56 份结果，共 128 对。下表的补充指标要求原判定合格，且整局相对初始航向的最大绝对偏航 ≤ 20°、最大绝对横移 ≤ 0.5 m。它用于检查直行质量，未用于选模或真机验收。

| 地形 | R5 原规则 | 候选原规则 | R5 加直行条件 | 候选加直行条件 |
|---|---:|---:|---:|---:|
| 下楼 | 64/64 | 64/64 | 42/64 | 34/64 |
| 斜坡 | 56/64 | 60/64 | 10/64 | 13/64 |

**为什么明显跑偏仍能合格？** 对主测中的非平地直行，[原评估器](multiskill_20261206/scripts/eval_multiskill_dp.py)在某一拍达到目标距离且该拍横移不超过 3.5 m 时记为到达。最终还检查存活、最低机身高度和关节越界。[诊断层](r6_allterrain_20261219/r6e/scripts/eval_r6e_diag.py)记录全程峰值偏航和横移，但它们没有直接否决权。最新版中有一次下楼的峰值偏航达到 56.88°，仍然合格。

这些结果来自仿真。非平地只测试直行，足滑指标使用受力时足底中心的水平速度作为代理。非平地主动转向、真实接触点滑移和最新候选的真机表现仍待验证。

<a id="map"></a>
## 代码地图

| 想了解的部分 | 入口 |
|---|---|
| 机器人参数、参考姿态与教师工具 | [硬件参数](g1_hardware_dp_20261123/contract.json) · [上身参考](g1_reference_continuity_20261121/) · [共享运行时](ref_runtime/) |
| 相机和历史模型 | [头部相机](g1_head_stairs_20261127/) · [腰部 D455](g1_waist_d455_20261201/) · [高度图与 PointMap](g1_waist_heightmap_20261201/) |
| 早期对照、交还与系统辨识 | [强化学习微调](sim2real_20261215/) · [IL 首轮](il_20261215/) · [IL 第五轮](il_r5_20261215/) · [冻结 R5 诊断](sim2real_dr_20261215/r5_sysid_20261219/scripts/) |
| 训练、评估和导出 | [多技能基座](multiskill_20261206/scripts/) · [R6 版本目录](r6_allterrain_20261219/) · [TensorRT 导出](multiskill_20261206/scripts/export_multiskill_trt.py) |
| 历史部署代码与独立复算 | [控制器快照](audits/deployment_20261214/snapshots/) · [R5](audits/R5-independent/) · [R6E](audits/R6E-audit/) |

历史快照记录了多个候选实现。仓库未提供可直接在真机上运行的完整部署包。
