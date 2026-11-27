# Directpolicy

面向 Unitree G1 的深度条件全身扩散策略。当前训练配方从随机初始化训练一个共享学生策略，覆盖上楼、下楼和斜坡。以 10 帧本体观测和 4 帧因果深度为输入，使用动作因果注意力、观测交叉注意力和上身参考。评估使用两步 DDIM，每 20 ms 重规划并下发关节目标。

## 数据

| 地形 | 原始示范 | 学生成功 | 教师接管纠正 |
|---|---:|---:|---:|
| 上楼 | 1,000 | 125 | 125 |
| 下楼 | 1,000 | 125 | 125 |
| 斜坡 | 1,000 | 0 | 0 |

3,500 条轨迹参与同一轮训练。三类地形均衡采样，楼梯补充占每批四分之一。原始示范使用录制的上身参考，补充数据与闭环评估使用 [固定上身参考](config/reference_pose.json)。网络生成全身关节目标。

准备项目已有的原始语料清单、500 条楼梯补充清单、清单引用的 HDF5 文件，以及按源文件 SHA-256 索引的上身参考 HDF5。数据路径由清单提供。新机器应把 HDF5 放到清单引用的位置。数据准备会检查清单来源、动作来源、地形分区与深度帧可用时刻，再拟合只覆盖当前训练集的归一化。仓库托管代码与参考配置，数据、权重和仿真资产由运行环境提供。

## 训练

使用 Python 3.11 或 3.12。训练需要可用的 CUDA BF16 设备与匹配 CUDA 的 PyTorch。先在虚拟环境中安装对应的 PyTorch 和 [依赖](requirements.txt)。

```bash
python -m pip install -r requirements.txt

python src/prepare_routes.py \
  --base-manifest /path/to/original/manifest.json \
  --stair-replay /path/to/stair/collection/correction_manifest.json \
  --reference-pose config/reference_pose.json \
  --out data/stair-slope

python src/train_g1.py \
  --manifest data/stair-slope/manifest.json \
  --normalizer data/stair-slope/normalizer.json \
  --upper-reference /path/to/upper_reference.h5 \
  --stair-slope-only config/reference_pose.json \
  --run-dir runs/stair-slope --steps 35000 --seed 101 --export-for-eval
```

训练入口支持 `--preflight` 检查一个批次的前向、梯度及离线指标。续跑同一轮时，在原命令后加 `--resume runs/stair-slope/last.pt`。完成后使用 `student_final.pt`、`training_manifest.json`、此次拟合的 `normalizer.json` 和固定参考配置。

## 闭环评估

需要已配置的 RPL/Holosoma 与 Isaac Gym、项目的固定场景计划，以及与仿真版本匹配的原生记录器。仓库的 `reference/` 提供项目记录器的源码副本。用 `--native-python` 指定已安装的 Isaac Gym shell 启动器，或者直接在可导入 Isaac Gym 的环境运行每个场景。仿真仓库应提供原有 RPL 教师检查点和 `teacher_screening/body_joint_mapping.json`。场景计划的 `cases` 沿用项目的 `mode=matched` 格式，每项包含场景名、分组、地形列数、采样种子和环境行。

```bash
python src/evaluate_routes.py \
  --plan /path/to/frozen/plan.json \
  --checkpoint runs/stair-slope/student_final.pt \
  --training-manifest runs/stair-slope/training_manifest.json \
  --normalizer data/stair-slope/normalizer.json \
  --reference-pose config/reference_pose.json \
  --sim-repo /path/to/rpl-sim-repo \
  --recorder-tools reference \
  --output artifacts/stair-slope-eval
```

2026-11-23 的原始 50 Hz 仿真评估中，上楼 **39/40**，下楼 **37/40**，斜坡 **32/40**。

## 源码

- `src/prepare_routes.py`、`src/train_g1.py` 与 `src/teacher_recording_v2/` 提供数据准备、训练与 HDF5 读取。
- `src/policy.py`、`src/g1_noise.py` 和 `src/reference_training.py` 实现策略、噪声调度和动作衔接损失。
- `src/student_adapter.py`、`src/reference_control.py` 和 `src/evaluate_routes.py` 提供闭环学生运行入口。
- `experiments/` 保留楼梯回放采集及历史对照脚本。这些脚本使用原训练机的仿真目录和实验产物。
