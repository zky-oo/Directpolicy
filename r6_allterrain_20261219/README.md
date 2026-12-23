# R6 全地形策略

2026-12-23 的代码快照。最新实验权重为 `fusion_plus1600`。表中列出它的训练来源，权重文件需另行提供。保留 R5 和 S400 用于对照，未切换机载版本。

| 阶段 | 在上一阶段基础上新增的优化步 | 权重 SHA-256 前缀 | 代码 |
|---|---:|---|---|
| R5 distill | 起点 | `c3864af936e3` | [多技能训练与蒸馏](../multiskill_20261206/scripts/) |
| R6C R1 | 2,000 | `1101e6cd8e71` | [训练](r6c_r1/scripts/train_r6c_single_gpu.py) |
| R6D S400 | 400 | `f01ec85b8a72` | [启动参数](r6d/train_p10_s400_v2/run.sh) |
| R6E-Fix fusion_plus1600 | 1,600 | `05494cb0f56b` | [训练](r6e_fix/scripts/train_r6e_fix_single_gpu.py) |

[早期 R6](scripts/)、[R6B](r6b/scripts/)、[R6C R2](r6c_r2/scripts/)、[R6D](r6d/scripts/) 和 [R6E](r6e/scripts/) 保留了对照实验和共享模块。两次 600 步实验的权重均未接入上表的训练链。

## R6E-Fix 入口

| 用途 | 脚本 |
|---|---|
| 前进和转向采集、恢复窗口筛选 | [常规采集](r6e_fix/scripts/collect_r6e_fix_vy0_regular.py) · [恢复判定](r6e_fix/scripts/r6e_fix_recovery.py) |
| 索引、部署指令采样、覆盖检查 | [索引](r6e_fix/scripts/build_r6e_fix_indices.py) · [采样](r6e_fix/scripts/r6e_fix_deploy_candidate_sampler.py) · [统计](r6e_fix/scripts/audit_r6e_fix_deploy_stats.py) |
| 相邻计划融合和一致性测试 | [递归融合](r6e_fix/scripts/r6e_fix_action_fusion.py) · [CPU 测试](r6e_fix/scripts/test_r6e_fix_action_fusion_cpu.py) |
| 历史训练和配对评估流程 | [S400 加训 1,600 步](r6e_fix/scripts/r6e_fix_fusion_large_queue.py) · [R5 与最新版冻结评估](r6e_fix/scripts/eval_r5_latest_612261.py) |
| 常规评估和坡度配置 | [评估](r6e_fix/scripts/eval_r6e_diag_regular.py) · [名义坡度上限 25°](r6e_fix/scripts/r6e_fix_slopes_cap.py) |

队列脚本会提交实际任务。脚本保留了原训练机的路径、设备编号、数据索引、权重校验和输出目录约束。运行前应单独准备仿真环境、资产、数据、归一化参数和权重，并核对路径与锁。历史对照和最新常规评估的种子及坡度设置有差异，跨批次分数不能直接配对。

## 只读复核已有结果

在具有原始 `queue/r5_latest_612261_state.json` 和 `evals_r5_vs_fusion_plus1600_612261/` 输出的环境中，从本仓库的 `r6_allterrain_20261219/r6e_fix/` 目录执行以下命令。

```bash
python3 -B scripts/summarize_r5_latest_612261.py
python3 -B ../../audits/R6E-audit/r5_latest_review.py
```

第一条汇总两臂结果。第二条核对已完成配对的文件哈希、地形、种子、延迟和摩擦设置，并单列原本合格且峰值绝对偏航不超过 20°、峰值绝对横移不超过 0.5 m 的非平地直行样本。这两个阈值只用于补充分析，原始判定保持不变。

本轮按要求在 16/56 份结果时停止，只完成下楼和斜坡的 128 组配对。不能据此推断全地形或真机表现。
