# Run 3E 隔离评测与 v2 模板说明

本目录（`scripts/run3e_followup/`）完全独立于正在排队的 `scripts/run3e/` 与冻结的 `scripts/run3e_diagnostics/`。

## 定位与真实边界（不虚报能力）
1. **`run_once_v2.sh` 是纯评测+早停模板（不含训练与恢复执行）**：冻结的 `train_dr_teachers.py` 不支持从外部拆段 `--stop-at-delta 50` 及优化器/LR 调度器 state 恢复。因此 `run_once_v2.sh` 只对已有 `+50` / `+100` 检查点做分阶段评测与早停，不会切管或替换现有 `scripts/run3e/run_once.sh`。
2. **正式 Gate 1 与 `+50` 试验提前停止规则严格分离（`eval_gate_check.py`）**：
   - `--mode formal-gate1`：严格要求 `schema_version == 'gate1_teacher_stress_v2_1'`、双地形×双工况、分母 (`16/24`)、SHA256、零非有限、全部 `paired_comparisons[*]['passed']` 为布尔 `True`、全部 `paired_checks` 与 `gate1_checks` 为布尔 `True`，并核对原始 `passed` 计数与 `episodes[*]['passed']`、`pass_rate`、`paired_comparisons.candidate_passed`、`paired_counts` 一致。
   - `--mode p50-early-stop`：严格按 `outputs/Run3E-diagnostics.md` §4.3 试验早停建议实现（与正式 Gate 1 完全分离，显式标记 `is_formal_gate1=False`、`gate1_passed=False`）：Clean 有行为失败（`passed < 16`）、出现非有限值，或两向 Clean `lower_torque_sat_hits` **均**高于 Run 3D 正式参考 (`553` / `268`) 且 Harsh 合计通过数 `< 47/48` 即触发 `EARLY_STOP`；否则为 `CONTINUE_TO_100`。
3. **文件锁局限**：`/tmp/g1_gpu_<gpu>.lock` 仅在遵守同一锁约定的自有脚本间互斥，无法阻止外部用户的无锁进程并发占卡。
4. **独立日志目录**：每次运行按 UTC 时间戳+PID 新建目录 `run3e_v2_<UTC>_pid<PID>/`，避免覆盖重试日志。
