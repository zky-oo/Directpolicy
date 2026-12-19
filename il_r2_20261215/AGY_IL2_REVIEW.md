# Round-2 IL (`il_r2_20261215`) 独立审查与加固总结

> 约束执行确认：未修改 `/data/g1_stairs_work/il_r2_20261215/scripts/` 下任何原始脚本（`collect_il2_online.py`、`collect_il2_windows.py`、`collect_il2_case.py`、`train_il2.py`、`eval_r2.py`、`onboard_r2.py`），未修改 `/data/g1_stairs_work/multiskill_20261206/` 与任何既有数据/日志，未向 `g1-orin` 下发改动，也未启动任何 GPU 训练或仿真任务；所有验证均在 `CUDA_VISIBLE_DEVICES=''` 下离线 CPU 完成。

---

## 1. 原始 R2 链路与 `smoke_holdout` (`seed 61215031`) 只读审查要点

1. **原始脚本核心发现**（对比 `collect_il2_online.py` / `collect_il2_windows.py` / `collect_il2_case.py` / `train_il2.py`）：
   - `collect_il2_online.py` 与 `collect_il2_case.py` 在核心逻辑（白名单分划：`TRAIN_SEEDS=61215011..61215018`、`VALIDATION_SEEDS=61215031..61215034`、`ANCHOR_SEEDS=61215051..61215058`，`dt=0.02`/`sim_dt=0.002`/`delay=20` substep 队列时序与 `branch_prefix_sha256 == diagnostic_prefix_sha256` 对拍、`stateless_hard_and_arm_clip_verified_against_500hz_delay_queue_before_slew`）上是严密的。
   - **原始 `train_il2.py` 存在 4 个可加固/漏洞点**（因此未改原文件，单独交付 `train_il2_guarded.py`）：
     1. 仅检查 `split` 字符串与 `len(seeds)`，未强制核验具体 `seed` 属于对应 split 白名单及严格跨 split 互斥；
     2. `anchor` 门禁仅按总行数/单 `(terrain, seed)` 核验，未核验单地形去重 `(seed, env, tick) >= 64`、去重轨迹 `(seed, env) >= 8` 以及 `flat` 站立零指令与运动非零指令的双重去重覆盖；
     3. 固定跑满 `--steps`（小样本下高重复采样过拟合风险），未按各地形样本量做 `max_repeats` 上限封顶与 `stairs_up`/`stairs_down` 50/50 严格配平；
     4. 仅在最后一步保存末轮权重，缺乏运行中（1/3、2/3、final）基于离线 `validation` split 的 best-checkpoint 选择机制。
   - **可观测性缺口**：`collect_il2_online.py` 的 `il2_manifest.json` 仅记录 `saturation_run_substeps`，未显式落盘 `max|sent - rate|`、`max|Δsent|`、`max|dq_substep|`、`|tau|/limit >= 0.95` 相邻变号翻转，且未在统一结构中保存所有被拒绝 branch 的终局进度/侧偏指标。

2. **`smoke_holdout` (`stairs_down`, `seed 61215031`, `--r2-onboard`, `delay_substeps=8`) 只读回读**：
   - 位置：`/data/g1_stairs_work/il_r2_20261215/smoke_holdout/validation/stairs_down_s61215031_d8/` 与 `collect_il2_smoke_check.json`。
   - `diagnose`：`16` envs 中 `15/16` 通过/存活（`env 12` `failure_recovery`，`risk_tick=251`；`5` 个 `maintenance` 候选 `env 0, 5, 8, 11, 14`）。
   - `lead15`：`15/16` 通过/存活（原失败 `env 12` 恢复行走到 `dx_m=5.24`，原通过 `env 11` `maintenance` 跌倒 `dx_m=3.03, min_h=0.342`）；`outcome_counts` 为 `maintenance/accepted: 2`（`env 0, 5`）、`maintenance/sustained_500hz_effort_saturation: 2`（`env 8, 14`）、`maintenance/failed_or_reset_before_terminal: 1`（`env 11`）、`failure_recovery/failed_final_tile_exit_or_lateral_envelope: 1`（`env 12`）。

---

## 2. 加固训练脚本 `train_il2_guarded.py` 与 CPU 单元测试

- 新增文件：
  - `/data/g1_stairs_work/il_r2_20261215/scripts/train_il2_guarded.py`（SHA-256: `953eb433b95bf637c6cc4197754239a52c11e07d5d73ecd3b117f5f7f09439f6`）
  - `/data/g1_stairs_work/il_r2_20261215/scripts/test_train_il2_guarded.py`（SHA-256: `bacb429b2e9441b0a053fbf2430fe495628517341edec60b8be5735897de9de4`）
- 核心加固项：
  1. **严格 Seed 白名单与互斥**：`validate_panel_splits()` 校验 `train in 61215011..61215018`、`validation in 61215031..61215034`、`anchor in 61215051..61215058` 及跨 split 零重叠。
  2. **去重 Anchor 多样性与 `flat` 去重覆盖**：`audit_anchor_coverage()` 对 7 种地形核验去重 `(seed, env, tick) >= 64`、去重轨迹 `(seed, env) >= 8`；并对 `flat` 的 `zero_cmd`（`max(|cmd|) < 1e-3`）与 `moving_cmd`（`norm(cmd) > 0.05`）均按去重 `(seed, env, tick)` 分别计数 `>= 8`，防止同一 `(seed, env, tick)` 重复条目绕过门槛。
  3. **自适应步数封顶与 50/50 地形均衡**：`build_recovery_schedule()` 按 `max_feasible_steps = (2 * max_repeats * min_terrain_n) // batch_recovery` 封顶（默认 `max_repeats=8`），每 batch 严格 1:1 采样 `stairs_down`/`stairs_up`。
  4. **中期估值与单份最优 `candidate.pt`**：在 `compute_eval_steps()`（1/3、2/3、final）于内存追踪最优 `(first4_rad, all20_leg_rad)` EMA 权重，末轮统一落盘单一 `candidate.pt` 并过 `run_standing_probe()`。
- CPU 测试验证（`CUDA_VISIBLE_DEVICES='' /data/g1_stairs_work/hsgym/bin/python3 -B /data/g1_stairs_work/il_r2_20261215/scripts/test_train_il2_guarded.py`）：
  - 输出 `TEST_TRAIN_IL2_GUARDED_ALL_PASS`（涵盖错 split/seed 拒绝、重复 anchor triple 拒绝、`flat` 单状态重复 triple 绕过拦截、schedule 步数封顶与 50/50 配平、1/3+2/3+final best checkpoint 选择）。

---

## 3. 紧固版 500 Hz Substep 离线审计 `audit_il2_substeps.py` 与实测诊断指标

- 新增文件：
  - `/data/g1_stairs_work/il_r2_20261215/scripts/audit_il2_substeps.py`（SHA-256: `d5a2b8d1ccf9cb885c17186d20e511145202c0e19b334951a2ee4280ccd1d890`）
  - `/data/g1_stairs_work/il_r2_20261215/scripts/test_audit_il2_substeps.py`（SHA-256: `43df1030b76ffc24454de545763f7ca5b7f0c5032355312646dc284da48b3adc`）
- 严格校验与真实混合布局兼容加固：
  1. 强制存在 `dt`、`sim_dt`（无静默默认值，并校验 `0.02 / 0.002`）及 `reset`；
  2. 强制 `delay_ticks`、`start_tick`、`horizon` 为纯整型（拒绝 `bool`、浮点含 `20.0`/`20.5`、字符串）；
  3. 强制 `tau` 维度为 `(T, N, 10, 29)`（拒绝 3D 或非 29 维列）；
  4. 强制存在 `step` 整型数组且严格等于 `0..T-1`（拒绝缺失、浮点、缺 tick 或乱序）；
  5. **真实 `branch` 混合列宽兼容（`29/29/6/29`）**：对 `rate_target`、`sent_target`、`dq_substep` 各自独立校验列宽（仅允许 `6` 或 `29`，拒绝其他非法宽度）并经 `_extract_load6_indices()` 分别映射回 `LOAD_JOINTS`，覆盖实机 branch 采集布局（`collect_il2_online.py` `212` 行 `rate/sent=29` 与 `eval_r2.py` `175` 行 `dq_substep=6`）并与 `6/6/6/29` 及 `29/29/29/29` 实测数据完全等值对拍。
- 对 `/data/g1_stairs_work/il_r2_20261215/diag/r5_down_onboard_lead15/trace.npz`（`delay_ticks=20`，有效 200 个 2 ms substep 窗口）的客观离线审计读数（仅报告实测值，不额外定义保护阈值）：
  - **Env 3**（`start_tick=323`，有效 substep `[3250, 3450)`）：
    - Overall：`max|sent - rate| = 0.52934 rad`，`max|Δsent| = 0.52934 rad`，`max|dq_substep| = 32.96199 rad/s`，`total_sat95_adjacent_sign_flips = 0`，`max_sat95_run_substeps = 3`。
    - `left_ankle_pitch_joint`：`max|sent - rate| = 0.52934 rad`（`substep=3385`, `tick=338, s=5`, `t_sw=+0.31 s`, `rate=-0.33474`, `sent=0.1946`），`max|Δsent| = 0.52934 rad`，`max|dq_substep| = 29.34333 rad/s`。
    - `left_ankle_roll_joint`：`max|sent - rate| = 0.04328 rad`，`max|dq_substep| = 32.96199 rad/s`。
  - **Env 6**（`start_tick=358`，有效 substep `[3600, 3800)`）：
    - Overall：`max|sent - rate| = 0.91659 rad`，`max|Δsent| = 0.89463 rad`，`max|dq_substep| = 40.11639 rad/s`，`total_sat95_adjacent_sign_flips = 1`，`max_sat95_run_substeps = 2`。
    - `left_ankle_pitch_joint`：`max|sent - rate| = 0.91659 rad`（`substep=3775`, `tick=377, s=5`, `t_sw=+0.39 s`, `rate=-0.62939`, `sent=0.2872`），`max|Δsent| = 0.89463 rad`，`max|dq_substep| = 29.50355 rad/s`，存在 `1` 次 `>=95%` 相邻力矩符号翻转（`substep 3775 -> 3776`: `tau = [-35.0, +35.0] N·m`, `tau_ratio = [-1.0, +1.0]`）。
    - `left_ankle_roll_joint`：`max|sent - rate| = 0.37981 rad`（`substep=3775`），`max|Δsent| = 0.37981 rad`，`max|dq_substep| = 40.11639 rad/s`。
    - `right_ankle_roll_joint`：`max|sent - rate| = 0.05781 rad`（`substep=3664`），`max|dq_substep| = 26.52185 rad/s`。
- CPU 回归测试验证：输出 `TEST_AUDIT_IL2_SUBSTEPS_ALL_PASS`。

---

## 4. 下一轮可选独立诊断 Hook：`collect_il2_audited.py`

- 新增文件：
  - `/data/g1_stairs_work/il_r2_20261215/scripts/collect_il2_audited.py`（SHA-256: `50c81c9419cac9974c54235dd0b02612ab52aa15908170009c96542736216f4a`）
  - `/data/g1_stairs_work/il_r2_20261215/scripts/test_collect_il2_audited.py`（SHA-256: `440642d89fa1ca21663bebf41276a36de4797d57a137198e89d829a2ae2b1eb2`）
- 设计与修复要点（完全不改 `collect_il2_online.py`）：
  1. 在 `make_hook()` 中延迟导入 `collect_il2_online`（离线提取无需 `IL2_SPEC` 环境变量）；子类 `AuditedOnlineCollector.finish()` 直接使用 `Path(self.args.output)` 写出独立 `il2_substep_audit.json`（不修改原 `il2_manifest.json` 契约），并直接读取 `w.start_tick`（移除原 `getattr(w, 'start_tick', planned[eid])` 默认值对 `self.planned` 的无条件索引，缺失 `self.planned` 时也可正常完成）。
  2. 为所有 branch（**含被拒绝 branch**）记录：500 Hz `audit_effective_substep_window`、`final_progress_from_origin_m`、`max_lateral_from_initial_m`、`manifest_accepted` / `manifest_rejection`、各脚本/harness 代码 SHA-256 及显式 `missing_audit_items`。
  3. **`post_root` 首次终止截断**：`extract_trajectory_envelope()` 强制依据 `live` 找到首次 `False` 终止 tick `end_idx` 截断，避免失败局环境 reset 后的位置污染进度与侧偏指标（已验证对 `il1_down_onboard_lead15_replay` `env 6` 正确截断至 `live_tick_count=291`，`final_progress_from_origin_m=1.294662`）。
  4. **严格分离诊断完整性与训练资格**：本模块定位为诊断/审计记录，`audit_complete` 与 `audit_complete_branch_count` 仅反映审计信息是否完整无缺；而 `qualified_for_training` 在所有 branch 与 batch 层级一律为 `False`、`qualification_status` 一律为 `'pending_review'`（包括 `manifest_accepted=True` 的 `validation`/`maintenance` branch），并在 `non_qualification_reasons` 显式列出 `'pending_review'` 及各类拒绝/缺失原因，由后续准入闸门（如 `train_il2_guarded.py`）决定训练资格。
- CPU + 现有 `diag` 离线验证（`test_collect_il2_audited.py` -> `TEST_COLLECT_IL2_AUDITED_ALL_PASS`）：
  - Mock `OnlineCollector`（无 `self.out`、无 `self.planned`、带 `self.args.output` 与 `r2_compact_hook=True`）在临时目录实际调用 `hook.finish()` 验证落盘 `il2_substep_audit.json`。
  - 真实 `diag/r5_down_onboard_lead15/trace.npz` 映射为 `29/29/6/29` 混合布局后调用 `AuditedOnlineCollector.finish()` 离线回归：使用一次加载 `list(z[...])` 避免 `NpzFile` 循环重复解压内存膨胀，并验证其 `envs 3, 6` 审计结果与 `6/6/6/29` 完全一致。
  - 离线实测 `diag/r5_down_onboard_lead15/trace.npz`（`envs 3, 6`，均 `audit_complete=True`、`live_tick_count=700`、`qualified_for_training=False / pending_review`、`['pending_review', 'no_il2_manifest']`）与 `diag/il1_down_onboard_lead15_replay/trace.npz`（`envs 6, 8`，其中 `env 6` `live_tick_count=291`、`prog_m=1.294662`，`env 8` `live_tick_count=700`、`prog_m=7.293625`）。

---

## 5. 原始文件只读完整性和 SHA-256 核验

以下原始文件均保持未修改（核验时间 `2026-12-15`）：
- `collect_il2_online.py`: `da63042e03ff5c1ee0378bad0f857679db2289920237b99514f369cf755729d6`
- `collect_il2_windows.py`: `bc47af66fae66a07f4393362eb4a3d6e7185cf5791ea3657fbd2ba9661b3910a`
- `collect_il2_case.py`: `798f7f3d72a7be6c3116879f2428d37a147234b8005c2f1b8ca3daf298d01641`
- `train_il2.py`: `84c1851c46afebb139353c946c4af55521aedfbdf3d9e5abb3f6200ae216d062`
- `eval_r2.py`: `c0a7631329099a6563eb73ca7f7adab36b26e6a96c6979d6cdebfc68386efd5b`
- `onboard_r2.py`: `7c5aff72bae31a5707901f4980aef914a35be14b964f2d0cb6cc81a191d50b8c`
