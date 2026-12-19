# Round-1 Small-Scale Paired IL Experiment Plan (`/data/g1_stairs_work/il_20261215`)

## 1. Objective & Scope
Validate whether adding **current-tick (`t=0`) expert auxiliary supervision** on previously uncovered pre-switch student-executed DAgger frames improves unseen pre-switch prediction and closed-loop stair walking **without regressing** other terrains, chunk continuity, or standing stability — while keeping R5's frozen policy, datasets, and `sim2real_20261215/` outputs strictly untouched.

- **Frozen Baseline**: `/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt` (SHA-256 `c3864af936e3...`, EMA weights, step `2800`, normalizer SHA `0d17c96c730212fbfb4ca7a0459d51adb810da87a46666eca94a5a8a3faf19d8`, inference `TwoPassPointMapCmdCFG(..., cfg_mode='off', cfg_scale=1.0)`, `det_z0=True`).
- **Workspace**: `/data/g1_stairs_work/il_20261215/` (strictly isolated; all caches/tmp under `/data/g1_stairs_work/{cache,tmp}`).
- **Forbidden**: No new RL, no ONNX export/deployment to `g1-orin`, no interruption of Batch 2 (`PID 992061`), no `eval_sim2real_stress.py` (polluted stress), no modification of `/data/g1_stairs_work/multiskill_20261206/`.

## 2. Data Isolation & Pre-Switch Manifests (`manifests/pre_switch_splits.json`)
Source indices (read-only): `phase2_raw/dataset_index.json` + `dagger_r5/extra_merged_r5_index.json` (`3,752` total episodes).
Only **TRAIN/VAL stair DAgger** episodes (`source == 'dagger'` or `'/dagger_' in h5_path`) contribute pre-switch frames (`student_executed[t] == 1` within `[switch - 10, switch - 1]` prior to student->teacher switch, `train_window_valid[t] == 0`, `t >= 9`, `(depth_selected_indices[t] >= 0).all()`, `joint_limit_excess_physics[t] <= 10 deg`):

1. **`pre_switch_train`**:
   - `stairs_down`: all 9 official train DAgger seeds (`274` eps, `12,527` frames, `415` tail frames with `max_leg_diff > 0.10 rad`).
   - `stairs_up`: 3 of 4 train DAgger seeds (`31401, 31402, 34401`; `69` eps, `3,259` frames, `87` tail frames).
2. **`pre_switch_val_down_official`** (truly unseen official val):
   - `stairs_down`: official val DAgger seeds (`39301, 39302`; `32` eps, `1,427` frames, `33` tail frames).
3. **`pre_switch_val_up_holdout`** (complete held-out seed — *unseen only for this fine-tuning round*, since frozen R5 trained on all 4 train seeds; strictly excluded from BOTH `pre_switch_train` AND the anchor dataset):
   - `stairs_up`: seed `34402` (`stairs_up_r4_d6_34402`; `24` eps, `1,120` frames, `38` tail frames).

**Semantics & Causality Guarantees**:
- `state[:, 67:96]` preserved as true `executed_action[t-1]` (assertion error `< 1e-6`); `state[:, 61:64]` zeroed before normalization; `base_velocity_valid = False`.
- Supervision label `action` = current-tick expert `ep['action'][t]` (NEVER `executed_action[t]`).
- Zero future-step (`t=1..19`) action or future-state supervision on `pre_switch_train` frames.
- Causal depth selection (`depth_available_time[selected] <= time[t] + 1e-7`).

## 3. Paired Experimental Design (`ctrl_anchor_only` vs `il_t0_corr`)
Both runs initialize from `student_final.pt`, share `--seed 20261215`, bit-exact paired anchor batches and anchor-path RNG/noise (isolated RNG for `corr` stream + step-1 batch checksum logged), `weight_decay = 0.0` (no implicit weight decay so `ctrl_anchor_only` stays anchored with near-zero drift), `steps = 600`, `batch_anchor = 32`, `batch_corr = 16`, `lr = 1e-5 -> 1e-6` (cosine + `warmup = 60`), `ema_rate = 0.985`, `det_prob = 0.80`, `save_interval = 300`, `log_interval = 25`:

- **Control (`runs/ctrl_anchor_only`)**:
  - `L_total = L_anchor` (`3.0 * MSE(a[:, :4]) + 0.5 * MSE(a[:, 4:]) + 0.25 * MSE(s)` against frozen R5 on 7-terrain + flat/standing anchors).
- **Treatment (`runs/il_t0_corr`)**:
  - `L_total = L_anchor + 0.35 * L_corr_t0 + 0.15 * L_corr_keep`
  - `L_corr_t0 = MSE(pred_a_corr[:, 0, :], gt_a0_norm)` (masked STRICTLY to step `0` action only; zero gradient on `pred_a[:, 1:]` and `pred_s`).
  - `L_corr_keep = MSE(pred_a_corr[:, 1:4, :] - pred_a_corr[:, 0:1, :], ref_a_corr[:, 1:4, :] - ref_a_corr[:, 0:1, :])` (relative chunk-delta continuity retention vs frozen R5 without injecting future ground-truth labels).
  - Stratified `pre_switch_train` sampling: 70% `stairs_down` / 30% `stairs_up`; 35% tail (`leg_max_diff > 0.10 rad`) / 65% uniform.

### Explicit Adjustments vs Initial Draft
1. **Added `0.15 * L_corr_keep`**: preserves chunk delta smoothness `plan[1:4] - plan[0]` when pulling `plan[0]` toward expert `t=0`, without introducing any future ground-truth or state labels.
2. **Kept R5's causal keyframe pipeline fixed in Round 1**: isolates the single-step `t=0` correction effect before shifting to onboard-odometry keyframe selection + 20-step early-switch recovery branches in Round 2.
3. **Held out complete `stairs_up` seed `34402`**: provides trajectory/seed-isolated unseen `stairs_up` offline validation (`1,120` frames) alongside official unseen `stairs_down` val (`1,427` frames).

## 4. Verification & Acceptance Criteria
1. **Smoke Gate (`--mode smoke`)**: exact counts & zero seed/file overlap; real batch label (`action != executed_action`) & causality assertions; `torch.autograd.grad` proof that `L_corr_t0` gives exact `0.0` gradient on `pred_a[:, 1:]` and `pred_s` while `pred_a[:, 0]` is non-zero; 10-step smoke runs for both control & treatment pass finite loss and `standing_probe`.
2. **Offline Unseen Eval (`--mode eval_offline`)**: `t=0` leg/full MAE & RMSE reported separately on **overall**, **normal subset (`<=0.10 rad`)**, **tail subset (`>0.10 rad`)**, and **per-episode / per-seed averages**, plus chunk step diffs `|plan[1]-plan[0]|`, `|plan[2]-plan[1]|`, `ctrl` EMA parameter drift vs frozen R5, and `standing_probe`.
3. **Clean Same-Seed Closed-Loop Eval (`eval_multiskill_dp.py`, `--cfg-mode off --cfg-scale 1.0 --noisy-depth --num-envs 16`)**:
   - Exact terrain ordering matching `run_batch1.sh`/`run_batch2.sh` (`d4`: `stairs_down,stairs_up,flat`; `d6`: `stairs_down,stairs_up,low_platforms,stepping_stones_columns,slopes,gap`; `d8`: `stairs_down,stairs_up`) so `i*100` seed offsets match `baseline` identically!
   - `stairs_down` & `stairs_up` at `d4, d6, d8` (`frozen_r5` vs `ctrl_anchor_only` vs `il_t0_corr`);
   - Multi-terrain anti-regression (`flat` d4, `low_platforms` d6, `stepping_stones_columns` d6, `slopes` d6, `gap` d6): must retain `standing_probe.passed == True`, `flat_d4` survival 100%, and no >10 pp drop on other terrains.
