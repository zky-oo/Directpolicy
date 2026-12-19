# Overnight Sim2Real RL Report (`/data/g1_stairs_work/sim2real_20261215`)

## 1. Critical Audit Notice (Do NOT Deploy Any RL Checkpoint From This Run)
Independent code audit and cross-verification uncovered **two P0 bugs** in the Stage 2 RL / stress evaluation pipeline (`train_dp_rl_sim2real.py` and `eval_sim2real_stress.py`):

1. **P0-1 — Training Command Speed Pool Locked to Index 0 (`train_dp_rl_sim2real.py:692–709`)**:
   - `_draw_schedule_for_env` called `build_obstacle_schedule(1, steps, self.dt, vx_pool, s, stand_lead_s=0.6)`.
   - Inside `collect_multiskill_depth.py:194`, speed selection uses `vx_choices[eid % len(vx_choices)]`. With `n=1`, `eid=0` ALWAYS picked index `0`.
   - Independent 2,048-call reproduction (`n=1`):
     - `stairs_down` (`[0.30, 0.38, 0.45, 0.50, 0.55]`): realized **`0.2600–0.3400 m/s`**, `>= 0.45 m/s` share = **`0.0%`**.
     - `stairs_up` (`[0.35, 0.42, 0.50, 0.55]`): realized **`0.3100–0.3900 m/s`**, `>= 0.45 m/s` share = **`0.0%`**.
2. **P0-2 — Recursive Odometry Drift Amplification & Unscaled `cum_dist` (`train_dp_rl_sim2real.py:853–871`, `eval_sim2real_stress.py:498–516`)**:
   - Writing drifted `dp_t` back into `SparsePointMapTracker.pos_o[:]` caused `record_pose` on the next tick to integrate the true delta on top of the already drifted position, feeding exponential amplification `(1 + scale)^t` back into `dpos = true_p - prev_true` while leaving `cum_dist` unscaled.
   - Zero-noise 100-step (`0.01 m/step`, true `1.000 m`) reproduction:
     - `train` logic: `scale=1.08 -> 296.83277 m`, `scale=1.15 -> 90030.62122 m`, `cum_dist = 1.000 m`.
     - `eval` logic (`odom_inited`): `scale=1.08 -> 274.84516 m`, `scale=1.15 -> 78287.49671 m`, `cum_dist = 1.000 m`.
   - Consequently, **ALL `eval_sim2real_stress.py` results (`evals/stress/` and `evals/mod_stress/`) are contaminated and MUST NOT be used for model selection or on-robot deployment.**
3. **Training Signal Caveats**:
   - `r_torque_margin` logged `-0.0` (4-decimal rounding) in **199 / 200** Stage 2 iterations — do NOT infer improved torque margin protection from this run.
   - Stage 2 rolling `fall_rate` rose in Level 1 (`0.2275` at iter 31 -> `0.4479` at iter 40 -> `0.7188` at iter 50), where Level 1 simultaneously turned on `push`, wider `Kp/Kd`, larger control/visual delay, and `odom_drift_scale=0.5`. Therefore, Level 1's fall-rate rise cannot be attributed solely to P0-2 without clean factorized ablation.

---

## 2. Stage 1 & Stage 2 Training Log Summary
- **Stage 1 Critic Warmup** (`stage1_warmup/warmup_log.jsonl`): converged at **iter 64** (`ev = 0.8829`, `ev_roll10 = 0.8762`, `v_drift10 = 0.6637`, `fall_rate = 0.2526`, `mean_ep_len = 643.1`), saved `critic_warmup_final.pt`.
- **Stage 2 RL** (`stage2_rl/rl_log.jsonl`, 200 iters, 4h39m19s):
  - Curriculum progressed `L0 -> L1` (iter 30) -> `L2` (iter 90) without collapse-guard fallback.
  - Iter 200 metrics: `ev = 0.9635`, `approx_kl = 0.00286`, `kl_anchor = 0.00104`, `fall_rate = 0.7448`, `mean_ep_len = 397.8`, `mean_ep_rew = 78.599`.
  - All checkpoints `rl_iter025..rl_iter200` passed `standing_probe` (`rl_iter200`: `passed=true`, `breakaway_035_rad=0.0904`, `breakaway_050_rad=0.1320`).

---

## 3. Clean 11-Terrain Standard Evaluation (`eval_multiskill_dp.py`, `--cfg-mode off --cfg-scale 1.0 --noisy-depth --num-envs 16`)
Computed directly from per-row `rows.passed` and `rows.survived` across all 11 standard conditions (`176` episodes total per checkpoint; zero P0-2 odometry drift):

| Terrain (`delay_substeps`) | `baseline (R5)` | `rl_iter150` | `rl_iter175` | `rl_iter200` |
|---|---|---|---|---|
| `flat_d4` | 13/16 (surv 16) | 13/16 (surv 16) | 13/16 (surv 16) | 13/16 (surv 16) |
| `stairs_down_d4` | 16/16 (surv 16) | 16/16 (surv 16) | 16/16 (surv 16) | 16/16 (surv 16) |
| `stairs_up_d4` | 16/16 (surv 16) | 16/16 (surv 16) | 16/16 (surv 16) | 16/16 (surv 16) |
| `stairs_down_d6` | 16/16 (surv 16) | 15/16 (surv 15) | 15/16 (surv 15) | 14/16 (surv 14) |
| `stairs_up_d6` | 16/16 (surv 16) | 15/16 (surv 15) | 16/16 (surv 16) | 15/16 (surv 15) |
| `low_platforms_d6` | 15/16 (surv 15) | 16/16 (surv 16) | 15/16 (surv 15) | 14/16 (surv 14) |
| `stepping_stones_columns_d6` | 14/16 (surv 14) | 15/16 (surv 15) | 15/16 (surv 15) | 12/16 (surv 12) |
| `slopes_d6` | 14/16 (surv 16) | 15/16 (surv 16) | 15/16 (surv 16) | 16/16 (surv 16) |
| `gap_d6` | 16/16 (surv 16) | 16/16 (surv 16) | 16/16 (surv 16) | 15/16 (surv 15) |
| `stairs_down_d8` | 15/16 (surv 15) | 15/16 (surv 15) | 14/16 (surv 14) | 14/16 (surv 14) |
| `stairs_up_d8` | 16/16 (surv 16) | 15/16 (surv 16) | 16/16 (surv 16) | 16/16 (surv 16) |
| **TOTAL PASSED** | **167/176 (94.9%)** | **167/176 (94.9%)** | **167/176 (94.9%)** | **161/176 (91.5%)** |
| **TOTAL SURVIVED** | **172/176 (97.7%)** | **172/176 (97.7%)** | **171/176 (97.2%)** | **164/176 (93.2%)** |

On clean unpolluted standard terrains, `rl_iter200` regressed (`161/176` vs `R5 167/176`, notably `stepping_stones 12/16`, `stairs_down_d6 14/16`, `stairs_down_d8 14/16`), confirming its apparent gain in polluted Hard Stress was an artifact of matching the training-time P0-2 divergence regime.

---

## 4. Contaminated Stress Results (Preserved for Reference Only — Non-Actionable)
Batch 1 Hard Stress (`128` eps/ckpt with `odom_xy_scale=1.15`) and Batch 2 Moderate Stress (`odom_xy_scale=1.08`) are preserved untouched in `evals/stress/` and `evals/mod_stress/` solely for diagnostic record. Under P0-2, `baseline` passed `3/128 (2.3%)`, `rl_iter050` `2/128 (1.6%)`, `rl_iter100` `4/128 (3.1%)`, `rl_iter150` `9/128 (7.0%)`, `rl_iter200` `14/128 (10.9%)`. These numbers reflect broken exponential `pos_o` warping, not realistic odometry errors.

---

## 5. Recommended Remediation Before Any Future RL/Eval
1. Sample `vx_choice` explicitly before calling `build_obstacle_schedule(1, ..., [vx_choice], ...)`.
2. Replace `tracker.pos_o[:] = ...` write-back with single-step body-frame increment perturbation passed into `SparsePointMapTracker.record_pose(..., external_odom=...)` using an isolated clean `StanceFootOdometry` instance, keeping `cum_dist` consistent and verified against turn, stationary (`1 mm` threshold), reset, and `scale=1.0` bit-equivalence unit tests.
3. Run 2×2 clean factorized ablations (base / dynamics+delay only / clean linear odom drift only / combined) with pointmap valid fraction, first-2-step foothold clearance, and 500 Hz sustained saturation telemetry before any further RL retraining.
