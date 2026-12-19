# Round-1 Small-Scale Paired IL Experiment Report (`/data/g1_stairs_work/il_20261215`)

## 1. Executive Verdict
- **Conclusion: Do NOT replace frozen R5 (`student_final.pt`, SHA `c3864af936e34981f21e0da624551958ca0269c3f748e39f183c8a21d78d395e`) with `il_t0_corr` (`final.pt`).**
- Paired `t=0` pre-switch expert correction (`600` steps, `lr=1e-5->1e-6`, `weight_decay=0.0`, isolated RNG, bit-exact paired anchor batches) produced **no consistent offline gain** across unseen episodes and **regressed clean closed-loop performance** from **167/176 (94.9%, 172/176 survived)** to **163/176 (92.6%, 167/176 survived)** across the 11 standard terrains (`stairs_down`+`stairs_up`: `95/96 -> 92/96`).
- Zero ONNX export and zero deployment changes were made (`g1-orin` and `/data/g1_stairs_work/multiskill_20261206/` remain untouched).

---

## 2. Reproducibility & Parity Verification
| Item | Frozen R5 (`baseline`) | Control (`ctrl_anchor_only`) | Treatment (`il_t0_corr`) |
|---|---|---|---|
| Init checkpoint | `/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt` (EMA, step 2800) | Same | Same |
| Normalizer SHA-256 | `0d17c96c730212fbfb4ca7a0459d51adb810da87a46666eca94a5a8a3faf19d8` | Same | Same |
| Step-1 anchor batch checksum | N/A | `510624604c2488e9` | `510624604c2488e9` (bit-exact) |
| Final EMA vs R5 max abs diff | `0.0` | `0.0` (`ctrl_eq_r5=True`, bit-for-bit identical) | `0.0014868` |
| `standing_probe` (`cfg_mode=off`) | `passed=true` (`0.0942 / 0.1361 rad`) | `passed=true` (`0.0942 / 0.1361 rad`) | `passed=true` (`0.0905 / 0.1307 rad`) |

- **Smoke Gate (`smoke/smoke_report.json`)**: `SMOKE_ALL_PASS` (`grad_mask_proof`: `step0_max = 0.004669`, `fut_steps_1_19_max = 0.0`, `future_state_max = 0.0`; `anchor_excluded_34402 = 24`; `batch_leg_diff_max = 0.26554 rad`).
- **Closed-Loop Script & Seed Parity**: Both `frozen_r5` (`sim2real_20261215/evals/standard/baseline/`) and `il_t0_corr` (`il_20261215/evals/closed_loop/il_t0_corr/`) ran `/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py` with identical flags (`--cfg-mode off --cfg-scale 1.0 --noisy-depth --num-envs 16`), identical terrain lists, and identical per-worker seeds:
  - `d4`: `stairs_down,stairs_up,flat` -> seeds `20261206, 20261306, 20261406`
  - `d6`: `stairs_down,stairs_up,low_platforms,stepping_stones_columns,slopes,gap` -> seeds `20261206, 20261306, 20261406, 20261506, 20261606, 20261706`
  - `d8`: `stairs_down,stairs_up` -> seeds `20261206, 20261306`

---

## 3. Offline Unseen Validation (`evals/offline_comparison.json`, `evals/offline_preds.npz`)

| Split / Subset | Model | leg_mae (rad) | leg_rmse (rad) | frac > 0.10 rad | p95 max err | ep_leg_mae_mean | chunk_jump01_p50 |
|---|---|---|---|---|---|---|---|
| `val_down_official` Overall (1,427) | `frozen_r5` / `ctrl_s600` | 0.013392 | 0.019740 | 0.02032 | — | 0.013604 | 0.05778 |
| `val_down_official` Overall (1,427) | `corr_s300` | 0.013397 | 0.019624 | 0.01752 | — | 0.013618 | 0.05829 |
| `val_down_official` Overall (1,427) | `corr_s600` | 0.013364 | 0.019600 | 0.01822 | — | 0.013587 | 0.05817 |
| `val_down_official` Tail >0.10 (33) | `frozen_r5` / `ctrl_s600` | 0.038578 | — | 0.72727 | 0.17042 | — | — |
| `val_down_official` Tail >0.10 (33) | `corr_s600` | 0.036643 | — | 0.63636 | 0.17103 | — | — |
| `val_up_holdout` Overall (1,120)* | `frozen_r5` / `ctrl_s600` | 0.012919 | 0.019350 | 0.02500 | — | 0.012956 | 0.05902 |
| `val_up_holdout` Overall (1,120)* | `corr_s600` | 0.012997 | 0.019481 | 0.02411 | — | 0.013026 | 0.05854 |
| `val_up_holdout` Tail >0.10 (38)* | `frozen_r5` / `ctrl_s600` | 0.034636 | — | 0.71053 | 0.20671 | — | — |
| `val_up_holdout` Tail >0.10 (38)* | `corr_s600` | 0.034463 | — | 0.63158 | 0.20711 | — | — |

*\*Note: `stairs_up_r4_d6_34402` was held out only for this Round-1 IL fine-tuning (`frozen_r5` had seen `34402` during Stage 4).*

- **Per-Episode & Fused Action Audit (independent recomputation on `offline_preds.npz`)**:
  - `val_down_official` (32 episodes): `corr_s600` raw `leg_mae` was better on **16** episodes and worse on **16** episodes; when fusing 4 consecutive frames under standard action blending (`985` frames), per-episode mean difference was `+0.000022 rad` (**no consistent offline gain**).
  - `val_up_holdout` (24 episodes): `corr_s600` raw `leg_mae` was better on **9** episodes and worse on **15** episodes.

---

## 4. Clean Closed-Loop Evaluation (`11/11`, `evals/closed_loop/il_t0_corr/`)

Note: `ctrl_anchor_only` had bit-for-bit identical EMA weights (`ctrl_eq_r5=True`, `ctrl_max_diff=0.0`), so `frozen_r5` closed-loop results serve directly as the control baseline.

| Terrain (`delay_substeps`) | `frozen_r5` pass (surv) | `frozen_r5` med_dx / vx_rmse | `il_t0_corr` pass (surv) | `il_t0_corr` med_dx / vx_rmse | Delta pass |
|---|---|---|---|---|---|
| `flat_d4` | 13/16 (16/16) | 1.94 m / 0.1112 | 13/16 (16/16) | 1.92 m / 0.1115 | 0 |
| `stairs_down_d4` | 16/16 (16/16) | 6.33 m / 0.0969 | 16/16 (16/16) | 6.36 m / 0.1145 | 0 |
| `stairs_up_d4` | 16/16 (16/16) | 6.29 m / 0.1118 | 16/16 (16/16) | 6.08 m / 0.1290 | 0 |
| `stairs_down_d6` | 16/16 (16/16) | 6.34 m / 0.1070 | 16/16 (16/16) | 6.30 m / 0.1071 | 0 |
| `stairs_up_d6` | 16/16 (16/16) | 6.31 m / 0.0988 | 16/16 (16/16) | 6.09 m / 0.1283 | 0 |
| `low_platforms_d6` | 15/16 (15/16) | 7.22 m / 0.1217 | 15/16 (15/16) | 6.96 m / 0.1319 | 0 |
| `stepping_stones_columns_d6` | 14/16 (14/16) | 6.19 m / 0.1649 | 15/16 (15/16) | 6.13 m / 0.1363 | +1 |
| `slopes_d6` | 14/16 (16/16) | 6.79 m / 0.1916 | 14/16 (15/16) | 6.80 m / 0.1835 | 0 |
| `gap_d6` | 16/16 (16/16) | 7.22 m / 0.1171 | 14/16 (14/16) | 6.90 m / 0.1479 | **-2** |
| `stairs_down_d8` (40 ms) | 15/16 (15/16) | 6.53 m / 0.1989 | 13/16 (13/16) | 6.17 m / 0.1929 | **-2 (-12.5 pp)** |
| `stairs_up_d8` (40 ms) | 16/16 (16/16) | 6.08 m / 0.1229 | 15/16 (15/16) | 6.07 m / 0.1679 | **-1 (-6.2 pp)** |
| **TOTAL (176 eps)** | **167/176 (94.9%) / surv 172** | — | **163/176 (92.6%) / surv 167** | — | **-4 pass / -5 surv** |

### Scene-Level Row Changes (`frozen_r5 -> il_t0_corr`)
All 176 envs had verified identical `level` assignments. Only the following 10 envs changed outcome:

| Terrain | env | level | Outcome | `frozen_r5` (`pass/surv/dx/min_h/deg/kdq`) | `il_t0_corr` (`pass/surv/dx/min_h/deg/kdq`) |
|---|---|---|---|---|---|
| `stepping_stones_columns_d6` | 3 | 6 | **RESCUED** | `False / False / 1.1 / 0.279 / 1.66 / 13.17` | `True / True / 6.29 / 0.681 / 0.0 / 12.1` |
| `slopes_d6` | 4 | 8 | **NEW_FAIL** | `True / True / 5.27 / 0.714 / 0.77 / 9.11` | `False / False / 2.36 / 0.418 / 1.17 / 14.52` |
| `slopes_d6` | 11 | 8 | **RESCUED** | `False / True / 0.03 / 0.649 / 1.92 / 14.76` | `True / True / 4.95 / 0.664 / 0.77 / 9.42` |
| `gap_d6` | 10 | 2 | **NEW_FAIL** | `True / True / 7.29 / 0.71 / 0.0 / 10.58` | `False / False / 2.36 / 0.298 / 0.94 / 10.56` |
| `gap_d6` | 14 | 8 | **NEW_FAIL** | `True / True / 7.28 / 0.681 / 0.0 / 14.22` | `False / False / 2.58 / 0.254 / 1.14 / 15.2` |
| `stairs_down_d8` | 6 | 8 | **NEW_FAIL** | `True / True / 9.53 / 0.556 / 0.73 / 16.12` | `False / False / 4.39 / 0.596 / 0.95 / 18.93` |
| `stairs_down_d8` | 7 | 6 | **RESCUED** | `False / False / 3.24 / 0.611 / 1.26 / 12.63` | `True / True / 5.89 / 0.616 / 0.3 / 7.9` |
| `stairs_down_d8` | 8 | 8 | **NEW_FAIL** | `True / True / 6.24 / 0.615 / 0.31 / 11.31` | `False / False / 2.38 / 0.29 / 0.34 / 12.03` |
| `stairs_down_d8` | 14 | 4 | **NEW_FAIL** | `True / True / 6.68 / 0.648 / 0.26 / 9.66` | `False / False / 2.82 / 0.287 / 0.3 / 16.13` |
| `stairs_up_d8` | 10 | 6 | **NEW_FAIL** | `True / True / 5.8 / 0.633 / 1.15 / 14.11` | `False / False / 1.7 / 0.287 / 1.67 / 13.73` |

---

## 5. Evidence Boundaries & Recommended Next Step
1. **Observed outcome (observational, not causal)**:
   - Under this single paired 600-step configuration, `il_t0_corr` showed `7` newly failed vs `3` rescued scenarios (net `-4` passes / `-5` survivals). With `16` envs per condition and one training seed, this report does **not** assert that the `t=0` correction term caused any specific env failure; per-env outcome flips may also reflect closed-loop chaotic sensitivity to small weight perturbations (`ema_max_diff = 0.0015`).
2. **Data cannot verify real-robot improvement**:
   - `pre_switch_train_down` (`12,527` frames): only `114` frames had backward-difference `root_z` velocity `< -0.90 m/s`; **`0` frames** had current-tick knee torque `>= 95%` or 4-tick lookback executed knee extension `>= 1.20 rad`.
   - `val_down_official` (`1,427` candidate ticks): within the following `240 ms`, **`0`** knee `>= 95%` events and **`0`** 4-tick extension reversals `>= 1.2 rad`.
   - R5 DAgger handoffs occurred in mild regimes; neither train nor official val covers the real-robot failure signature (stance-handoff 4-tick knee reversal `1.20–1.55 rad` followed by knee saturation), so no conclusion about real-robot stair-down safety can be drawn.

## 5b. Minimal Teacher Capability Check (Pre-Round-2 Gate, awaiting user approval)
Before collecting any complete 20-step early-switch branches:
- **Scope**: read-only, 1 GPU, ~5–10 min. Privileged `stairs_down` teacher only, no training.
- **Conditions**: matched levels/seeds of the R5 `stairs_down_d8` failures (envs 6/8/14 + rescued env 7), `d4/d6/d8`, plus a mild real-robot perturbation (`kp_scale 0.88`, torso `+2.0 kg`, CoM `x +0.015 m`) with **no** odometry drift injection (P0-2 avoided); 16–32 episodes.
- **Telemetry**: three-path targets (raw / slew-limited / torque-projected), 500 Hz sustained knee/ankle `|tau| >= 95%` duration, 4-tick knee extension reversal `>= 1.2 rad`, stance handoff timing per side, swing foot clearance, `vz` peak lead time.
- **Gate**: proceed to Round-2 20-step branch collection **only if** the teacher completes these conditions without sustained saturation (e.g. `< 20 ms` continuous `>= 95%`) and without `>= 1.2 rad` 4-tick reversals. Otherwise, the teacher itself is the bottleneck and IL cannot fix the gap; teacher/dynamics work must come first.

---

## 6. Workspace Inventory & Cleanup
- **Cleaned**: `/data/g1_stairs_work/il_20261215/runs/ctrl_anchor_only/{step0300.pt,final.pt}` removed (~209 MiB freed, as approved because EMA weights were bit-for-bit identical to frozen R5).
- **Preserved**:
  - `PLAN.md`, `REPORT.md`
  - `scripts/build_pre_switch_index.py`, `scripts/train_il_t0_corr.py`
  - `manifests/pre_switch_splits.json`
  - `smoke/smoke.log`, `smoke/smoke_report.json`
  - `runs/ctrl_anchor_only/{train.log,train_log.jsonl}`
  - `runs/il_t0_corr/{train.log,train_log.jsonl,step0300.pt,final.pt}`
  - `evals/offline_comparison.json`, `evals/offline_preds.npz`, `evals/closed_loop/il_t0_corr/*`
- Frozen `/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt` untouched.
