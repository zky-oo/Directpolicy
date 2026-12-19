# R4 Short-Horizon Teacher -> Frozen-R5 Handback Evaluation Report (`il_r4_20261215`)

## 1. Scope, Frozen Assets & Integrity Verification

- **Evaluated Policy (Frozen R5)**: `/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt` (`sha256: c3864af936e34981f21e0da624551958ca0269c3f748e39f183c8a21d78d395e`)
- **Normalizer**: `/data/g1_stairs_work/g1_hardware_dp_20261123/normalizer.json` (`sha256: 0d17c96c730212fbfb4ca7a0459d51adb810da87a46666eca94a5a8a3faf19d8`)
- **Teacher (`stairs_down`)**: `/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stairs_down.pt` (`sha256: e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5`)
- **Output Summary JSON**: `/data/g1_stairs_work/il_r4_20261215/r4_handback_summary.json` (`sha256: d9954482bcecfd75218d43dc3a60e6282c1426ed86bb21ce98a53d652141560e`)
- **Eval Conditions**: `dev` split (`61215101` stairs_down, `61215102` stairs_down, `61215103` stairs_up), `num_envs=16`, `delay_substeps=8` (`40 ms` / `20` 500 Hz substeps / `2` 50 Hz ticks), `cfg_mode=off`, `noisy_depth=True`, `r2_onboard=True`, straight command `vx=0.50 m/s`, PyTorch determinism enabled (`deterministic_torch_enabled=True` on all branch audits).
- **Worker Logs & Immutability**: Zero Python tracebacks, errors, or PyTorch deterministic-op warnings across all `/data/g1_stairs_work/il_r4_20261215/dev/*/*/worker.log`. `il_r2_20261215`, `il_r3_20261215`, and `multiskill_20261206` remained untouched. CPU unit test `test_il4_pipeline.py` passed (`TEST_IL4_PIPELINE_ALL_PASS`).
- **Script SHA-256**:
  - `run_eval_r4.py`: `6ba16670ae9845978e48c7c5dcb37d83382c29c0972d64eac3ebd1baea0b32d2`
  - `collect_il4_hook.py`: `ed954021c938b270b649c406f9bf50eb57d88f154d0b9093064669e2b2917d6a`
  - `compare_il4_handback.py`: `98080aa99a4310cb6a2dff40cdcc9fc1c6a1fe1350617aa8479db6662a43c6a1`
  - `test_il4_pipeline.py`: `bdb70bb20cafcdaebe15ea05cdd109bf41ec8b536fdc1d50340962f8db1f5695`

---

## 2. Four-Axis Causal Summary (Separated Denominators)

All arms are reported separately along 4 axes: **(1) 存活 (`survived`)**, **(2) 终点达标 (`endpoint_ok`: `passed & survived & final_progress >= 4.0 m & max_lateral <= 3.5 m`)**, **(3) 前史可比 (`prehistory_comparable`: `[0..s)`, `[0..s+20)`, exact `[s, s+20)` teacher actions, matching `s+20` input fingerprint & prefix SHA-256, and `survived_to_switch`)**, and **(4) 示范筛查 (`diagnostic_accepted`)**. Non-comparable environments are isolated from causal denominators.

### 2.1 Natural R4 Paired Set (`diagnose` vs `natural_early` vs `natural_ret20`, 16 Paired Envs)

- **Causal Denominator (`prehistory_comparable`)**: **14 / 16**
  - `61215101` (`stairs_down`): **6 / 6** comparable (`[0, 4, 7, 8, 11, 12]`; `1` baseline fail `#4`, `5` baseline pass)
  - `61215102` (`stairs_down`): **5 / 7** comparable (`[1, 4, 6, 14, 15]`; `3` baseline fail `[4, 14, 15]`, `2` baseline pass `[1, 6]`)
  - `61215103` (`stairs_up`): **3 / 3** comparable (`[4, 11, 14]`; `1` baseline fail `#4`, `2` baseline pass `[11, 14]`)
- **Isolated Non-Comparable Envs (Excluded from Causal Denominator)**: **2 / 16** (`61215102#3` & `61215102#12`):
  - `61215102#3` (`maintenance`, `sw=374`): diverged before switch at `tick 134` (`post_root max_abs_diff = 2.5327`, plus `[s, s+20)` mismatch at `tick 374`, `s20` fingerprint mismatch). Both `natural_early` (`dx=6.02`, rejected for `student_prefix_unmatched`) and `natural_ret20` (`dx=5.96`, rejected for `student_prefix_unmatched` & `sustained_500hz_effort_saturation` `36` substeps) survived and met endpoint.
  - `61215102#12` (`failure_recovery`, `post_exit_instability`, `sw=407`, `risk=450`): matched pre-switch `[0..407)`, then diverged at `tick 407` (`target max_abs_diff = 0.6571`) between `natural_early` (`live=435, dx=5.72`) and `natural_ret20` (`live=444, dx=5.96`), both failing/resetting before terminal with 50 Hz `|dq|>18` and sustained saturation (`29` / `37` substeps).

| Pooled Axis (Over `14` Comparable Natural Envs) | `natural_early` (Continuous Teacher) | `natural_ret20` (20-Tick Handback -> R5) |
| --- | --- | --- |
| **1. 存活 (`survived`)** | **12 / 14** (base-fail: 4/5, base-pass: 8/9) | **10 / 14** (base-fail: 3/5, base-pass: 7/9) |
| **2. 终点达标 (`endpoint_ok`)** | **11 / 14** (base-fail rescued: **3/5**, base-pass degraded: **1/9**) | **8 / 14** (base-fail rescued: **1/5**, base-pass degraded: **2/9**) |
| **3. 前史可比 (`prehistory_comparable`)** | **14 / 16** (100% `[0..s)`, `[0..s+20)`, `s+20` fp & prefix parity on all 14) | **14 / 16** (plus 100% `s+20` target, `s+22` eff & mixed history `[s+20, s+22, s+25]`) |
| **4. 示范筛查 (`diagnostic_accepted`, Original Gate)** | **11 / 14** (base-fail: **3/5**, base-pass: **8/9**) | **8 / 14** (base-fail: **1/5**, base-pass: **7/9**) |
| **4b. 严格延迟尾核查后可用训练示范 (Audited Usable)** | **11 / 14** | **7 / 14** (**`0 / 5`** base-fail usable; only rescue `102#14` rejected for `s+20`/`s+21` delay-tail velocity spike) |

Per-seed comparable breakdown:
- `61215101` (`6` comparable): `natural_early` survived `6/6`, endpoint `6/6`, accepted `6/6` (rescued `#4`); `natural_ret20` survived `4/6`, endpoint `4/6`, accepted `4/6` (failed `#4` recovery & degraded maintenance `#8`).
- `61215102` (`5` comparable): `natural_early` survived `3/5`, endpoint `3/5`, accepted `3/5` (rescued `#4, #14`; `#15` died at `tick 556`; maintenance `#1` degraded at `tick 543`); `natural_ret20` survived `3/5`, endpoint `2/5` (`#6` maintenance + `#14` fail, while `#4` survived `live=700` with `lat=3.640 > 3.5` and `#1`, `#15` died), old-gate accepted `2/5`, **delay-tail audited usable `1/5` (`#6` only; `#14` excluded)**.
- `61215103` (`3` comparable): both `natural_early` and `natural_ret20` had survived `3/3`, endpoint `2/3`, accepted `2/3` (`#11, #14` maintenance OK; `#4` **survived to `live=700` on both arms while backing up and drifting laterally**, so **not** a fall).

### 2.2 Legacy R3-Mapping Migration Audit (`61215102` & `61215103` on R3 Switches, 8 Paired Envs)

- **Causal Denominator (`prehistory_comparable`)**: **7 / 8** (`61215102`: `[1, 12, 14, 15]`; `61215103`: `[2, 9, 10]`).
- **Isolated Non-Comparable Env**: `61215102#4` (`sw=447`): baseline died at `live=368 < 447` (`dx=3.85`), never reached switch (`survived_to_switch=False`), excluded from valid handback denominators.
- **Note**: Due to deterministic divergence at `tick 9` vs non-deterministic R3, actual R4 baselines differed (all `3` envs in `103` legacy `[2,9,10]` passed R4 baseline, and `102` legacy `[14, 15]` were baseline-failed in R4 even though R3-labeled maintenance). Over all `7` comparable legacy envs:
  - `early_continuous`: survived `7/7`, endpoint `7/7`, accepted `6/7` (`102#12` rejected only for `sustained_500hz_effort_saturation` `[0,17,2,0,8,0]`), `0/4` baseline-pass degraded, `3/3` baseline-fail raw rescued (`2/3` accepted).
  - `early_ret20`: survived `4/7`, endpoint `4/7`, accepted `4/7` (`103` `3/3`, `102` `1/4` — only `102#15` rescued & accepted `dx=5.69`; `102#12, #14` died post-handback and `102#1` maintenance degraded/died at `tick 326, dx=1.53`).

---

## 3. Critical Delay-Tail Finding (`102#14 natural_ret20`) — Cannot Be Used for Training

In `61215102` `natural_ret20`, **`#14`** (`in_tile_instability`, `sw=230`, `risk=271`, `exit4=279`) is the **only** baseline-failed natural environment rescued and surviving to terminal (`live=700, dx=9.85, prog=9.870, lat=2.393`) after 20-tick handback (`s+20=250`, effective `s+22=252`). Although it passed the legacy gate (`observation_dq_histories[0..19]` ends at `s+19=249`), direct inspection of `trace.npz` at `s+20` (`250`) and `s+21` (`251`) — i.e., **the teacher's 40 ms actuation-delay tail `[s+2, s+22)` before R5's `s+20` target takes effect at `s+22`** — reveals a severe velocity spike on `left_ankle_pitch_joint`:

| Tick / Substep | Timing Relative to `s+22` Effective Handback (`substep 2520`) | `teacher_use` (Enqueue) | Observed `left_ankle_pitch_joint` Velocity |
| --- | --- | --- | --- |
| `tick 249 (s+19)` | Last tick seen by old `observation_dq_histories` | `True` | `max\|dq\| = 16.0732 rad/s` (`left_knee_joint`) |
| `substep 2508` (`tick 250 = s+20, sub=8`) | **`24 ms` before `s+22` effective** | `False` (enqueue `s+20` R5, but teacher `s+18` still active in 40 ms FIFO) | **`46.1466 rad/s`** (500 Hz `dq_substep`, rounds to `46.15 rad/s`) |
| `substep 2509` (`tick 250 = s+20, sub=9`) | **`22 ms` before `s+22` effective** | `False` (teacher FIFO active) | **`37.5701 rad/s`** (500 Hz `dq_substep`) |
| `tick 251 (s+21, sub=0)` | **`20 ms` before `s+22` effective** (`50 Hz` obs at `s+21`) | `False` (teacher `s+19` still active) | **`26.3143 rad/s`** (`50 Hz dq > 18.0 rad/s`, rounds to `26.31 rad/s`) |
| `substeps 2511..2519` (`s+21, sub=1..9`) | `18 ms` to `2 ms` before `s+22` effective | `False` (teacher FIFO active) | `26.0295 -> 18.8828 rad/s` (sustained `>18.0 rad/s` across entire tick) |

**Root gap identified**: Old window checks stopped `observation_dq_histories` at `s+19` and `dq_50hz_gt_18_split` at `range(s-9, s+20)`, missing `[s+20, s+22)` when delayed teacher commands are still executing on the robot. **Decision**: `61215102#14` `natural_ret20` is explicitly rejected for training demonstration. Consequently, **0 / 5** comparable natural baseline failures are safely rescued and demonstration-usable under 20-tick handback (`return_after=20`).

---

## 4. Detailed Per-Env Natural R4 Handback & 500 Hz Audit

Abbreviations: `End` = `endpoint_and_envelope_ok`; `Acc` = legacy `diagnostic_accepted`; `dq50` = `50 Hz |dq|>18` (`pre/post` in `[s-9, s+20)`); `sat_p` = `max(abs_run)` in `[s, s+22)`; `sat_e` = `max(abs_run)` in `[s+2, s+22)`; `s22` = `(max|Δsent|, max|sent-rate|)` at `eff_s22`; `w20 / wRisk / wHb10 / wPost` = 500 Hz peak `max_abs_dq_substep_rad_s` (`dq_sub`) and `max_sat95_run_substeps` (`sr`).

| Seed#Env | Cat / Regime | Base (`surv,pass,dx,live`) | Arm (`sw -> s+20`) | Comp | `surv / pass / End / Acc` | `dx / prog / lat / live` | `sat_p / sat_e` | `s22` jump (`Δsent / s-r`) | `w20` (`dq_sub / sr`) | `wRisk` (`dq_sub / sr`) | `wHb10` (`dq_sub / sr`) | `wPost` (`dq_sub / sr`) | Notes / Rejection |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `101#0` | `maint` | `T,T,5.65,700` | `nat_early` (`98`) | Yes | `T / T / T / T` | `5.59 / 5.61 / 0.31 / 700` | `0 / 0` | `0.030 / 0.000` | `5.37 / 0` | `17.73 / 1` | `10.25 / 0` | `21.94 / 2` | Clean |
| `101#0` | `maint` | `T,T,5.65,700` | `nat_ret20` (`98->118`) | Yes | `T / T / T / T` | `5.64 / 5.67 / 0.14 / 700` | `0 / 0` | `0.030 / 0.000` | `5.37 / 0` | `13.28 / 1` | `12.90 / 0` | `16.80 / 1` | Clean |
| `101#4` | `fail / in_tile` | `F,F,4.48,375` | `nat_early` (`262`) | Yes | `T / T / T / T` | `6.18 / 6.15 / 1.33 / 700` | `1 / 1` | `0.030 / 0.000` | `21.34 / 1` | `34.70 / 2` | `23.83 / 1` | `37.60 / 81` | Clean rescue |
| `101#4` | `fail / in_tile` | `F,F,4.48,375` | `nat_ret20` (`262->282`) | Yes | `F / F / F / F` | `4.51 / 4.48 / 1.53 / 384` | `1 / 1` | `0.030 / 0.000` | `21.34 / 1` | `46.47 / 2` | `37.03 / 2` | `46.47 / 3` | Died post-handback (`live=384`) |
| `101#7` | `maint` | `T,T,7.48,700` | `nat_early` (`131`) | Yes | `T / T / T / T` | `5.72 / 5.70 / 0.50 / 700` | `1 / 1` | `0.030 / 0.000` | `23.47 / 1` | `23.47 / 1` | `8.49 / 0` | `22.52 / 2` | Clean |
| `101#7` | `maint` | `T,T,7.48,700` | `nat_ret20` (`131->151`) | Yes | `T / T / T / T` | `5.89 / 5.87 / 0.25 / 700` | `1 / 1` | `0.030 / 0.000` | `23.47 / 1` | `23.47 / 1` | `8.70 / 0` | `19.97 / 19` | Clean |
| `101#8` | `maint` | `T,T,5.61,700` | `nat_early` (`132`) | Yes | `T / T / T / T` | `5.41 / 5.44 / 1.33 / 700` | `1 / 1` | `0.030 / 0.000` | `24.19 / 1` | `24.19 / 25` | `8.31 / 0` | `27.28 / 37` | Clean |
| `101#8` | `maint` | `T,T,5.61,700` | `nat_ret20` (`132->152`) | Yes | `F / F / F / F` | `3.34 / 3.37 / 0.77 / 373` | `1 / 1` | `0.030 / 0.000` | `24.19 / 1` | `24.19 / 40` | `7.65 / 0` | `42.56 / 58` | **Maint degraded** (died `live=373`) |
| `101#11` | `maint` | `T,T,6.42,700` | `nat_early` (`164`) | Yes | `T / T / T / T` | `6.47 / 6.47 / 0.29 / 700` | `0 / 0` | `0.030 / 0.000` | `12.78 / 0` | `18.71 / 54` | `13.79 / 54` | `18.71 / 54` | Clean |
| `101#11` | `maint` | `T,T,6.42,700` | `nat_ret20` (`164->184`) | Yes | `T / T / T / T` | `6.57 / 6.57 / 0.11 / 700` | `0 / 0` | `0.030 / 0.000` | `12.78 / 0` | `24.51 / 70` | `13.79 / 59` | `24.51 / 70` | Clean |
| `101#12` | `maint` | `T,T,6.00,700` | `nat_early` (`161`) | Yes | `T / T / T / T` | `5.72 / 5.70 / 0.24 / 700` | `1 / 1` | `0.030 / 0.000` | `16.25 / 1` | `19.02 / 1` | `7.14 / 0` | `24.04 / 2` | Clean |
| `101#12` | `maint` | `T,T,6.00,700` | `nat_ret20` (`161->181`) | Yes | `T / T / T / T` | `5.81 / 5.79 / 0.38 / 700` | `1 / 1` | `0.030 / 0.000` | `16.25 / 1` | `16.25 / 14` | `6.76 / 0` | `17.75 / 24` | Clean |
| `102#1` | `maint` | `T,T,5.69,700` | `nat_early` (`101`) | Yes | `F / F / F / F` | `4.50 / 4.46 / 0.91 / 543` | `0 / 0` | `0.030 / 0.000` | `8.98 / 0` | `33.44 / 1` | `12.67 / 0` | `40.69 / 70` | **Maint degraded** (`live=543`) |
| `102#1` | `maint` | `T,T,5.69,700` | `nat_ret20` (`101->121`) | Yes | `F / F / F / F` | `4.00 / 3.96 / 0.85 / 400` | `0 / 0` | `0.030 / 0.000` | `8.98 / 0` | `21.36 / 1` | `12.75 / 0` | `40.09 / 60` | **Maint degraded** (`live=400`) |
| `102#3` | `maint` | `T,T,6.26,700` | `nat_early` (`374`) | **No** | `T / T / T / F` | `6.02 / 6.07 / 0.42 / 700` | `0 / 0` | `0.030 / 0.000` | `6.05 / 0` | `20.68 / 1` | `20.68 / 1` | `20.68 / 45` | Diverged `tick 134` (excluded) |
| `102#3` | `maint` | `T,T,6.26,700` | `nat_ret20` (`374->394`) | **No** | `T / T / T / F` | `5.96 / 6.01 / 0.35 / 700` | `36 / 36` | `0.030 / 0.000` | `6.24 / 36` | `21.17 / 36` | `21.17 / 2` | `21.17 / 2` | Diverged `tick 134`, sat 36 (excluded) |
| `102#4` | `fail / in_tile` | `F,F,3.85,368` | `nat_early` (`243`) | Yes | `T / T / T / T` | `7.55 / 7.59 / 0.91 / 700` | `1 / 1` | `0.030 / 0.000` | `25.00 / 1` | `34.08 / 3` | `30.34 / 2` | `38.16 / 84` | Clean rescue |
| `102#4` | `fail / in_tile` | `F,F,3.85,368` | `nat_ret20` (`243->263`) | Yes | `T / T / F / F` | `4.85 / 4.89 / 3.64 / 700` | `1 / 1` | `0.030 / 0.000` | `25.00 / 1` | `33.63 / 1` | `17.95 / 1` | `43.69 / 80` | Survived, `lat=3.640 > 3.5` |
| `102#6` | `maint` | `T,T,5.56,700` | `nat_early` (`136`) | Yes | `T / T / T / T` | `5.37 / 5.34 / 0.98 / 700` | `1 / 1` | `0.030 / 0.000` | `28.80 / 1` | `28.80 / 50` | `7.62 / 0` | `32.40 / 67` | Clean |
| `102#6` | `maint` | `T,T,5.56,700` | `nat_ret20` (`136->156`) | Yes | `T / T / T / T` | `5.41 / 5.38 / 0.31 / 700` | `1 / 1` | `0.030 / 0.000` | `28.80 / 1` | `28.80 / 41` | `6.29 / 22` | `21.01 / 41` | Clean |
| `102#12` | `fail / post_exit` | `F,F,6.33,472` | `nat_early` (`407`) | **No** | `F / F / F / F` | `5.72 / 5.70 / 1.85 / 435` | `29 / 29` | `0.030 / 0.030` | `28.37 / 29` | `41.32 / 29` | `41.32 / 1` | `41.32 / 1` | Diverged `tick 407`, dq50+sat (excluded) |
| `102#12` | `fail / post_exit` | `F,F,6.33,472` | `nat_ret20` (`407->427`) | **No** | `F / F / F / F` | `5.96 / 5.94 / 2.22 / 444` | `37 / 37` | `0.030 / 0.000` | `40.01 / 37` | `40.01 / 37` | `34.38 / 18` | `34.38 / 18` | Diverged `tick 407`, dq50+sat (excluded) |
| `102#14` | `fail / in_tile` | `F,F,5.54,335` | `nat_early` (`230`) | Yes | `T / T / T / T` | `8.57 / 8.59 / 0.61 / 700` | `2 / 2` | `0.030 / 0.000` | `46.15 / 2` | `46.15 / 34` | `17.91 / 10` | `26.18 / 48` | Continuous rescue |
| `102#14` | `fail / in_tile` | `F,F,5.54,335` | `nat_ret20` (`230->250`) | Yes | `T / T / T / T*` | `9.85 / 9.87 / 2.39 / 700` | `2 / 2` | `0.030 / 0.000` | `46.15 / 2` | `46.15 / 42` | `17.91 / 16` | `40.86 / 58` | **`s+20/s+21` tail `46.15/26.31` -> UNUSABLE** |
| `102#15` | `fail / in_tile` | `F,F,4.03,332` | `nat_early` (`234`) | Yes | `F / F / F / F` | `4.32 / 4.35 / 1.68 / 556` | `2 / 2` | `0.030 / 0.000` | `27.42 / 2` | `29.17 / 55` | `22.25 / 41` | `37.25 / 99` | Died post-exit (`live=556`) |
| `102#15` | `fail / in_tile` | `F,F,4.03,332` | `nat_ret20` (`234->254`) | Yes | `F / F / F / F` | `3.68 / 3.71 / 0.84 / 353` | `2 / 2` | `0.030 / 0.039` | `27.42 / 2` | `32.49 / 49` | `22.25 / 49` | `33.78 / 49` | Died `live=353` |
| `103#4` | `fail / in_tile` | `F,F,1.25,424` | `nat_early` (`308`) | Yes | **`T / F / F / F`** | `-0.11 / -0.15 / 3.92 / 700` | `6 / 6` | `0.030 / 0.000` | `35.01 / 6` | `35.01 / 36` | `11.80 / 16` | `28.42 / 36` | **Survived, backed up & drifted laterally (NOT fall)** |
| `103#4` | `fail / in_tile` | `F,F,1.25,424` | `nat_ret20` (`308->328`) | Yes | **`T / F / F / F`** | `-0.16 / -0.20 / 4.15 / 700` | `6 / 6` | `0.030 / 0.000` | `35.01 / 6` | `35.01 / 69` | `10.89 / 4` | `30.77 / 96` | **Survived, backed up & drifted laterally (NOT fall)** |
| `103#11` | `maint` | `T,T,6.49,700` | `nat_early` (`366`) | Yes | `T / T / T / T` | `6.52 / 6.47 / 0.75 / 700` | `0 / 0` | `0.030 / 0.000` | `13.75 / 0` | `22.35 / 2` | `22.35 / 1` | `22.35 / 2` | Clean |
| `103#11` | `maint` | `T,T,6.49,700` | `nat_ret20` (`366->386`) | Yes | `T / T / T / T` | `6.51 / 6.46 / 0.69 / 700` | `0 / 0` | `0.030 / 0.000` | `13.75 / 0` | `15.82 / 1` | `15.59 / 1` | `26.93 / 1` | Clean |
| `103#14` | `maint` | `T,T,5.68,700` | `nat_early` (`238`) | Yes | `T / T / T / T` | `6.55 / 6.58 / 1.11 / 700` | `0 / 0` | `0.030 / 0.000` | `13.96 / 0` | `14.79 / 0` | `13.90 / 0` | `21.43 / 1` | Clean |
| `103#14` | `maint` | `T,T,5.68,700` | `nat_ret20` (`238->258`) | Yes | `T / T / T / T` | `6.14 / 6.18 / 1.20 / 700` | `0 / 0` | `0.030 / 0.000` | `13.96 / 0` | `13.96 / 0` | `12.95 / 0` | `28.34 / 20` | Clean |

\*Note on `s22` boundary jumps: Across all 14 comparable natural envs, `max|Δsent|` at `s+22` effective (`eff_s22`) stayed cleanly within the `0.030 rad / 2 ms` rate limit, and `max|sent - rate|` was `0.000 rad` on 13/14 (`0.0394 rad` only on `102#15`, where it did not exceed smooth boundary constraints), confirming the handback queue / rate limiter introduced zero mechanical discontinuity at `s+22`.

---

## 5. Failure Mode & Real-World Alignment Findings (No Additional Experiments Launched)

1. **Handback horizon (`20` ticks = `0.40 s`) is too short to return failing trajectories to R5's basin**: Across 14 comparable natural envs, continuous teacher takeover rescued `3/5` baseline failures (`101#4`, `102#4`, `102#14`) safely, whereas 20-tick handback yielded `0/5` safely usable rescues (`101#4` fell after handback; `102#4` survived to `700` with `lat=3.640 m`; `102#15` died; `103#4` survived while backing up & drifting `4.15 m`; and `102#14` hit `46.15 rad/s` / `26.31 rad/s` on `left_ankle_pitch_joint` inside the `s+20..s+21` teacher delay tail).
2. **`103#4` (`stairs_up`) is NOT a fall**: Both `natural_early` and `natural_ret20` kept the robot alive for the full episode (`survived=True, live=700`) while reversing (`dx=-0.11 m / -0.16 m`) and drifting laterally (`3.92 m / 4.15 m`), showing that once `y` had drifted to `-1.042 m` by `sw=308`, even continuous teacher opted for survival retreat/lateral drift rather than climbing.
3. **Pre-switch lateral drift (`y - y0`) is an early precursor**: In `diagnose`, all 6 natural failure envs showed measurable lateral displacement by `sw` (`-1.042 m` in `103#4`, `-0.970 m` in `102#12`, `+0.495 m` in `102#15`, `+0.392 m` in `102#4`, `-0.328 m` in `101#4`, `+0.148 m` in `102#14`).
4. **Yaw / lateral velocity gap vs real-robot 12/14 downstairs runs**: All R4 sims evaluated pure straight walking (`vx=0.50 m/s, yaw_rate=0.0`), whereas the real 12/14 second downstairs trial involved a `0.30 rad/s` yaw turn alongside high knee load.

---

## 6. Recommendations for Next IL Round (Advice Only — No Training or New Runs Started)

1. **Extend the velocity & saturation gate through the full delay tail `[s, s+20 + delay_ticks_50hz)` (`s+22`)**: Explicitly check 50 Hz `|dq| <= 18.0` and 500 Hz `dq_substep` / `tau_ratio` across `[s, s+22)` (not stopping at `s+19`) so delay-tail spikes like `102#14` (`46.15 rad/s` at `s+20.8`, `26.31 rad/s` at `s+21`) are automatically rejected before training set admission.
2. **Adopt `return_after` handback sweeps longer than 20 ticks (`40`–`60` ticks, `0.8`–`1.2 s`) or closed-loop recovery completion criteria**: `0.40 s` is insufficient when lateral/heading deviation has already accumulated before `sw`; verify whether teacher-stabilized posture + lateral velocity recovery before handback avoids post-handback R5 collapses (`101#4`, `102#1`, `101#8`).
3. **Investigate early lateral-velocity (`vy`) / lateral-drift (`|y - y0|`) risk triggers & include turning (`vyaw != 0`)**: Since lateral drift builds well before pitch/roll collapse (`sw` already at `0.33`–`1.04 m`), test an earlier lateral-velocity/drift risk trigger, and add stairs-down / stairs-up paired recovery evaluations with nonzero yaw commands (`~0.30 rad/s`) to match physical stair turning knee loads before retraining.
4. **Investigate non-deterministic GPU branch divergence (`102#3` at `tick 134`, `102#12` at `tick 407`)**: Even with `cudnn.deterministic=True` and `use_deterministic_algorithms(..., warn_only=True)`, two batched envs diverged under parallel IsaacGym/PhysX execution; keep strict prefix & `s+20` fingerprint parity isolation so any non-comparable env is never mixed into causal attribution or distillation data.
