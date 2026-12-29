# G1 R7 simulation studies

This directory contains frozen-policy diagnostics for stair descent. It does not start training, install a controller or send motor commands. The hardware replay reads an archived log and substitutes the forward kinematics, pixels and inference engine. Both offline diffs target the same archived review candidate. They are alternatives.

## Current S400 full-stick evaluation

Use the existing R7 simulator workspace and its original R6E physics, camera, delay and termination code. The only active student is S400. The full-stick runs do not replay predictions, mix in teacher actions or reduce the forward request. Keep the controller and the original queue offline. Use fresh run names for a deliberately approved repeat.

```sh
PY=../hsgym/bin/python3
"$PY" -B -m unittest test_r7 test_route test_return test_shadow test_intervention test_stick
R7_WORKER=route.py bash run.sh 'stickRestart s400 stop --full-stick'
"$PY" -B stick_score.py stickRestart
R7_WORKER=full_stick.py bash run.sh 'fullS'
"$PY" -B field_report.py fullS
"$PY" -B course_score.py fullS
"$PY" -B stick_score.py fullS
```

The turn/stop run requires the private measured command archive and the R7-A layout module. It preserves ticks 0–459 and requests 0.55 m/s for ticks 460–792. The teacher observes in parallel with zero action authority. The straight run uses the same 64 stair cross sections as longS with four more metres of flat runout per tile. It requests 0.55 m/s from tick 30 through tick 2099. Keep the existing reports/longS.field.json to verify those profiles. Use reports/*.stick.json as the verdict. Mixed and long results stay separate. Every termination counts in the denominator. Strictly over 90% passes the corresponding simulated batch. The archived 56/64 line has expired.

## Stop-state diagnostics

All R7 inference uses CFG off. The policy weights are frozen. The independent reset probe uses the final zero request in the measured pre-stair stop. It retains the last nine proprioceptive observations and a 30 ms queue approximation. It cannot reconstruct the missing stair edge, raw camera history, or plan cache.

```sh
python3 -B extract_poses.py "$REPLAY_ZIP" restart1545.npz --last-stop
PY=../hsgym/bin/python3
"$PY" -B restart_state.py stickRestart stickRestart2
"$PY" -B stop_coverage.py
R7_WORKER=stop_probe.py bash run.sh 'stopReturn --handback'
"$PY" -B stop_report.py stopReturn
```

The handback probe compares S400 alone, the official teacher alone, and the teacher for 75 ticks followed by S400. All three controllers see the full 0.55 m/s request. The post-handoff window starts at tick 77 so that no teacher request remains in the delay line. These are diagnostic controls and do not count toward autonomous acceptance. The optional guided experiment from the original lastStop run has been retired. The current plain probe produces only two groups.

## Historical protocols

The blocks below document prior runs. All +1600 reruns, speed reduction and old queues have been retired. Do not launch them. The unrealized descent split was withdrawn before it produced a comparison.


The worker expects this directory one level below the experiment root on the existing simulator host. It uses the R6E diagnostic evaluator, accepted teacher, S400 and R6E-Fix +1600 checkpoints, Holosoma, Isaac Gym, camera stack, and the existing `hsgym` Python environment. See the paths in `stairs.py` and `run.sh`. Original measurement logs and model weights are not distributed here.

Use the archived log already in the private workspace to create `poses.npz` on the simulator host. A measured restart keeps the original joints, measured velocities, previous targets, the preceding nine frames and a two-target approximation of the 30 ms queue. The camera bootstrap is static. Measured stairs, the original depth images and the original plan cache are unavailable. Each profile contains eight poses from one event.

```sh
python3 -B extract_poses.py "$REPLAY_ZIP" poses.npz
python3 -B -m unittest test_r7
../hsgym/bin/python3 -B -m unittest test_r7 test_return
../hsgym/bin/python3 -B study.py preview plus --warm --loop --trim --n 8 --compile
```

Run from the study directory. Every label creates a new directory under `runs/`. Use new names when repeating. The host launcher takes the existing exclusive lock on the assigned RTX 3090. It records start, completion or failure in `jobs.log` and keeps stdout in `logs/`. Keep the shell arguments for one run inside a single quoted string. The simulation uses 2 ms physics steps, 20 ms decisions, 30 ms actuator delay, noisy depth and the original hard termination rules.

### Measured restarts and recovery collection

```sh
bash run.sh 'poseT teacher --pose --capture' 'poseS s400 --pose --capture' \
    'poseN noise --pose' 'poseM measured --pose' 'poseF plus --pose'
bash run.sh 'lockedT teacher --pose --capture --loop' 'lockedS s400 --pose --capture --loop' \
    'giveA timer --pose --loop --capture' 'giveB stable --pose --loop --capture'
bash run.sh 'histT teacher --pose --teacher-history' 'wideS s400 --pose --n 8 --tread wide' \
    'wideT teacher --pose --n 8 --tread wide'
bash run.sh 'sf25 s400 --pose --swap-at 25' 'fs25 plus --pose --swap-at 25' \
    'take10 plus --pose --capture --take-at 10' 'take25 plus --pose --capture --take-at 25'
```

`--swap-at` changes only the active frozen denoiser. The previous plan and the original action and sensor histories remain in place. `--take-at` switches to the teacher without resetting physics. `--teacher-history` reconstructs five actor frames. `--tread same` and `--tread wide` isolate one difficult pose across eight profiles. `--hold` initializes all delay slots with the last known target. The cadence, latency and actuator limits do not change.

```sh
PY=../hsgym/bin/python3
mkdir -p reports
"$PY" -B pose_score.py runs/pose{T,S,N,M,F} runs/locked{T,S} runs/give{A,B}
"$PY" -B recovery_compare.py poseS poseT poseN poseM
"$PY" -B collect_index.py poseT lockedT poseS lockedS giveA giveB take10 take25
"$PY" -B qualify.py
"$PY" -B fork_report.py sf25 fs25 take10 take25
"$PY" -B return_score.py giveA giveB
"$PY" -B paired_alerts.py
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$PY" -B audit_samples.py poseT lockedT giveA giveB poseS lockedS
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$PY" -B -m unittest test_shadow
```

The recovery summary separates first foot swap, contralateral load, sustained posture, forward progress and survival. Treat the original task goal in a short pose run as inapplicable. `recovery.json` is the pose verdict. For a delayed teacher intervention use `reports/<name>.fork.json` to distinguish the common three seconds after reset from the three seconds after takeover.

`index.npz` references the underlying depth frames. `candidate4` requires an uninterrupted four-action teacher horizon and a later recovery window. `reports/qualified.json` lists the stricter supported starts, as [run, tick, environment] with zero-based indices. Use `Collection(name).example(tick, environment)` from `recover_samples.py` to reconstruct the normalized ten-frame input, four point maps, capture ages and four normalized joint targets. The student ignores the logged estimated base velocity. The teacher, student and delayed targets are distinct. Keep failed attempts for analysis. Do not label all teacher ticks as good demonstrations.

### Heading and cross-track control

```sh
bash run.sh 'zeroS s400' 'loopS s400 --loop' 'repeatS s400' \
    'lineS s400 --loop --lateral-gain 0.25'
bash run.sh 'zeroF plus' 'loopF plus --loop' 'repeatF plus' \
    'lineF plus --loop --lateral-gain 0.25'
bash run.sh 'zeroT teacher' 'loopT teacher --loop' 'repeatT teacher' \
    'lineT teacher --loop --lateral-gain 0.25'
"$PY" -B field_report.py zeroS loopS repeatS lineS
"$PY" -B compare.py runs/loopS runs/zeroS
"$PY" -B compare.py runs/repeatS runs/zeroS
"$PY" -B course_compare.py zeroS,loopS,30 loopS,lineS,30
```

The feedback law acts on positive forward requests with exactly zero manual turn and lateral input. The default yaw gain is 0.5 per second with a ±0.28 rad/s cap. The optional cross-track term uses the preceding online odometry displacement normal to the desired line. `--curvature` is a separate diagnostic scaling yaw by recent achieved forward travel. It was not adopted. Simulator heading comes from integrated relative orientation and translation from stance odometry. Neither uses ground-truth lateral position. The archived runtime replay uses the recorded odometry consumer.

Each 14-second test uses 64 unique stair profiles in groups of 16 at levels 2, 4, 6 and 8. The first nonzero forward command occurs at tick 30. `compare.py` locates the first observed command difference. `course_compare.py` uses an explicit common decision and compares all pre-decision states before including a pair in the matched subset. Keep the full counts too. Compare gains against losses and same-weight flips.

### Continuous approach and cache exposure

```sh
bash run.sh 'warmZero plus --warm --n 8' 'warmLoop plus --warm --n 8 --loop' \
    'warmRepeat plus --warm --n 8' 'warmTrim plus --warm --n 8 --loop --trim' \
    'warmLine plus --warm --n 8 --loop --trim --lateral-gain 0.25'
bash run.sh 'dualKeep plus --warm --n 8 --loop --shadow keep' \
    'dualSwitch plus --warm --n 8 --loop --shadow switch'
"$PY" -B field_report.py warmZero warmLoop warmRepeat warmTrim warmLine dualKeep dualSwitch
"$PY" -B course_score.py warmZero warmLoop warmRepeat warmTrim warmLine dualKeep dualSwitch
"$PY" -B warm_audit.py warmZero warmLoop warmRepeat warmTrim warmLine dualKeep dualSwitch
"$PY" -B course_compare.py warmTrim,warmLine,30 warmZero,warmLoop,1400
```

The held-out 64 lanes use `--warm --n 64 --warm-seed 72520000 --seed 72521000 --loop --trim`, once with the extra `--lateral-gain 0.25` and a repeated control. `--warm-seed` selects the first terrain seed. The independent simulator seed controls sensing and startup. Hash the descending portion of the height field to verify distinct flights, excluding approach length.

`acceptance.json` retains the 14-second observation window and its original heading and position anchor at the start of that window. Scores require the legacy objective, survival, peak heading within 20°, lateral excursion within 0.50 m and no 1.5-second low-progress interval. `course_score.py` also checks the full 42 seconds relative to the original starting line. Both checks must pass. It writes `reports/<label>.course.json` for historical runs without editing their raw scores. New long runs also put this verdict in `result.json` and preserve `tail_passed`. `field_report.py` deliberately describes the tail when comparing with older evaluations.

The cache probe maintains both eviction rules for identical captures. In switch mode, the trimmed bank first drives the simulated controller at tick 1400. Every fifth tick after tick 250 both model evaluations consume the same current proprioceptive input, commands, noise and prior fused plan. Their immediate target difference is measured before actuator limiting. This isolates the single-step effect. Paired physical outcomes require matching histories across runs.

### Offline candidate

Run locally in the source tree containing the archived candidate. These commands only generate or check diffs and replay input packets.

```sh
python3 -B runtime_patch.py > runtime_heading.patch
python3 -B runtime_patch.py --lateral-gain .25 --trim > runtime_line.patch
git -C .. apply --check r7_review_20261225/runtime_heading.patch
git -C .. apply --check r7_review_20261225/runtime_line.patch
python3 -B runtime_replay.py "$REPLAY_ZIP"
python3 -B line_replay.py "$REPLAY_ZIP"
```

The two diffs should never be stacked. The second incorporates the archived distance-based cache patch. Time selection can be checked from timestamps, but actual visual input and the effect on physical motion cannot be reconstructed from this archive.

### Frozen teacher and handback experiments

Keep the private `reports/teacher_candidates.json` from the compatibility check with the three checkpoint hashes. Rerun `rescue_pairs.py` after the two original delayed takeovers. Its 17-scene subset is defined from the original autonomous histories. All experiment labels in the examples refer to the archived conditions. For a new reproduction, use an empty study output root or change all dependent labels together to avoid overwriting evidence. The experiments read the upstream source and apply process-local edits. No upstream script or checkpoint is written.

```sh
"$PY" -B rescue_pairs.py
bash run.sh 'drOff teacher --pose --teacher-actor off' \
    'drOn teacher --pose --teacher-actor on' \
    'earlyOff plus --pose --take-at 10 --capture --teacher-actor off' \
    'earlyOn plus --pose --take-at 10 --capture --teacher-actor on'
bash run.sh 'againT teacher --pose --capture' \
    'again10 plus --pose --capture --take-at 10' \
    'againF plus --pose' \
    'againA timer --pose --loop --capture'
"$PY" -B pose_score.py runs/{drOff,drOn,earlyOff,earlyOn,againT,again10,againF,againA}
"$PY" -B collect_index.py earlyOff earlyOn againT again10 againA
"$PY" -B fork_report.py earlyOff earlyOn again10
"$PY" -B teacher_trial.py drOff drOn earlyOff earlyOn againT again10
"$PY" -B recovery_compare.py poseF againF
"$PY" -B return_score.py giveA againA
"$PY" -B monitor_audit.py giveA giveB againA
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$PY" -B audit_samples.py earlyOff earlyOn --report dr_samples
```

A decision at k first reaches the actuator in the second half of k+1. The entire k+2 interval is under control of the new actor, starting with the first decision. Keep reset, takeover and full-delivery windows separate. Never pool a filtered risk subset with the entire cohort. `joint` combines recovery with continued post-load advancement. `teacher_target` identifies the desired target before actuator constraints. The policy processes are frozen throughout.

```sh
R7_WORKER=short_teacher.py bash run.sh 'helpF4 plus 4' \
    'helpF20 plus 20' \
    'helpS4 s400 4' \
    'helpS20 s400 20' \
    'steerF4 plus 4 --loop' \
    'steerF20 plus 20 --loop' \
    'steerS4 s400 4 --loop' \
    'steerS20 s400 20 --loop'
"$PY" -B short_compare.py
"$PY" -B short_compare.py helpF4 helpF20 helpS4 helpS20 steerF4 steerF20 steerS4 steerS20
```

These are forced prefixes of four or twenty executed teacher decisions. The student continues observing every tick. The first full student ticks are 6 and 22. Compare post-handover travel on the common interval [22, 150). The three seconds starting at delivery extend beyond the historical controls. Actuator records retain the delayed, rate-limited and PD-projected commands at 2 ms resolution around the change.

### End-to-end collection and evaluation

```sh
R7_WORKER=original_entry.py bash run.sh 'collectorProof collect' \
    'evalProof eval'
R7_WORKER=original_entry.py bash run.sh 'writeProof collect --check-storage'
```

The collector uses the original R6E-Fix DAgger script. The evaluator uses the upstream single-worker entry. Their schedules and randomization differ. Audit the unmodified program, requested intent, actor state, student histories and applied commands in `course_audit.json`. The original evaluator suppresses user commands during its startup blend. Keep this separate from steering. A corrected turn changes the applied command while preserving straight-task scoring. `--check-storage` additionally invokes the original HDF5 writer under the run directory. Retain `summary.json`, `storage.json`, the trace and audit. Remove only verified temporary HDF5 files from that diagnostic after comparing their exact file hashes. These files are never part of the training manifest.

### Mixed requests and interventions

The simulator host has the private `route_commands.npz`, `route_commands.json`, and R7-A scene / depth stream code. The command SHA-256 entries cover the raw float32 arrays. Scene indices are one-based in summaries. Ticks are zero-based. Do not transfer logs, calibration data or private inputs to a public repository.

```sh
R7_WORKER=route.py bash run.sh 'mixFree plus stop --release' \
    'mixHold plus stop' \
    'mixHold2 plus stop' \
    'mixFree2 plus stop --release'
R7_WORKER=route.py bash run.sh 'mixGo plus go' \
    'mixGo2 plus go'
R7_WORKER=route.py bash run.sh 'lockedFree plus stop --prefix mixHold --release' \
    'lockedHold plus stop --prefix mixHold' \
    'lockedHold2 plus stop --prefix mixHold2' \
    'lockedFree2 plus stop --prefix mixHold2 --release'
R7_WORKER=route.py bash run.sh 'forkBase plus stop --release --prefix mixFree2 --rescue student' \
    'forkTeach plus stop --release --prefix mixFree2 --rescue teacher' \
    'forkSteer plus stop --release --prefix mixFree2 --rescue student-steer' \
    'forkBoth plus stop --release --prefix mixFree2 --rescue teacher-steer' \
    'forkHold plus stop --prefix mixHold --rescue student' \
    'forkHoldT plus stop --prefix mixHold --rescue teacher'
"$PY" -B route_pair.py mixFree,mixHold mixFree2,mixHold2 mixHold,mixGo lockedFree,lockedHold
"$PY" -B progress_audit.py mixFree mixHold mixFree2 mixHold2
"$PY" -B monitor_motion.py mixFree mixHold mixFree2 mixHold2
"$PY" -B route_recovery.py forkBase forkTeach forkSteer forkBoth forkHold forkHoldT
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$PY" -B onset.py forkBase forkTeach forkSteer forkBoth forkHold forkHoldT
```

`--prefix` reuses only the source's raw four-action predictions until the declared fork. The command, point map, fusion, queue and physics continue running. The changed request starts at 415. The first difference in feedback after the stop is possible at 461. Use `--fork-at-entry` to place a same-request control at 415. A complete 75-interval progress measurement is available at 543. Rescue measurements preserve both the original 325-control verdict and the suffix outcome. The former includes the entire slow prefix. Never count overlapping windows as independent failures.

Compile the offline inertial probe against the private, unchanged archived header. Both observer versions publish at 50 Hz. The filter advances at 50 or 500 Hz using idealized finite differences and simulated leg measurements. Check `clock` for first-substep alignment. A 500 Hz run also includes a 50 Hz reconstruction of that very run. Neither filter supplies inputs to the policy.

```sh
sha256sum ImuLegESKF.h && g++ -std=c++17 -O2 -fPIC -shared -I/usr/include/eigen3 eskf_probe.cpp -o eskf_probe.so
R7_WORKER=route.py bash run.sh 'imuFree2 plus stop --release --prefix mixFree2 --inertial' \
    'imuHold plus stop --prefix mixHold --inertial' \
    'imuFree plus stop --release --prefix mixFree --inertial' \
    'imuHold2 plus stop --prefix mixHold2 --inertial'
"$PY" -B route_pair.py mixFree2,imuFree2 mixHold,imuHold mixFree,imuFree mixHold2,imuHold2
"$PY" -B imu_audit.py mixFree mixHold mixFree2 mixHold2
"$PY" -B imu_audit.py imuFree2 imuHold imuFree imuHold2
```

### Separating the approach from the descent

```sh
bash run.sh 'beforeLine plus --warm --n 64 --loop --trim --warm-seed 72520000 --seed 72521000 --lateral-gain 0.25 --lateral-phase approach' \
    'afterLine plus --warm --n 64 --loop --trim --warm-seed 72520000 --seed 72521000 --lateral-gain 0.25 --lateral-phase tail'
bash run.sh 'lineS2 s400 --loop --lateral-gain 0.25' \
    'lineF2 plus --loop --lateral-gain 0.25' \
    'lineT2 teacher --loop --lateral-gain 0.25'
"$PY" -B field_report.py beforeLine afterLine lineS2 lineF2 lineT2
"$PY" -B course_score.py beforeLine afterLine
"$PY" -B course_compare.py longLine,beforeLine,1400 longYaw,afterLine,1400
"$PY" -B course_phases.py beforeLine afterLine lineS2 lineF2 lineT2
"$PY" -B course_precursors.py beforeLine afterLine lineS2 lineF2 lineT2
```
