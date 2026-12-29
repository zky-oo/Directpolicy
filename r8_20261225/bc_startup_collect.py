#!/usr/bin/env python3
"""R8 cold-start pure-teacher BC collector (reuses bc_collect and bc_scene).

Only changes the stand -> policy activation ramp to match eval_multiskill_dp.py:
  k0..9   : alpha = 0.0 (stand)
  k10..28 : alpha = (k - 9) / 20.0
  k>=29   : alpha = 1.0 (full teacher)

Execution chain: raw = defaults + clip(act, -100, 100) * scales -> blend with
stand -> upper clamp (ref +/- 0.20) -> joint limits (+/- 0.025) -> 30 ms queue.
`state[67:96]` records previous actual downstream `target`.
For BC labels, `teacher_target` stores pre-blend `teacher_raw_target` on k0..28
(so student runtime does not double-blend) and clipped downstream `target` from
k29 onward.  Extra arrays saved in ticks.npz: target, alpha, teacher_raw_target.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bc_collect
import bc_scene
from route_control import N_TICKS

RAMP_START_TICK = 9
RAMP_TICKS = 20.0
FULL_POLICY_TICK = 29
ARM_CLAMP_RAD = 0.20
LIMIT_INSET_RAD = 0.025

LABEL_RULE = dict(
    alpha_formula="clip((k - 9) / 20, 0, 1)",
    execution_chain=(
        "raw=defaults+clip(act,-100,100)*scales -> stand+alpha*(raw-stand) "
        "-> upper_clamp(ref+/-0.20) -> limits_clip(+/-0.025) -> 30ms_queue"
    ),
    state_last_target_slice="state[67:96] == previous actual downstream target",
    teacher_target_k0_28="pre-blend teacher_raw_target (avoid runtime double-blend)",
    teacher_target_k29_plus="actual clipped downstream target (same as bc_collect)",
    extra_tick_keys=["teacher_raw_target", "target", "alpha"],
)


def ramp_alpha(step: int) -> float:
    return float(np.clip((int(step) - RAMP_START_TICK) / RAMP_TICKS, 0.0, 1.0))


class StartupBCCollect(bc_collect.BCCollect):
    """bc_collect.BCCollect with student startup ramp and prefix truncation."""

    def __init__(self, opt):
        super().__init__(opt)
        self.full_scenario_steps = int(len(self.req))
        if opt.steps > 0:
            if opt.steps < 30 or opt.steps > self.full_scenario_steps:
                raise ValueError(
                    f"--steps must be 0 or in [30, {self.full_scenario_steps}], got {opt.steps}"
                )
            self.req = self.req[: int(opt.steps)].copy()
            self.steps = int(len(self.req))

    def select(self, step, cmd_in, limits, defaults, scales, ref, footpos, root, live, stand):
        act, teacher_cmd = self.teacher.action()
        raw = defaults + np.clip(act, -100.0, 100.0) * scales
        alpha = ramp_alpha(step)
        target = stand[None, :] + alpha * (raw - stand[None, :])
        target[:, 15:] = np.clip(target[:, 15:], ref[None, :] - ARM_CLAMP_RAD, ref[None, :] + ARM_CLAMP_RAD)
        target = np.clip(target, limits[:, 0] + LIMIT_INSET_RAD, limits[:, 1] - LIMIT_INSET_RAD)
        last_cmd = self.data["cmd"][-1]
        last_input = self.data["teacher_input"][-1]
        active = np.asarray(live, dtype=bool)
        if np.any(active):
            np.testing.assert_allclose(teacher_cmd[active], last_cmd[active], atol=1e-5, rtol=0)
            np.testing.assert_allclose(last_input[active], last_cmd[active], atol=1e-5, rtol=0)
        raw_f32 = raw.astype(np.float32)
        target_f32 = target.astype(np.float32)
        label = raw_f32 if int(step) < FULL_POLICY_TICK else target_f32
        self.record(
            teacher_cmd=teacher_cmd.astype(np.float32),
            teacher_target=label,
            teacher_raw_target=raw_f32,
            target=target_f32,
            alpha=np.float32(alpha),
        )
        return target_f32

    def save(self):
        super().save()
        meta_path = self.out / "bc.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["startup_ramp"] = dict(
            enabled=True,
            ramp_start_tick=RAMP_START_TICK,
            ramp_ticks=int(RAMP_TICKS),
            full_policy_tick=FULL_POLICY_TICK,
            prefix_steps=int(self.steps),
            full_scenario_steps=int(self.full_scenario_steps),
            truncated_prefix=bool(self.steps < self.full_scenario_steps),
            label_definition=LABEL_RULE,
        )
        meta_path.write_text(
            json.dumps(
                meta,
                indent=2,
                allow_nan=False,
                default=lambda o: o.tolist() if hasattr(o, "tolist") else o.item() if hasattr(o, "item") else str(o),
            ),
            encoding="utf-8",
        )
        bc_collect.validate_outputs(self.out)


def patch_source(opt, src=None):
    src = bc_collect.patch_source(opt, src)
    old = "                target = trial.select(step, cmd_in, limits, defaults, scales, ref_upper, footpos, root, live)\n"
    new = "                target = trial.select(step, cmd_in, limits, defaults, scales, ref_upper, footpos, root, live, stand)\n"
    if src.count(old) != 1:
        raise ValueError(f"expected 1 trial.select call, got {src.count(old)}")
    src = src.replace(old, new, 1)
    assert "PointMapStudentAdapter" not in src and "student.step" not in src
    return src


def execute(opt):
    src = patch_source(opt)
    code = compile(src, "<r8-bc-startup-collect>", "exec")
    if opt.compile:
        sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
        print(json.dumps(dict(
            compile="ok",
            scenario=opt.scenario,
            split=opt.split,
            seed=int(opt.seed),
            n=int(opt.n),
            steps=int(opt.steps),
            patched_sha256=sha,
            alpha_samples={str(k): ramp_alpha(k) for k in (0, 9, 10, 19, 28, 29, 30)},
        ), indent=2))
        return code
    trial = StartupBCCollect(opt)
    sys.argv = [
        str(bc_collect.upstream.__file__), "--worker", "--checkpoint", str(bc_collect.TEACHER),
        "--output", str(trial.out), "--terrain", "stairs_down",
        "--num-envs", str(opt.n), "--seed", str(opt.seed), "--vx", str(bc_collect.FULL_STICK),
        "--delay-substeps", str(bc_collect.DELAY_SUBSTEPS), "--static", str(bc_collect.STATIC),
        "--dynamic", str(bc_collect.DYNAMIC), "--foot-mu-left", str(bc_collect.FOOT_MU_LEFT),
        "--foot-mu-right", str(bc_collect.FOOT_MU_RIGHT),
        "--cfg-mode", "off", "--cfg-scale", "1.0", "--noisy-depth",
        "--seconds", str(trial.steps * 0.02),
    ]
    ns = dict(
        __name__="__main__",
        __file__=str(bc_collect.upstream.base_ev.ORIG_EVAL),
        _r6e_flat_breakdown=bc_collect.upstream.compute_flat_segment_breakdown,
        _r6e_install_tm_recorder=bc_collect.upstream.install_single_pass_termination_recorder,
        trial=trial,
        bc_scene=bc_scene,
    )
    exec(code, ns)
    return trial.out


def parser():
    p = argparse.ArgumentParser(description="R8 cold-start pure-teacher BC prefix collector")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--split", required=True, choices=("train", "val"))
    p.add_argument("--scenario", required=True, choices=("straight", "turn"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--steps", type=int, default=160, help="prefix length (0 = full scenario)")
    p.add_argument("--compile", action="store_true")
    return p


def main(argv=None):
    opt = parser().parse_args(argv)
    if opt.n < 8 or opt.n % 8:
        parser().error("--n must be a positive multiple of 8")
    opt.finish_descent = False
    opt.policy = "teacher"
    opt.pose = opt.tread = opt.warm = opt.shadow = opt.curvature = None
    opt.swap_at = opt.take_at = opt.prefix = opt.rescue = None
    opt.capture = opt.teacher_history = opt.teacher_actor = opt.fork_at_entry = opt.inertial = False
    opt.loop, opt.trim, opt.release = True, True, False
    opt.lateral_gain, opt.lateral_phase, opt.cap, opt.gain = 0.25, None, 0.28, 0.5
    opt.restore_at = N_TICKS
    opt.seconds = None
    return execute(opt)


if __name__ == "__main__":
    main()
