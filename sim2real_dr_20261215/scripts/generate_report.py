"""Generate consolidated Sim2Real DR pipeline REPORT.md from Stage 1-3 & Gate 1-2 JSONs.

Compiles:
  1. logs/smoke_test.json
  2. evals/gate1_teacher_stress.json
  3. datasets/vx_audit.json
  4. Odom unit test result (e.g. logs/odom_unit_test.json)
  5. evals/gate2_clean11.json
  6. evals/gate2_stress.json

Supports `--partial` (or default graceful placeholders when tested before all JSONs exist)
and `--strict` (exits non-zero if any input JSON is missing OR any semantic acceptance gate fails).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

DEFAULT_WORK_DIR = Path('/data/g1_stairs_work/sim2real_dr_20261215')
DEFAULT_SMOKE = DEFAULT_WORK_DIR / 'logs/smoke_test.json'
DEFAULT_GATE1 = DEFAULT_WORK_DIR / 'evals/gate1_teacher_stress.json'
DEFAULT_VX_AUDIT = DEFAULT_WORK_DIR / 'datasets/vx_audit.json'
DEFAULT_ODOM_TEST = DEFAULT_WORK_DIR / 'logs/odom_unit_test.json'
DEFAULT_GATE2_CLEAN11 = DEFAULT_WORK_DIR / 'evals/gate2_clean11.json'
DEFAULT_GATE2_STRESS = DEFAULT_WORK_DIR / 'evals/gate2_stress.json'
DEFAULT_OUTPUT = DEFAULT_WORK_DIR / 'REPORT.md'

ODOM_FALLBACK_NAMES = (
    'logs/odom_unit_test.json',
    'logs/odom_self_test.json',
    'logs/odom_test.json',
)


def _load_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, f'MISSING ({path})'
    try:
        return json.loads(path.read_text()), None
    except Exception as exc:
        return None, f'ERROR reading {path}: {exc}'


def _resolve_odom_path(explicit: Path, work_dir: Path) -> Path:
    if explicit.is_file():
        return explicit
    for rel in ODOM_FALLBACK_NAMES:
        cand = work_dir / rel
        if cand.is_file():
            return cand
    return explicit


def _fmt_bool(val: Any) -> str:
    if val is True:
        return 'PASS'
    if val is False:
        return 'FAIL'
    return 'PENDING'


def _fmt_pct(val: Any) -> str:
    if isinstance(val, (int, float)):
        return f'{val * 100:.1f}%'
    return 'N/A'


def _fmt_num(val: Any, digits: int = 3) -> str:
    if isinstance(val, (int, float)):
        return f'{val:.{digits}f}'
    return 'N/A'


def render_smoke_section(data: dict[str, Any] | None, err: str | None) -> list[str]:
    lines = ['## 1. Stage 1 DR Smoke Test (`logs/smoke_test.json`)', '']
    if data is None:
        lines.append(f'> **Status:** `PENDING` — {err}')
        lines.append('')
        return lines

    passed = data.get('all_passed')
    lines.append(f'- **Overall:** `{_fmt_bool(passed)}`')
    lines.append(f'- **Base Checkpoint:** `{data.get("checkpoint", "N/A")}`')
    tgt_gpu = data.get('gpu', {}).get('target_gpu', {})
    if tgt_gpu:
        lines.append(
            f'- **Target GPU:** index `{tgt_gpu.get("index")}` ({tgt_gpu.get("name")}), '
            f'mem `{tgt_gpu.get("memory_used_mib")} MiB`, util `{tgt_gpu.get("utilization_gpu_pct")}%`'
        )
    metrics = data.get('metrics', {})
    if metrics:
        kp = metrics.get('kp_scale', {})
        kd = metrics.get('kd_scale', {})
        lines.append(
            f'- **Key DR Parameters:** `domain_rand_scale={metrics.get("domain_rand_scale")}`, '
            f'`kp=[{_fmt_num(kp.get("min"), 3)}, {_fmt_num(kp.get("max"), 3)}]`, '
            f'`kd=[{_fmt_num(kd.get("min"), 3)}, {_fmt_num(kd.get("max"), 3)}]`, '
            f'`rfi_lim={metrics.get("torque_rfi_lim")}`, '
            f'`delay_50hz={metrics.get("action_delay_unique")}`, '
            f'`push_max_vel={metrics.get("push_max_vel")}`'
        )
    checks = data.get('checks', {})
    if checks:
        lines.append('')
        lines.append('| Check | Result |')
        lines.append('|---|---|')
        for k, v in checks.items():
            lines.append(f'| `{k}` | `{_fmt_bool(v)}` |')
    lines.append('')
    return lines


def render_gate1_section(data: dict[str, Any] | None, err: str | None) -> list[str]:
    lines = ['## 2. Gate 1 Teacher Stress Evaluation (`evals/gate1_teacher_stress.json`)', '']
    if data is None:
        lines.append(f'> **Status:** `PENDING` — {err}')
        lines.append('')
        return lines

    summary = data.get('summary', {})
    if not summary:
        lines.append('> **Status:** `PENDING` — empty `summary` in gate1 JSON.')
        lines.append('')
        return lines

    lines.append(f'- **Updated UTC:** `{data.get("updated_at_utc", "N/A")}`')
    lines.append('')
    lines.append('| Terrain | Checkpoint | Regime | Passed | Pass Rate | Mean Dist (m) | `dq_legs` p95 / max (rad/s) | Lower Tau Sat | Gate 1 |')
    lines.append('|---|---|---|---|---|---|---|---|---|')
    for terrain, tdata in summary.items():
        for label, cdata in tdata.items():
            for regime, r in cdata.items():
                g1_ok = r.get('gate1_checks', {}).get('passed')
                lines.append(
                    f'| `{terrain}` | `{label}` | `{regime}` | '
                    f'{r.get("passed", "?")}/{r.get("total", "?")} | {_fmt_pct(r.get("pass_rate"))} | '
                    f'{_fmt_num(r.get("mean_distance_m"), 2)} | '
                    f'{_fmt_num(r.get("dq_legs_p95_rad_s"), 2)} / {_fmt_num(r.get("dq_legs_max_rad_s"), 2)} | '
                    f'{_fmt_pct(r.get("lower_torque_sat_frac"))} | `{_fmt_bool(g1_ok)}` |'
                )
    lines.append('')
    return lines


def render_vx_audit_section(data: dict[str, Any] | None, err: str | None) -> list[str]:
    lines = ['## 3. Anti-P0-1 Dataset Velocity Audit (`datasets/vx_audit.json`)', '']
    if data is None:
        lines.append(f'> **Status:** `PENDING` — {err}')
        lines.append('')
        return lines

    act = data.get('overall_active_frames', {})
    cr = data.get('overall_episode_cruise', {})
    lines.append(f'- **Audit Gate:** `{_fmt_bool(data.get("passed"))}` (threshold `>= {data.get("threshold", 0.45)} m/s`, min fraction `> {data.get("min_frac", 0.30)}`)')
    lines.append(f'- **Episodes Scanned:** `{data.get("episodes_scanned", "N/A")}`')
    lines.append(
        f'- **Active Frames `vx`:** min `{_fmt_num(act.get("min"), 3)}`, p50 `{_fmt_num(act.get("p50"), 3)}`, '
        f'p95 `{_fmt_num(act.get("p95"), 3)}`, max `{_fmt_num(act.get("max"), 3)}`, '
        f'`frac >= threshold` = `{_fmt_pct(act.get("frac_ge_threshold"))}`'
    )
    lines.append(
        f'- **Episode Cruise `vx`:** min `{_fmt_num(cr.get("min"), 3)}`, p50 `{_fmt_num(cr.get("p50"), 3)}`, '
        f'max `{_fmt_num(cr.get("max"), 3)}`, `frac >= threshold` = `{_fmt_pct(cr.get("frac_ge_threshold"))}`'
    )
    per_t = data.get('per_terrain', {})
    if per_t:
        lines.append('')
        lines.append('| Terrain | Active Frames | Mean `vx` (m/s) | Active `>= thr` | Cruise `>= thr` |')
        lines.append('|---|---|---|---|---|')
        for terrain, td in per_t.items():
            ta = td.get('active_frames', {})
            tc = td.get('episode_cruise', {})
            lines.append(
                f'| `{terrain}` | {ta.get("count", 0)} | {_fmt_num(ta.get("mean"), 3)} | '
                f'{_fmt_pct(ta.get("frac_ge_threshold"))} | {_fmt_pct(tc.get("frac_ge_threshold"))} |'
            )
    lines.append('')
    return lines


def render_odom_section(data: dict[str, Any] | None, err: str | None) -> list[str]:
    lines = ['## 4. Anti-P0-2 Clean Non-Recursive Odometry Unit Test', '']
    if data is None:
        lines.append(f'> **Status:** `PENDING` — {err}')
        lines.append('')
        return lines

    passed = data.get('passed', data.get('all_passed'))
    if passed is None and 'test_odom_no_recursive_drift' in data:
        passed = (data['test_odom_no_recursive_drift'] == 'PASS')
    lines.append(f'- **Unit Test Gate:** `{_fmt_bool(passed)}`')
    if 'scale_1_0_bit_equiv_err' in data:
        lines.append(f'- **`scale=1.0` Bit-Equivalence Error:** `{data["scale_1_0_bit_equiv_err"]}`')
    if 'linear_100step' in data:
        lines.append(f'- **100-Step Linear Scaling (`1.00 m` true):** `{json.dumps(data["linear_100step"])}`')
    if 'stationary_drift_m' in data:
        lines.append(f'- **Stationary Drift (`< 1 mm` req):** `{data["stationary_drift_m"]:.6f} m`')
    if 'turn_90deg_pos_o' in data:
        lines.append(f'- **90-deg Turn + 1 m Forward `pos_o`:** `{data["turn_90deg_pos_o"]}`')
    if isinstance(data.get('non_recursive'), dict):
        nr = data['non_recursive']
        lines.append(
            f'- **Non-Recursive Bounded Drift:** `clean_dist={nr.get("clean_dist_m")} m`, '
            f'`noisy_dist={nr.get("noisy_dist_m")} m`, `drift_ratio={nr.get("drift_ratio")}`, '
            f'`cum_dist={nr.get("tracker_cum_dist_m")} m`, `pos_o_untouched={nr.get("pos_o_untouched")}`'
        )
    if isinstance(data.get('old_p0_2_explosion_demo'), dict):
        p0 = data['old_p0_2_explosion_demo']
        lines.append(
            f'- **Legacy P0-2 Reference Explosion (100 steps @ 1.15x):** '
            f'`exploded_pos_o_x={_fmt_num(p0.get("exploded_pos_o_x_m"), 1)} m` '
            f'({p0.get("explosion_factor", 0):.1f}x vs true `{p0.get("true_distance_m")} m`)'
        )
    for key in ('checks', 'tests'):
        if isinstance(data.get(key), dict):
            lines.append('')
            lines.append('| Test Case | Result |')
            lines.append('|---|---|')
            for k, v in data[key].items():
                lines.append(f'| `{k}` | `{_fmt_bool(v)}` |')
    lines.append('')
    return lines


def render_gate2_clean11_section(data: dict[str, Any] | None, err: str | None) -> list[str]:
    lines = ['## 5. Gate 2 Standard 11-Terrain Benchmark (`evals/gate2_clean11.json`)', '']
    if data is None:
        lines.append(f'> **Status:** `PENDING` — {err}')
        lines.append('')
        return lines

    cand = data.get('finetuned', data)
    sp = cand.get('standing_probe', {})
    lines.append(
        f'- **Gate 2 Clean-11 Verdict:** `{_fmt_bool(data.get("passed_gate", cand.get("passed_gate")))}` '
        f'(threshold `>= {data.get("pass_threshold", 162)}/{data.get("total_episodes", 176)}` + `standing_probe`)'
    )
    lines.append(
        f'- **Candidate (`{cand.get("label", "finetuned")}`):** '
        f'`{cand.get("total_passed", "?")}/{cand.get("total_episodes", 176)}` passed '
        f'({_fmt_pct(cand.get("pass_rate"))}), '
        f'`{cand.get("total_survived", "?")}/{cand.get("total_episodes", 176)}` survived '
        f'({_fmt_pct(cand.get("survival_rate"))})'
    )
    if sp:
        lines.append(
            f'- **`standing_probe`:** `{_fmt_bool(sp.get("passed"))}` '
            f'(`cfg_mode={sp.get("cfg_mode")}`, `breakaway_035_rad={sp.get("breakaway_035_rad")}`, '
            f'`breakaway_050_rad={sp.get("breakaway_050_rad")}`, '
            f'`null_indep={sp.get("null_independence")}`, `parity={sp.get("scale_one_parity")}`)'
        )

    cohorts = cand.get('cohorts', {})
    base_cohorts = data.get('baseline', {}).get('cohorts', {}) if isinstance(data.get('baseline'), dict) else {}
    if cohorts:
        lines.append('')
        if base_cohorts:
            lines.append('| Cohort | Baseline Passed (Surv) | Finetuned Passed (Surv) | Finetuned `vx_rmse` | Max Excess (deg) |')
            lines.append('|---|---|---|---|---|')
            for tag, r in cohorts.items():
                br = base_cohorts.get(tag, {})
                b_str = f'{br.get("passed", "?")}/{br.get("episodes", "?")} ({br.get("survived", "?")})' if br else 'N/A'
                f_str = f'{r.get("passed", "?")}/{r.get("episodes", "?")} ({r.get("survived", "?")})'
                lines.append(
                    f'| `{tag}` | {b_str} | {f_str} | {_fmt_num(r.get("vx_rmse"), 4)} | {_fmt_num(r.get("max_excess_deg"), 2)} |'
                )
        else:
            lines.append('| Cohort | Passed | Survived | `vx_rmse` | Max Excess (deg) | `knee_max_dq` |')
            lines.append('|---|---|---|---|---|---|')
            for tag, r in cohorts.items():
                lines.append(
                    f'| `{tag}` | {r.get("passed", "?")}/{r.get("episodes", "?")} | '
                    f'{r.get("survived", "?")}/{r.get("episodes", "?")} | '
                    f'{_fmt_num(r.get("vx_rmse"), 4)} | {_fmt_num(r.get("max_excess_deg"), 2)} | '
                    f'{_fmt_num(r.get("knee_max_dq"), 2)} |'
                )
    lines.append('')
    return lines


def render_gate2_stress_section(data: dict[str, Any] | None, err: str | None) -> list[str]:
    lines = ['## 6. Gate 2 P0-Free Harsh Sim2Real Stress (`evals/gate2_stress.json`)', '']
    if data is None:
        lines.append(f'> **Status:** `PENDING` — {err}')
        lines.append('')
        return lines

    lines.append(f'- **Finetuned >= Baseline on Both Terrains:** `{_fmt_bool(data.get("finetuned_ge_baseline_both_terrains"))}`')
    terrains = data.get('terrains', {})
    if terrains:
        lines.append('')
        lines.append('| Terrain | Checkpoint | Passed | Survival | `vx_rmse` | `dq_legs` p95 / max | Tau Sat | Push Recov |')
        lines.append('|---|---|---|---|---|---|---|---|')
        for terrain, entries in terrains.items():
            for label in ('baseline', 'finetuned'):
                if label not in entries:
                    continue
                r = entries[label]
                lines.append(
                    f'| `{terrain}` | `{label}` | {r.get("passed", "?")}/{r.get("episodes", "?")} ({_fmt_pct(r.get("pass_rate"))}) | '
                    f'{r.get("survived", "?")}/{r.get("episodes", "?")} ({_fmt_pct(r.get("survival_rate"))}) | '
                    f'{_fmt_num(r.get("vx_rmse_m_s"), 4)} | '
                    f'{_fmt_num(r.get("dq_legs_p95_rad_s"), 2)} / {_fmt_num(r.get("dq_legs_max_rad_s"), 2)} | '
                    f'{_fmt_pct(r.get("lower_torque_sat_frac"))} | '
                    f'{r.get("push_events_recovered", 0)}/{r.get("push_events_applied", 0)} |'
                )

    summary = data.get('summary', {})
    if summary:
        lines.append('')
        lines.append('| Terrain | Baseline | Finetuned | Delta Pass Rate |')
        lines.append('|---|---|---|---|')
        for terrain, s in summary.items():
            delta = s.get('delta_pass_rate')
            d_str = f'{delta * 100:+.1f} pp' if isinstance(delta, (int, float)) else 'N/A'
            lines.append(
                f'| `{terrain}` | {s.get("baseline_passed")} ({_fmt_pct(s.get("baseline_pass_rate"))}) | '
                f'{s.get("finetuned_passed")} ({_fmt_pct(s.get("finetuned_pass_rate"))}) | `{d_str}` |'
            )
    lines.append('')
    return lines


def evaluate_report_gates(
    smoke: dict[str, Any] | None,
    gate1: dict[str, Any] | None,
    vx_audit: dict[str, Any] | None,
    odom: dict[str, Any] | None,
    g2_clean: dict[str, Any] | None,
    g2_stress: dict[str, Any] | None,
) -> dict[str, Any]:
    """Evaluate semantic pass/fail for all 6 pipeline gates plus candidate SHA consistency."""
    gates: dict[str, bool] = {}
    details: dict[str, str] = {}

    gates['smoke_test'] = bool(isinstance(smoke, dict) and smoke.get('all_passed') is True)
    details['smoke_test'] = 'all_passed=True' if gates['smoke_test'] else 'missing or all_passed!=True'

    g1_ok = False
    g1_desc = 'missing'
    if isinstance(gate1, dict):
        winners = gate1.get('recommended_winners', {})
        if isinstance(winners, dict):
            w_down = winners.get('stairs_down', {})
            w_up = winners.get('stairs_up', {})
            down_ok = isinstance(w_down, dict) and w_down.get('passed') is True and bool(str(w_down.get('label') or '').strip())
            up_ok = isinstance(w_up, dict) and w_up.get('passed') is True and bool(str(w_up.get('label') or '').strip())
            g1_ok = bool(down_ok and up_ok)
            g1_desc = f"down={w_down.get('label') if isinstance(w_down, dict) else None}({w_down.get('passed') if isinstance(w_down, dict) else None}), up={w_up.get('label') if isinstance(w_up, dict) else None}({w_up.get('passed') if isinstance(w_up, dict) else None})"
    gates['gate1_teacher_stress'] = g1_ok
    details['gate1_teacher_stress'] = g1_desc

    gates['vx_audit'] = bool(isinstance(vx_audit, dict) and vx_audit.get('passed') is True)
    details['vx_audit'] = f"passed={vx_audit.get('passed') if isinstance(vx_audit, dict) else None}"

    odom_ok = False
    if isinstance(odom, dict):
        o_val = odom.get('passed', odom.get('all_passed'))
        if o_val is None and 'test_odom_no_recursive_drift' in odom:
            o_val = (odom['test_odom_no_recursive_drift'] == 'PASS')
        odom_ok = (o_val is True)
    gates['odom_unit_test'] = odom_ok
    details['odom_unit_test'] = f"passed={odom_ok}"

    g2c_ok = False
    g2c_desc = 'missing'
    c_sha = ''
    if isinstance(g2_clean, dict):
        cand = g2_clean.get('finetuned', g2_clean) if isinstance(g2_clean.get('finetuned', g2_clean), dict) else {}
        c_sha = str(cand.get('checkpoint_sha256') or '').strip()
        sp = cand.get('standing_probe', {})
        ep_ok = cand.get('total_episodes') == 176
        pass_ok = isinstance(cand.get('total_passed'), int) and cand['total_passed'] >= 162
        sp_ok = isinstance(sp, dict) and sp.get('passed') is True
        g2c_ok = bool(g2_clean.get('passed_gate') is True and cand.get('passed_gate') is True and ep_ok and pass_ok and sp_ok)
        g2c_desc = f"{cand.get('total_passed')}/{cand.get('total_episodes')}, standing_probe={sp.get('passed') if isinstance(sp, dict) else None}"
    gates['gate2_clean11'] = g2c_ok
    details['gate2_clean11'] = g2c_desc

    g2s_ok = False
    g2s_desc = 'missing'
    s_shas: list[str] = []
    if isinstance(g2_stress, dict):
        g2s_ok = bool(g2_stress.get('passed_gate') is True and g2_stress.get('finetuned_strictly_beats_baseline') is True)
        terrains = g2_stress.get('terrains', {})
        if isinstance(terrains, dict):
            for t in ('stairs_down', 'stairs_up'):
                t_cand = terrains.get(t, {}).get('finetuned', {}) if isinstance(terrains.get(t), dict) else {}
                sha = str(t_cand.get('checkpoint_sha256') or '').strip() if isinstance(t_cand, dict) else ''
                s_shas.append(sha)
        top_sha = str(g2_stress.get('candidate_checkpoint_sha256') or '').strip()
        if top_sha:
            s_shas.append(top_sha)
        g2s_desc = f"passed_gate={g2_stress.get('passed_gate')}, strictly_beats={g2_stress.get('finetuned_strictly_beats_baseline')}"
    gates['gate2_stress'] = g2s_ok
    details['gate2_stress'] = g2s_desc

    all_shas = [c_sha] + s_shas
    sha_ok = bool(c_sha) and len(s_shas) >= 2 and all(x == c_sha for x in all_shas)
    gates['candidate_sha_consistent'] = sha_ok
    details['candidate_sha_consistent'] = (f"sha={c_sha[:12]}..." if sha_ok else f"shas={all_shas}")

    all_passed = all(gates.values())
    failing = [k for k, v in gates.items() if not v]
    return {
        'gates': gates,
        'details': details,
        'all_gates_passed': all_passed,
        'failing_gates': failing,
    }


def generate_markdown(
    *,
    smoke_path: Path,
    gate1_path: Path,
    vx_audit_path: Path,
    odom_path: Path,
    gate2_clean11_path: Path,
    gate2_stress_path: Path,
) -> tuple[str, dict[str, bool], dict[str, Any]]:
    smoke, smoke_err = _load_json(smoke_path)
    gate1, gate1_err = _load_json(gate1_path)
    vx_audit, vx_err = _load_json(vx_audit_path)
    odom, odom_err = _load_json(odom_path)
    g2_clean, g2c_err = _load_json(gate2_clean11_path)
    g2_stress, g2s_err = _load_json(gate2_stress_path)

    availability = {
        'smoke_test': smoke is not None,
        'gate1_teacher_stress': gate1 is not None,
        'vx_audit': vx_audit is not None,
        'odom_unit_test': odom is not None,
        'gate2_clean11': g2_clean is not None,
        'gate2_stress': g2_stress is not None,
    }
    gate_eval = evaluate_report_gates(smoke, gate1, vx_audit, odom, g2_clean, g2_stress)
    present = sum(1 for v in availability.values() if v)
    ts_utc = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    lines = [
        '# Sim2Real Domain Randomization Fine-Tuning Report (`/data/g1_stairs_work/sim2real_dr_20261215`)',
        '',
        f'- **Generated UTC:** `{ts_utc}`',
        f'- **Inputs Available:** `{present}/{len(availability)}` '
        f'(`{"COMPLETE" if present == len(availability) else "PARTIAL"}`)',
        f'- **Overall Acceptance Gates:** `{"PASS" if gate_eval["all_gates_passed"] else "FAIL"}`',
        '',
        '## Overall Acceptance Gates',
        '',
        '| Gate | Verdict | Details |',
        '|---|---|---|',
    ]
    for gk, gv in gate_eval['gates'].items():
        lines.append(f'| `{gk}` | `{"PASS" if gv else "FAIL"}` | `{gate_eval["details"][gk]}` |')
    lines.extend([
        '',
        '## Deployment Contract Invariants',
        '- `v6_io_signature`: `state=[1,10,114]`, `velocity_valid=[1,10]`, `command=[1,10,3]`, `reference=[1,10,15]`, `pointmap=[1,4,4,54,96]`, `depth_age=[1,4]`, `noise_action=[1,20,29]`, `noise_state=[1,20,204]` -> `plan=[1,4,29]`',
        '- `det_z0=True`, `cfg_mode=off`, `scale=1.0`, `move_prev_weight=0.25`, `phase_lead_steps=0.0`, `lt_fixed` (`last_target=desired`)',
        '- `normalizer_sha256=0d17c96c730212fbfb4ca7a0459d51adb810da87a46666eca94a5a8a3faf19d8`',
        '- `camera_sha256=fb381e39c33ad2e49c3dfbd42a040d7ea69e463d73513be78e0abe7adfcf955e`',
        '',
    ])
    lines.extend(render_smoke_section(smoke, smoke_err))
    lines.extend(render_gate1_section(gate1, gate1_err))
    lines.extend(render_vx_audit_section(vx_audit, vx_err))
    lines.extend(render_odom_section(odom, odom_err))
    lines.extend(render_gate2_clean11_section(g2_clean, g2c_err))
    lines.extend(render_gate2_stress_section(g2_stress, g2s_err))

    return '\n'.join(lines).rstrip() + '\n', availability, gate_eval


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work-dir', type=Path, default=DEFAULT_WORK_DIR, help='Base experiment directory')
    ap.add_argument('--smoke-test', type=Path, default=None, help='Path to logs/smoke_test.json')
    ap.add_argument('--gate1', type=Path, default=None, help='Path to evals/gate1_teacher_stress.json')
    ap.add_argument('--vx-audit', type=Path, default=None, help='Path to datasets/vx_audit.json')
    ap.add_argument('--odom-test', type=Path, default=None, help='Path to odom unit test JSON')
    ap.add_argument('--gate2-clean11', type=Path, default=None, help='Path to evals/gate2_clean11.json')
    ap.add_argument('--gate2-stress', type=Path, default=None, help='Path to evals/gate2_stress.json')
    ap.add_argument('--output', type=Path, default=None, help='Output markdown path (default: <work-dir>/REPORT.md)')
    ap.add_argument('--partial', action='store_true', help='Allow missing JSON inputs and render graceful PENDING placeholders')
    ap.add_argument('--strict', action='store_true', help='Fail with non-zero exit if any input JSON is missing or any gate fails')
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    wd = args.work_dir
    smoke_p = args.smoke_test or (wd / 'logs/smoke_test.json')
    gate1_p = args.gate1 or (wd / 'evals/gate1_teacher_stress.json')
    vx_p = args.vx_audit or (wd / 'datasets/vx_audit.json')
    odom_p = _resolve_odom_path(args.odom_test or (wd / 'logs/odom_unit_test.json'), wd)
    g2c_p = args.gate2_clean11 or (wd / 'evals/gate2_clean11.json')
    g2s_p = args.gate2_stress or (wd / 'evals/gate2_stress.json')
    out_p = args.output or (wd / 'REPORT.md')

    md, availability, gate_eval = generate_markdown(
        smoke_path=smoke_p,
        gate1_path=gate1_p,
        vx_audit_path=vx_p,
        odom_path=odom_p,
        gate2_clean11_path=g2c_p,
        gate2_stress_path=g2s_p,
    )

    if args.strict:
        if not all(availability.values()):
            missing = [k for k, v in availability.items() if not v]
            raise SystemExit(f'Missing required report inputs (--strict): {missing}')
        if not gate_eval['all_gates_passed']:
            raise SystemExit(f"Acceptance gates FAILED (--strict): {gate_eval['failing_gates']}")

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(md)
    print(json.dumps({
        'output': str(out_p),
        'partial_mode': not all(availability.values()),
        'inputs_available': availability,
        'all_gates_passed': gate_eval['all_gates_passed'],
        'gates': gate_eval['gates'],
    }, indent=2))


if __name__ == '__main__':
    main()
