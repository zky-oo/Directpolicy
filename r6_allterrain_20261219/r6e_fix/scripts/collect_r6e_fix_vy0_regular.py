"""Regular isolated collector entrypoint with default 25-deg nominal slopes cap.

Loads collect_r6e_fix_vy0.py read-only in memory without modifying the legacy
script on disk. Defaults to ``--slopes-profile cap_25deg`` (tan(25 deg));
explicit ``--slopes-profile legacy_uncapped`` reproduces the legacy uncapped
stress terrain. Regular and legacy artifacts MUST NOT be mixed.
"""

from __future__ import annotations

from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from r6e_fix_slopes_cap import (  # noqa: E402
    SLOPES_PROFILE_CHOICES,
    SLOPES_PROFILE_REGULAR,
    resolve_slopes_profile,
    slopes_cap_patch,
    slopes_h5_attrs,
    slopes_json_fields,
    verify_slopes_cap_state,
)

ORIG_COLLECT = SCRIPTS_DIR / "collect_r6e_fix_vy0.py"


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    assert cnt == 1, f"Regular collect patch {label} expected 1 match, got {cnt}"
    return src.replace(old, new, 1)


def build_regular_collect_patched_source() -> str:
    src = ORIG_COLLECT.read_text()

    src = _replace_once(
        src,
        '    ap.add_argument("--diag-json", type=Path, default=None)\n'
        "    args = ap.parse_args()\n",
        '    ap.add_argument("--diag-json", type=Path, default=None)\n'
        f'    ap.add_argument("--slopes-profile", choices={SLOPES_PROFILE_CHOICES!r}, default={SLOPES_PROFILE_REGULAR!r})\n'
        '    ap.add_argument("--slopes-max-deg", type=float, default=None)\n'
        "    args = ap.parse_args()\n"
        "    _slopes_spec = _r6e_resolve_slopes_profile(args.slopes_profile, args.slopes_max_deg)\n"
        "    print(\n"
        '        f"[SLOPES_CAP] entrypoint=collect_r6e_fix_vy0_regular profile={_slopes_spec.profile} "\n'
        '        f"max_deg={_slopes_spec.max_angle_deg} max_ratio={_slopes_spec.max_ratio} "\n'
        '        f"terrain={args.terrain} do_not_mix_with={_slopes_spec.do_not_mix_with}",\n'
        "        flush=True,\n"
        "    )\n",
        "add_slopes_profile_args",
    )

    src = _replace_once(
        src,
        '    # Pre-create GPU PhysX foot-only L/R friction injection BEFORE create_envs()\n'
        '    with precreate_foot_friction_hook(IsaacGym, dr["mu_left"], dr["mu_right"]) as hook_state:\n'
        '        env, _, _ = setup_simulation_environment(cfg, "cpu")\n',
        '    # Pre-create GPU PhysX foot-only L/R friction injection BEFORE create_envs()\n'
        '    with precreate_foot_friction_hook(IsaacGym, dr["mu_left"], dr["mu_right"]) as hook_state:\n'
        "        with _r6e_slopes_cap_patch(_slopes_spec) as _slopes_cap_state:\n"
        '            env, _, _ = setup_simulation_environment(cfg, "cpu")\n'
        "    _r6e_verify_slopes_cap_state(_slopes_cap_state, terrain_name=args.terrain, is_flat=is_flat)\n",
        "wrap_terrain_creation",
    )

    src = _replace_once(
        src,
        "                reason_names=json.dumps(DEPTH_REASON_NAMES),\n",
        "                reason_names=json.dumps(DEPTH_REASON_NAMES),\n"
        "                **_r6e_slopes_h5_attrs(_slopes_cap_state),\n",
        "enrich_h5_attrs",
    )

    src = _replace_once(
        src,
        '            "elapsed_s": round(time.time() - started, 2),\n',
        '            **_r6e_slopes_json_fields(_slopes_cap_state),\n'
        '            "elapsed_s": round(time.time() - started, 2),\n',
        "enrich_summary_json",
    )

    src = _replace_once(
        src,
        '            "max_slew_proj_err", "total_bytes", "elapsed_s", "skipped_reasons",\n',
        '            "max_slew_proj_err", "total_bytes", "elapsed_s", "skipped_reasons",\n'
        '            "slopes_profile", "slopes_cap_active", "slopes_max_angle_deg",\n'
        '            "slopes_cap_blocks_seen", "slopes_cap_blocks_clamped",\n'
        '            "slopes_cap_max_applied_ratio", "slopes_do_not_mix_with",\n',
        "enrich_summary_stdout",
    )

    return src


def main() -> None:
    patched = build_regular_collect_patched_source()
    ns = {
        "__name__": "__main__",
        "__file__": str(ORIG_COLLECT),
        "_r6e_resolve_slopes_profile": resolve_slopes_profile,
        "_r6e_slopes_cap_patch": slopes_cap_patch,
        "_r6e_verify_slopes_cap_state": verify_slopes_cap_state,
        "_r6e_slopes_h5_attrs": slopes_h5_attrs,
        "_r6e_slopes_json_fields": slopes_json_fields,
    }
    exec(compile(patched, f"{ORIG_COLLECT} [r6e_fix_regular_cap25]", "exec"), ns)


if __name__ == "__main__":
    main()
