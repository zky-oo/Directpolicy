"""Regular isolated diagnostic evaluator entrypoint with default 25-deg nominal slopes cap.

Loads eval_r6e_diag.py (and transitively eval_r6d_onboard.py / eval_multiskill_dp.py)
read-only in memory without modifying any legacy script on disk. Defaults to
``--slopes-profile cap_25deg`` (tan(25 deg)); explicit ``--slopes-profile legacy_uncapped``
reproduces the legacy uncapped stress terrain. Pass/acceptance thresholds are unchanged.
Regular and legacy artifacts MUST NOT be mixed.
"""

from __future__ import annotations

from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
R6E_SCRIPTS_DIR = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts")
for _p in (str(SCRIPTS_DIR), str(R6E_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_r6e_diag as base_diag  # noqa: E402
from r6e_fix_slopes_cap import (  # noqa: E402
    SLOPES_PROFILE_CHOICES,
    SLOPES_PROFILE_REGULAR,
    resolve_slopes_profile,
    slopes_cap_patch,
    slopes_json_fields,
    terrain_geometry_sha256_from_env,
    verify_slopes_cap_state,
)


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    assert cnt == 1, f"Regular diag patch {label} expected 1 match, got {cnt}"
    return src.replace(old, new, 1)


def build_regular_diag_patched_source() -> str:
    src = base_diag.build_diag_patched_source()

    src = _replace_once(
        src,
        "    ap.add_argument('--foot-mu-left', type=float, default=1.0)\n"
        "    ap.add_argument('--foot-mu-right', type=float, default=1.0)\n",
        "    ap.add_argument('--foot-mu-left', type=float, default=1.0)\n"
        "    ap.add_argument('--foot-mu-right', type=float, default=1.0)\n"
        f"    ap.add_argument('--slopes-profile', choices={SLOPES_PROFILE_CHOICES!r}, default={SLOPES_PROFILE_REGULAR!r})\n"
        "    ap.add_argument('--slopes-max-deg', type=float, default=None)\n",
        "add_slopes_profile_args",
    )

    src = _replace_once(
        src,
        "    assert args.worker, 'eval_r6d_onboard.py must be invoked with --worker'\n",
        "    assert args.worker, 'eval_r6e_diag_regular.py must be invoked with --worker'\n",
        "update_worker_assert_msg",
    )

    src = _replace_once(
        src,
        "    _mu_l = [float(args.foot_mu_left)] * n\n"
        "    _mu_r = [float(args.foot_mu_right)] * n\n"
        "    with precreate_foot_friction_hook(IsaacGym, _mu_l, _mu_r) as _fric_hook_state:\n"
        "        env, _, _ = setup_simulation_environment(cfg, 'cpu')\n",
        "    _slopes_spec = _r6e_resolve_slopes_profile(args.slopes_profile, args.slopes_max_deg)\n"
        "    print(\n"
        "        f\"[SLOPES_CAP] entrypoint=eval_r6e_diag_regular profile={_slopes_spec.profile} \"\n"
        "        f\"max_deg={_slopes_spec.max_angle_deg} max_ratio={_slopes_spec.max_ratio} \"\n"
        "        f\"terrain={args.terrain} do_not_mix_with={_slopes_spec.do_not_mix_with}\",\n"
        "        flush=True,\n"
        "    )\n"
        "    _mu_l = [float(args.foot_mu_left)] * n\n"
        "    _mu_r = [float(args.foot_mu_right)] * n\n"
        "    with precreate_foot_friction_hook(IsaacGym, _mu_l, _mu_r) as _fric_hook_state:\n"
        "        with _r6e_slopes_cap_patch(_slopes_spec) as _slopes_cap_state:\n"
        "            env, _, _ = setup_simulation_environment(cfg, 'cpu')\n"
        "    _r6e_verify_slopes_cap_state(_slopes_cap_state, terrain_name=effective_terrain, is_flat=is_flat)\n"
        "    _terrain_geom_sha256 = _r6e_terrain_geometry_sha256(env)\n",
        "wrap_terrain_creation",
    )

    src = _replace_once(
        src,
        "            cli_args=list(sys.argv),\n",
        "            cli_args=list(sys.argv),\n"
        "            terrain_geometry_sha256=_terrain_geom_sha256,\n"
        "            **_r6e_slopes_json_fields(_slopes_cap_state),\n",
        "enrich_result_json",
    )

    return src


def main() -> None:
    patched = build_regular_diag_patched_source()
    ns = {
        "__name__": "__main__",
        "__file__": str(base_diag.base_ev.ORIG_EVAL),
        "_r6e_flat_breakdown": base_diag.compute_flat_segment_breakdown,
        "_r6e_install_tm_recorder": base_diag.install_single_pass_termination_recorder,
        "_r6e_resolve_slopes_profile": resolve_slopes_profile,
        "_r6e_slopes_cap_patch": slopes_cap_patch,
        "_r6e_verify_slopes_cap_state": verify_slopes_cap_state,
        "_r6e_slopes_json_fields": slopes_json_fields,
        "_r6e_terrain_geometry_sha256": terrain_geometry_sha256_from_env,
    }
    exec(compile(patched, f"{base_diag.base_ev.ORIG_EVAL} [r6e_diag_regular_cap25]", "exec"), ns)


if __name__ == "__main__":
    main()
