"""Pre-create foot-friction + 500 Hz onboard_r2 closed-loop evaluator for R6D / R6C-R1.

Loads eval_multiskill_dp.py read-only in memory without modifying any legacy file:
  - Uses onboard_r2.install_onboard_eval_delay() (500 Hz, 2 ms slew 0.030/0.014, project_pd_target)
  - Uses r6d_friction.precreate_foot_friction_hook(IsaacGym, mu_left, mu_right) BEFORE create_envs
  - Removes legacy post-create set_actor_rigid_shape_properties() loop
  - Explicitly passes static_friction/dynamic_friction (static >= dynamic > 0) for BOTH flat & trimesh
  - Verifies BOTH post-create and post-reset friction readbacks and saves friction_audit.json
  - Records exact actual_ckpt_sha256, delay_ticks, actual_delay_ms, and CLI args in result.json
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

for _p in (
    "/data/g1_stairs_work/r6_allterrain_20261219/r6d/scripts",
    "/data/g1_stairs_work/il_r2_20261215/scripts",
    "/data/g1_stairs_work/multiskill_20261206/scripts",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ORIG_EVAL = Path("/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    assert cnt == 1, f"Patch {label} expected 1 match, got {cnt}"
    return src.replace(old, new, 1)


def build_patched_source() -> str:
    src = ORIG_EVAL.read_text()

    # 1. Switch delay harness to exact onboard_r2.py (500 Hz / 2 ms slew 0.030/0.014 + project_pd_target)
    src = _replace_once(
        src,
        "    install_eval_delay()\n",
        "    from onboard_r2 import install_onboard_eval_delay\n"
        "    from r6d_friction import precreate_foot_friction_hook, verify_precreate_and_postreset\n"
        "    install_onboard_eval_delay()\n"
        "    assert float(args.static) + 1e-9 >= float(args.dynamic) > 0.0, (args.static, args.dynamic)\n",
        "onboard_hook_and_fric_assert",
    )

    # 2. Explicitly pass static_friction/dynamic_friction on BOTH flat and trimesh terrains
    src = _replace_once(
        src,
        "        new_tt = replace(tt, mesh_type=MeshType.PLANE, curriculum=False, terrain_config={}, max_init_terrain_level=0)\n",
        "        new_tt = replace(tt, mesh_type=MeshType.PLANE, curriculum=False, terrain_config={}, max_init_terrain_level=0, static_friction=float(args.static), dynamic_friction=float(args.dynamic))\n",
        "flat_friction_cfg",
    )
    src = _replace_once(
        src,
        "        overrides = dict(num_rows=10, num_cols=num_cols, terrain_config={effective_terrain: 1.0})\n",
        "        overrides = dict(num_rows=10, num_cols=num_cols, terrain_config={effective_terrain: 1.0}, static_friction=float(args.static), dynamic_friction=float(args.dynamic))\n",
        "trimesh_friction_cfg",
    )

    # 3. Inject pre-create foot-only L/R friction hook BEFORE setup_simulation_environment
    src = _replace_once(
        src,
        "    env, _, _ = setup_simulation_environment(cfg, 'cpu')\n",
        "    _mu_l = [float(args.foot_mu_left)] * n\n"
        "    _mu_r = [float(args.foot_mu_right)] * n\n"
        "    with precreate_foot_friction_hook(IsaacGym, _mu_l, _mu_r) as _fric_hook_state:\n"
        "        env, _, _ = setup_simulation_environment(cfg, 'cpu')\n",
        "precreate_hook_wrap",
    )

    # 4. Remove legacy post-create actor friction overwrite loop; verify post-create BEFORE reset_all
    src = _replace_once(
        src,
        "    for eptr, actor in zip(sim.envs, sim.robot_handles):\n"
        "        props = sim.gym.get_actor_rigid_shape_properties(eptr, actor)\n"
        "        for prop in props:\n"
        "            prop.friction = float(args.static)\n"
        "        sim.gym.set_actor_rigid_shape_properties(eptr, actor, props)\n",
        "    _post_create_fric = verify_precreate_and_postreset(\n"
        "        sim, _fric_hook_state, env=env, ground_static=float(args.static), ground_dynamic=float(args.dynamic)\n"
        "    )\n",
        "remove_legacy_postcreate_and_verify",
    )

    # 5. Verify post-reset friction readback matches post-create bit-identically and save friction_audit.json
    src = _replace_once(
        src,
        "    env.reset_all()\n",
        "    env.reset_all()\n"
        "    _post_reset_fric = verify_precreate_and_postreset(\n"
        "        sim, _fric_hook_state, env=env, ground_static=float(args.static), ground_dynamic=float(args.dynamic)\n"
        "    )\n"
        "    assert _post_reset_fric['readback']['left_readback'] == _post_create_fric['readback']['left_readback']\n"
        "    assert _post_reset_fric['readback']['right_readback'] == _post_create_fric['readback']['right_readback']\n"
        "    assert _post_reset_fric['readback']['non_foot_max_diff'] == 0.0\n",
        "verify_post_reset_fric",
    )

    # 6. Enrich result.json and write friction_audit.json
    src = _replace_once(
        src,
        "            terrain=args.terrain,\n"
        "            delay_ms=args.delay_substeps * 5,\n",
        "            terrain=args.terrain,\n"
        "            seed=int(args.seed),\n"
        "            delay_substeps=int(args.delay_substeps),\n"
        "            delay_ticks=int(delay_ticks),\n"
        "            delay_ms=int(delay_ticks * 2),\n"
        "            onboard_harness=True,\n"
        "            cfg_mode=str(args.cfg_mode),\n"
        "            cfg_scale=float(1.0 if args.cfg_mode == 'off' else args.cfg_scale),\n"
        "            noisy_depth=bool(args.noisy_depth),\n"
        "            checkpoint=str(args.checkpoint.resolve()),\n"
        "            actual_ckpt_sha256=_r6d_sha256_file(args.checkpoint.resolve()),\n"
        "            friction_injection_mode=_post_reset_fric['friction_injection_mode'],\n"
        "            ground_static_readback=float(_post_reset_fric['readback']['terrain_static_friction']),\n"
        "            ground_dynamic_readback=float(_post_reset_fric['readback']['terrain_dynamic_friction']),\n"
        "            foot_mu_left_req=float(args.foot_mu_left),\n"
        "            foot_mu_right_req=float(args.foot_mu_right),\n"
        "            foot_mu_left_readback_eq_precreate=bool(_post_reset_fric['readback']['left_readback'] == _post_create_fric['precreate_left']),\n"
        "            foot_mu_right_readback_eq_precreate=bool(_post_reset_fric['readback']['right_readback'] == _post_create_fric['precreate_right']),\n"
        "            non_foot_max_diff=float(_post_reset_fric['readback']['non_foot_max_diff']),\n"
        "            cli_args=list(sys.argv),\n",
        "enrich_result_dict",
    )

    src = _replace_once(
        src,
        "        return out\n",
        "        _fa = dict(\n"
        "            friction_injection_mode=_post_reset_fric['friction_injection_mode'],\n"
        "            link_physics_isaacgym=_post_reset_fric['link_physics_isaacgym'],\n"
        "            randomize_friction_active=_post_reset_fric['randomize_friction_active'],\n"
        "            requested_ground_static=float(args.static),\n"
        "            requested_ground_dynamic=float(args.dynamic),\n"
        "            terrain_static_friction=float(_post_reset_fric['readback']['terrain_static_friction']),\n"
        "            terrain_dynamic_friction=float(_post_reset_fric['readback']['terrain_dynamic_friction']),\n"
        "            precreate_left=_post_create_fric['precreate_left'],\n"
        "            post_reset_left=_post_reset_fric['readback']['left_readback'],\n"
        "            precreate_right=_post_create_fric['precreate_right'],\n"
        "            post_reset_right=_post_reset_fric['readback']['right_readback'],\n"
        "            non_foot_max_diff=float(_post_reset_fric['readback']['non_foot_max_diff']),\n"
        "        )\n"
        "        (args.output / 'friction_audit.json').write_text(json.dumps(_fa, indent=2) + '\\n')\n"
        "        return out\n",
        "write_friction_audit",
    )

    # 7. Add --foot-mu-left and --foot-mu-right CLI flags
    src = _replace_once(
        src,
        "    ap.add_argument('--dynamic', type=float, default=1.0)\n",
        "    ap.add_argument('--dynamic', type=float, default=1.0)\n"
        "    ap.add_argument('--foot-mu-left', type=float, default=1.0)\n"
        "    ap.add_argument('--foot-mu-right', type=float, default=1.0)\n",
        "add_foot_mu_args",
    )

    # 8. Assert worker-only mode (no recursive spawn of unpatched ORIG_EVAL)
    src = _replace_once(
        src,
        "    if args.worker:\n",
        "    assert args.worker, 'eval_r6d_onboard.py must be invoked with --worker'\n"
        "    if args.worker:\n",
        "assert_worker_only",
    )

    # Inject helper function symbol
    src = src.replace(
        "def npcopy(v):\n",
        "def _r6d_sha256_file(path):\n"
        "    import hashlib\n"
        "    h = hashlib.sha256()\n"
        "    with open(path, 'rb') as _f:\n"
        "        for _c in iter(lambda: _f.read(1 << 20), b''):\n"
        "            h.update(_c)\n"
        "    return h.hexdigest()\n\n\n"
        "def npcopy(v):\n",
        1,
    )
    return src


def main() -> None:
    patched = build_patched_source()
    ns = {"__name__": "__main__", "__file__": str(ORIG_EVAL)}
    exec(compile(patched, f"{ORIG_EVAL} [r6d_onboard_patched]", "exec"), ns)


if __name__ == "__main__":
    main()
