"""Controlled 500 Hz GPU PhysX friction physics verification for r6d.

Modes:
  --mode unit      : Test 0 (fail-closed negative tests + pre-create hook tests)
  --mode g1        : Test A (real G1 4-env holosoma precreate vs post-reset readback)
  --mode gpu_foot  : Test B (GPU PhysX + trimesh 500 Hz G1 URDF L/R 4-sphere soles:
                     post-create-only negative control vs pre-create asset injection)
  --mode merge     : Combine unit + g1 + gpu_foot into friction_physics_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np

R6D_SCRIPTS = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/scripts")
for _p in (
    str(R6D_SCRIPTS),
    "/data/g1_stairs_work/multiskill_20261206/scripts",
    "/data/g1_stairs_work/g1_waist_d455_20261201",
    "/data/g1_stairs_work/ref_runtime/reference/teacher_screening",
    "/data/g1_stairs_work/ref_runtime/reference/teacher_recording_v2",
    "/data/g1_stairs_work/ref_runtime",
    "/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OUT_DIR = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/friction_verify")
TEACHER_DIR = Path("/data/g1_stairs_work/multiskill_20261206/teachers/accepted")
REPO = Path("/data/g1_stairs_work/ref_runtime")
URDF_PATH = REPO / "thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf"


def run_unit_tests(out_path: Path) -> None:
    from r6d_friction import (
        apply_and_verify_foot_friction,
        precreate_foot_friction_hook,
        readback_actor_frictions,
        verify_precreate_and_postreset,
    )

    class FakeGym:
        def __init__(self, shape_frictions: list[float]):
            self._frics = [SimpleNamespace(friction=float(v)) for v in shape_frictions]

        def get_actor_rigid_shape_properties(self, env_ptr, actor):
            return self._frics

        def get_asset_rigid_body_shape_indices(self, asset):
            return [
                SimpleNamespace(start=0, count=1),
                SimpleNamespace(start=1, count=1),
                SimpleNamespace(start=2, count=2),
            ]

        def get_asset_rigid_shape_count(self, asset):
            return len(self._frics)

    class FakeTerrainMgr:
        def __init__(self, static_f: float, dynamic_f: float, restitution: float = 0.0, raise_exc: Exception | None = None):
            self._state = SimpleNamespace(
                static_friction=static_f,
                dynamic_friction=dynamic_f,
                restitution=restitution,
            )
            self._raise_exc = raise_exc

        def get_state(self, name: str):
            if self._raise_exc is not None:
                raise self._raise_exc
            return self._state

    foot_info = {
        "left_shape_indices": [0],
        "right_shape_indices": [1],
        "non_foot_shape_indices": [2, 3],
        "total_shapes_per_actor": 4,
    }
    base = [np.asarray([1.0, 1.0, 0.5, 0.5], dtype=np.float32)]

    def make_sim(shapes, tm):
        return SimpleNamespace(envs=[0], robot_handles=[0], gym=FakeGym(shapes), terrain_manager=tm)

    cases = []

    def expect_pass(name, fn):
        res = fn()
        cases.append({"case": name, "expected": "pass", "ok": True, "detail": res if isinstance(res, dict) and "ok" in res else "passed"})

    def expect_raise(name, fn, substr: str = ""):
        try:
            fn()
        except Exception as exc:
            msg = str(exc)
            ok = (substr in msg) if substr else True
            cases.append({"case": name, "expected": "raise", "ok": ok, "exc_type": type(exc).__name__, "msg": msg})
            if not ok:
                raise AssertionError(f"Case {name} raised unexpected msg: {msg!r}, expected substr {substr!r}")
        else:
            cases.append({"case": name, "expected": "raise", "ok": False, "msg": "DID_NOT_RAISE"})
            raise AssertionError(f"Case {name} did NOT raise!")

    expect_pass(
        "valid_match",
        lambda: readback_actor_frictions(
            make_sim([0.75, 0.90, 0.5, 0.5], FakeTerrainMgr(0.75, 0.65)),
            foot_info=foot_info, baseline_frictions=base,
            expected_left=[0.75], expected_right=[0.90],
            ground_static=0.75, ground_dynamic=0.65,
        ),
    )
    expect_raise(
        "ground_static_mismatch_075_vs_070",
        lambda: readback_actor_frictions(
            make_sim([0.75, 0.90, 0.5, 0.5], FakeTerrainMgr(0.70, 0.65)),
            foot_info=foot_info, baseline_frictions=base,
            expected_left=[0.75], expected_right=[0.90],
            ground_static=0.75, ground_dynamic=0.65,
        ),
        "mismatch",
    )
    expect_raise(
        "terrain_inverted_050_065",
        lambda: readback_actor_frictions(
            make_sim([0.75, 0.90, 0.5, 0.5], FakeTerrainMgr(0.50, 0.65)),
            foot_info=foot_info, baseline_frictions=base,
            expected_left=[0.75], expected_right=[0.90],
        ),
        "static_friction < dynamic_friction",
    )
    expect_raise(
        "left_foot_nan",
        lambda: readback_actor_frictions(
            make_sim([float("nan"), 0.90, 0.5, 0.5], FakeTerrainMgr(0.75, 0.65)),
            foot_info=foot_info, baseline_frictions=base,
            expected_left=[0.75], expected_right=[0.90],
            ground_static=0.75, ground_dynamic=0.65,
        ),
        "non-finite",
    )
    expect_raise(
        "left_foot_inf",
        lambda: readback_actor_frictions(
            make_sim([float("inf"), 0.90, 0.5, 0.5], FakeTerrainMgr(0.75, 0.65)),
            foot_info=foot_info, baseline_frictions=base,
            expected_left=[0.75], expected_right=[0.90],
            ground_static=0.75, ground_dynamic=0.65,
        ),
        "non-finite",
    )
    expect_raise(
        "right_foot_zero",
        lambda: readback_actor_frictions(
            make_sim([0.75, 0.0, 0.5, 0.5], FakeTerrainMgr(0.75, 0.65)),
            foot_info=foot_info, baseline_frictions=base,
            expected_left=[0.75], expected_right=[0.90],
            ground_static=0.75, ground_dynamic=0.65,
        ),
        "non-positive",
    )
    expect_raise(
        "non_foot_nan",
        lambda: readback_actor_frictions(
            make_sim([0.75, 0.90, float("nan"), 0.5], FakeTerrainMgr(0.75, 0.65)),
            foot_info=foot_info, baseline_frictions=base,
            expected_left=[0.75], expected_right=[0.90],
            ground_static=0.75, ground_dynamic=0.65,
        ),
        "non-finite",
    )
    expect_raise(
        "non_foot_modified",
        lambda: readback_actor_frictions(
            make_sim([0.75, 0.90, 0.51, 0.5], FakeTerrainMgr(0.75, 0.65)),
            foot_info=foot_info, baseline_frictions=base,
            expected_left=[0.75], expected_right=[0.90],
            ground_static=0.75, ground_dynamic=0.65,
        ),
        "Non-foot shape friction modified",
    )
    expect_raise(
        "terrain_manager_exc_propagated",
        lambda: readback_actor_frictions(
            make_sim([0.75, 0.90, 0.5, 0.5], FakeTerrainMgr(0.75, 0.65, raise_exc=KeyError("locomotion_terrain"))),
            foot_info=foot_info, baseline_frictions=base,
            expected_left=[0.75], expected_right=[0.90],
            ground_static=0.75, ground_dynamic=0.65,
        ),
        "locomotion_terrain",
    )
    expect_raise(
        "terrain_nan",
        lambda: readback_actor_frictions(
            make_sim([0.75, 0.90, 0.5, 0.5], FakeTerrainMgr(float("nan"), 0.65)),
            foot_info=foot_info, baseline_frictions=base,
            expected_left=[0.75], expected_right=[0.90],
            ground_static=0.75, ground_dynamic=0.65,
        ),
        "Non-finite actual terrain",
    )
    expect_raise(
        "forbidden_postcreate_apply",
        lambda: apply_and_verify_foot_friction(None, [0.5], [0.5], base),
        "forbidden on GPU PhysX",
    )

    # Pre-create hook restoration & fail-closed checks
    class FakeSimCls:
        def _process_rigid_shape_props(self, props, env_id):
            return props

    def _test_precreate_restore():
        inst = FakeSimCls()
        inst.gym = FakeGym([1.0, 1.0, 0.5, 0.5])
        inst.robot_asset = object()
        inst.body_names = ["left_ankle_roll_link", "right_ankle_roll_link", "torso_link"]
        inst.robot_config = SimpleNamespace(asset=SimpleNamespace(link_physics=SimpleNamespace(isaacgym=None)))
        shared_props = [SimpleNamespace(friction=v) for v in (1.0, 1.0, 0.5, 0.5)]
        with precreate_foot_friction_hook(FakeSimCls, [0.45, 0.95], [1.10, 0.55]) as st:
            out0 = inst._process_rigid_shape_props(shared_props, 0)
            assert np.allclose([p.friction for p in out0], [0.45, 1.10, 0.5, 0.5], atol=1e-6)
            # Simulate non-foot corruption before env 1 -> hook must restore baseline 0.5!
            shared_props[2].friction = 9.99
            out1 = inst._process_rigid_shape_props(shared_props, 1)
            assert np.allclose([p.friction for p in out1], [0.95, 0.55, 0.5, 0.5], atol=1e-6)
            assert len(st["precreate_records"]) == 2
        return {"ok": True}

    expect_pass("precreate_hook_restores_non_foot_and_isolates_envs", _test_precreate_restore)

    def _test_precreate_rejects_link_physics():
        inst = FakeSimCls()
        inst.gym = FakeGym([1.0, 1.0, 0.5, 0.5])
        inst.robot_asset = object()
        inst.body_names = ["left_ankle_roll_link", "right_ankle_roll_link", "torso_link"]
        inst.robot_config = SimpleNamespace(asset=SimpleNamespace(link_physics=SimpleNamespace(isaacgym={"friction": 0.9})))
        shared_props = [SimpleNamespace(friction=v) for v in (1.0, 1.0, 0.5, 0.5)]
        with precreate_foot_friction_hook(FakeSimCls, [0.45], [1.10]):
            inst._process_rigid_shape_props(shared_props, 0)

    expect_raise("precreate_rejects_link_physics_override", _test_precreate_rejects_link_physics, "link_physics.isaacgym")

    def _test_missing_precreate_records():
        sim = SimpleNamespace(envs=[0, 1], robot_handles=[0, 1], gym=FakeGym([0.45, 1.10, 0.5, 0.5]), terrain_manager=FakeTerrainMgr(0.85, 0.70))
        st = {"injection_mode": "precreate_asset_rigid_shape_properties", "precreate_records": {0: {}}, "baseline_asset_frictions": np.ones(4), "asset_foot_info": foot_info}
        verify_precreate_and_postreset(sim, st, ground_static=0.85, ground_dynamic=0.70)

    expect_raise("verify_rejects_missing_precreate_records", _test_missing_precreate_records, "Missing precreate_records")

    payload = {
        "test": "0_r6d_friction_fail_closed_and_precreate_unit_tests",
        "passed": all(c["ok"] for c in cases),
        "cases_total": len(cases),
        "cases_passed": sum(1 for c in cases if c["ok"]),
        "cases": cases,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "test": payload["test"],
        "passed": payload["passed"],
        "cases_passed": f"{payload['cases_passed']}/{payload['cases_total']}",
    }))
    if not payload["passed"]:
        raise SystemExit(1)


def run_g1_test(out_path: Path) -> None:
    from dataclasses import replace
    import screen_teachers as core  # IsaacGym before torch
    import torch
    from wave2_presets import install_wave2_terrains
    from r6d_friction import (
        precreate_foot_friction_hook,
        verify_precreate_and_postreset,
    )

    install_wave2_terrains()
    ckpt = torch.load(TEACHER_DIR / "stairs_down.pt", map_location="cpu", weights_only=True)
    ns = argparse.Namespace(
        repo=REPO,
        terrain="stairs_down",
        num_envs=4,
        seed=61220001,
        seconds=1.0,
        vx=0.45,
        friction_static=0.85,
        friction_dynamic=0.70,
    )
    cfg = core.configure(ckpt, ns)
    tt = cfg.terrain.terrain_term
    cfg = replace(
        cfg,
        simulator=replace(
            cfg.simulator,
            config=replace(
                cfg.simulator.config,
                sim=replace(cfg.simulator.config.sim, fps=500, control_decimation=10),
            ),
        ),
        terrain=replace(
            cfg.terrain,
            terrain_term=replace(tt, num_rows=10, num_cols=1, terrain_config={"stairs_down": 1.0}),
        ),
    )

    mu_l = np.asarray([0.45, 0.70, 0.95, 1.15], dtype=np.float32)
    mu_r = np.asarray([1.15, 0.90, 0.65, 0.45], dtype=np.float32)

    from holosoma.utils.sim_utils import setup_simulation_environment, setup_simulator_imports
    setup_simulator_imports(cfg)
    from holosoma.simulator.isaacgym.isaacgym import IsaacGym

    parse_orig = IsaacGym._parse_sim_params
    setup_orig = IsaacGym.setup

    def parse_fn(this):
        sp = parse_orig(this)
        sp.use_gpu_pipeline = False
        sp.physx.use_gpu = True
        return sp

    def setup_fn(this):
        this.sim_device = "cuda:0"
        setup_orig(this)
        this.sim_device = "cpu"

    IsaacGym._parse_sim_params = parse_fn
    IsaacGym.setup = setup_fn

    with precreate_foot_friction_hook(IsaacGym, mu_l, mu_r) as hook_state:
        env, _, _ = setup_simulation_environment(cfg, "cpu")

    sim = env.simulator
    post_create = verify_precreate_and_postreset(
        sim, hook_state, env=env, ground_static=0.85, ground_dynamic=0.70,
    )

    env.reset_all()
    post_reset = verify_precreate_and_postreset(
        sim, hook_state, env=env, ground_static=0.85, ground_dynamic=0.70,
    )

    sp = sim.sim_params
    physx_info = {
        "dt": float(sp.dt),
        "substeps": int(sp.substeps),
        "use_gpu": bool(sp.physx.use_gpu),
        "use_gpu_pipeline": bool(sp.use_gpu_pipeline),
        "solver_type": int(sp.physx.solver_type),
        "num_position_iterations": int(sp.physx.num_position_iterations),
        "num_velocity_iterations": int(sp.physx.num_velocity_iterations),
        "contact_offset": float(sp.physx.contact_offset),
        "rest_offset": float(sp.physx.rest_offset),
        "bounce_threshold_velocity": float(sp.physx.bounce_threshold_velocity),
        "max_depenetration_velocity": float(sp.physx.max_depenetration_velocity),
    }

    pc_rb = post_create["readback"]
    pr_rb = post_reset["readback"]
    reset_match = (
        pc_rb["left_readback"] == pr_rb["left_readback"]
        and pc_rb["right_readback"] == pr_rb["right_readback"]
        and pr_rb["non_foot_max_diff"] == 0.0
    )
    payload = {
        "test": "A_g1_precreate_vs_postreset_readback",
        "passed": bool(
            reset_match
            and pc_rb["non_foot_max_diff"] == 0.0
            and pr_rb["left_max_err"] <= 1e-6
            and pr_rb["right_max_err"] <= 1e-6
            and pr_rb["terrain_static_err"] <= 1e-6
            and pr_rb["terrain_dynamic_err"] <= 1e-6
            and post_create["link_physics_isaacgym"] is None
            and post_create["randomize_friction_active"] is False
            and abs(physx_info["dt"] - 0.002) < 1e-7
            and physx_info["use_gpu"] is True
        ),
        "sim_dt": float(env.sim_dt),
        "control_dt": float(env.dt),
        "physx_params": physx_info,
        "friction_injection_mode": post_create["friction_injection_mode"],
        "link_physics_isaacgym": post_create["link_physics_isaacgym"],
        "randomize_friction_active": post_create["randomize_friction_active"],
        "baseline_unique_frictions": post_create["baseline_unique_frictions"],
        "baseline_foot_left": post_create["baseline_foot_left"],
        "baseline_foot_right": post_create["baseline_foot_right"],
        "precreate_records": post_create["precreate_records"],
        "post_create_readback": pc_rb,
        "post_reset_readback": pr_rb,
        "reset_all_preserved_precreate_friction": bool(reset_match),
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "test": payload["test"],
        "passed": payload["passed"],
        "mode": payload["friction_injection_mode"],
        "use_gpu": physx_info["use_gpu"],
        "link_physics_isaacgym": payload["link_physics_isaacgym"],
        "randomize_friction_active": payload["randomize_friction_active"],
        "left_shape_indices": pr_rb["left_shape_indices"],
        "right_shape_indices": pr_rb["right_shape_indices"],
        "non_foot_max_diff_post_reset": pr_rb["non_foot_max_diff"],
        "precreate_left": post_create["precreate_left"],
        "post_reset_left": pr_rb["left_readback"],
        "precreate_right": post_create["precreate_right"],
        "post_reset_right": pr_rb["right_readback"],
        "terrain_static": pr_rb["terrain_static_friction"],
        "terrain_dynamic": pr_rb["terrain_dynamic_friction"],
    }))


def _run_gpu_sole_experiment(precreate_inject: bool) -> list[dict]:
    """Run actual G1 URDF left/right 4-sphere soles on GPU PhysX + trimesh at 500 Hz."""
    from isaacgym import gymapi as G, gymtorch
    import torch

    xml = ET.parse(URDF_PATH).getroot()
    gym = G.acquire_gym()
    p = G.SimParams()
    p.up_axis = G.UP_AXIS_Z
    p.dt = 0.002
    p.gravity = G.Vec3(0.0, 0.0, -9.81)
    p.physx.use_gpu = True
    p.use_gpu_pipeline = True
    p.physx.solver_type = 1
    p.physx.num_position_iterations = 4
    p.physx.num_velocity_iterations = 1
    p.physx.contact_offset = 0.01
    p.physx.rest_offset = 0.0
    sim = gym.create_sim(0, -1, G.SIM_PHYSX, p)
    if sim is None:
        raise RuntimeError("Failed to create GPU PhysX sole sim")

    sets = [(0.60, 0.48), (0.98, 0.85)]
    for k, (st, dy) in enumerate(sets):
        mesh = G.TriangleMeshParams()
        mesh.static_friction = st
        mesh.dynamic_friction = dy
        mesh.nb_vertices = 4
        mesh.nb_triangles = 2
        verts = np.array([[-2, 4 * k - 1, 0], [17, 4 * k - 1, 0], [17, 4 * k + 1, 0], [-2, 4 * k + 1, 0]], np.float32)
        gym.add_triangle_mesh(sim, verts.ravel(), np.array([0, 1, 2, 0, 2, 3], np.uint32), mesh)

    actors = []
    info = []
    tmp_root = Path("/data/g1_stairs_work/tmp")
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="r6d_foot_", dir=str(tmp_root)) as tmp:
        for side in ("left", "right"):
            link = xml.find(f"link[@name='{side}_ankle_roll_link']")
            assert len(link.findall("collision")) == 4
            vis = link.find("visual")
            if vis is not None:
                link.remove(vis)
            doc = ET.Element("robot", name=f"sole_{side}")
            doc.append(link)
            ET.ElementTree(doc).write(f"{tmp}/{side}.urdf")
            opt = G.AssetOptions()
            opt.angular_damping = 0.0
            opt.linear_damping = 0.0
            asset = gym.load_asset(sim, tmp, f"{side}.urdf", opt)
            assert gym.get_asset_rigid_shape_count(asset) == 4
            for k, (st, dy) in enumerate(sets):
                for f in (0.45, 0.75, 1.10):
                    env = gym.create_env(sim, G.Vec3(0, 0, 0), G.Vec3(0, 0, 0), 1)
                    pose = G.Transform()
                    pose.p = G.Vec3(len(info) * 1.2, k * 4, 0.036)
                    if precreate_inject:
                        ap = gym.get_asset_rigid_shape_properties(asset)
                        for shape in ap:
                            shape.friction = float(f)
                        gym.set_asset_rigid_shape_properties(asset, ap)
                    actor = gym.create_actor(env, asset, pose, "sole", len(info), 0)
                    actors.append((env, actor))
                    info.append((side, st, dy, f))

    masses = []
    for (env, actor), (_, _, _, f) in zip(actors, info):
        if not precreate_inject:
            shapes = gym.get_actor_rigid_shape_properties(env, actor)
            for shape in shapes:
                shape.friction = float(f)
            gym.set_actor_rigid_shape_properties(env, actor, shapes)
        rb = gym.get_actor_rigid_shape_properties(env, actor)
        assert all(abs(shape.friction - f) < 1e-5 for shape in rb)
        masses.append(gym.get_actor_rigid_body_properties(env, actor)[0].mass)

    gym.prepare_sim(sim)
    root = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
    assert root.is_cuda

    def advance():
        gym.simulate(sim)
        gym.fetch_results(sim, True)
        gym.refresh_actor_root_state_tensor(sim)

    for _ in range(100):
        advance()
    at_rest = root.clone()
    assert float(torch.max(torch.abs(root[:, 2] - 0.035))) < 0.006

    force = torch.zeros((len(info), 3), device=root.device)
    wt = torch.tensor(masses, device=root.device) * 9.81
    onset = torch.zeros_like(wt)
    for j in range(1, 651):
        force[:, 0] = wt * (j * 0.002)
        gym.apply_rigid_body_force_tensors(sim, gymtorch.unwrap_tensor(force), None, G.ENV_SPACE)
        advance()
        mask = (root[:, 0] - at_rest[:, 0] > 0.002) & (root[:, 7] > 0.01) & (onset == 0)
        onset[mask] = j * 0.002

    saved = at_rest.clone()
    saved[:, 7] = 1.5
    gym.set_actor_root_state_tensor(sim, gymtorch.unwrap_tensor(saved))
    traj = []
    for _ in range(160):
        advance()
        traj.append(root[:, 7].clone())
    v = torch.stack(traj).cpu().numpy()
    acc = -np.diff(v, axis=0) / (0.002 * 9.81)
    dyn = np.nanmedian(np.where((v[1:] > 0.25) & (v[1:] < 1.25), acc, np.nan), axis=0)
    gym.destroy_sim(sim)

    rows = []
    for (side, st, dy, f), x, y in zip(info, onset.cpu().tolist(), dyn.tolist()):
        rows.append({
            "side": side,
            "ground_static": float(st),
            "ground_dynamic": float(dy),
            "foot_friction": float(f),
            "readback_matches": True,
            "slip_onset_mu": round(float(x), 4),
            "dynamic_decel_mu": round(float(y), 4),
        })
    return rows


def run_gpu_foot_test(out_path: Path) -> None:
    import subprocess
    if "--gpu-sub" in sys.argv:
        mode = sys.argv[sys.argv.index("--gpu-sub") + 1]
        rows = _run_gpu_sole_experiment(precreate_inject=(mode == "precreate"))
        print("GPU_FOOT_JSON:" + json.dumps(rows))
        return

    # Run negative control and pre-create fix in separate fresh processes (clean PhysX GPU teardown).
    py = sys.executable
    script = str(Path(__file__).resolve())
    p_ctrl = subprocess.run([py, script, "--mode", "gpu_foot", "--gpu-sub", "postcreate"], check=True, text=True, capture_output=True)
    p_fix = subprocess.run([py, script, "--mode", "gpu_foot", "--gpu-sub", "precreate"], check=True, text=True, capture_output=True)

    def parse_rows(stdout: str) -> list[dict]:
        for line in stdout.splitlines():
            if line.startswith("GPU_FOOT_JSON:"):
                return json.loads(line[len("GPU_FOOT_JSON:"):])
        raise RuntimeError(f"Missing GPU_FOOT_JSON marker in output:\n{stdout}")

    ctrl_rows = parse_rows(p_ctrl.stdout)
    fix_rows = parse_rows(p_fix.stdout)

    # Check negative control exhibits frozen decel (span < 0.02 across 0.45/0.75/1.10)
    ctrl_frozen = True
    fix_mono = True
    fix_sep_ok = True
    for side in ("left", "right"):
        for gs in (0.60, 0.98):
            c_grp = sorted([r for r in ctrl_rows if r["side"] == side and r["ground_static"] == gs], key=lambda r: r["foot_friction"])
            f_grp = sorted([r for r in fix_rows if r["side"] == side and r["ground_static"] == gs], key=lambda r: r["foot_friction"])
            c_dyn = [r["dynamic_decel_mu"] for r in c_grp]
            f_dyn = [r["dynamic_decel_mu"] for r in f_grp]
            f_on = [r["slip_onset_mu"] for r in f_grp]
            if max(c_dyn) - min(c_dyn) > 0.02:
                ctrl_frozen = False
            if not (f_dyn[0] < f_dyn[1] < f_dyn[2] and f_on[0] < f_on[1] < f_on[2]):
                fix_mono = False
            if f_dyn[2] - f_dyn[0] < 0.25 or f_on[2] - f_on[0] < 0.25:
                fix_sep_ok = False

    payload = {
        "test": "B_gpu_physx_trimesh_500hz_g1_urdf_soles",
        "passed": bool(ctrl_frozen and fix_mono and fix_sep_ok),
        "sim_dt": 0.002,
        "physx_use_gpu": True,
        "use_gpu_pipeline": True,
        "postcreate_only_negative_control_frozen": bool(ctrl_frozen),
        "precreate_strictly_monotonic_both_feet_and_grounds": bool(fix_mono),
        "precreate_separation_ge_025": bool(fix_sep_ok),
        "postcreate_only_control_rows": ctrl_rows,
        "precreate_injected_rows": fix_rows,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "test": payload["test"],
        "passed": payload["passed"],
        "ctrl_frozen": ctrl_frozen,
        "fix_mono": fix_mono,
        "ctrl_left_060": [(r["foot_friction"], r["slip_onset_mu"], r["dynamic_decel_mu"]) for r in ctrl_rows if r["side"] == "left" and r["ground_static"] == 0.60],
        "fix_left_060": [(r["foot_friction"], r["slip_onset_mu"], r["dynamic_decel_mu"]) for r in fix_rows if r["side"] == "left" and r["ground_static"] == 0.60],
        "fix_right_098": [(r["foot_friction"], r["slip_onset_mu"], r["dynamic_decel_mu"]) for r in fix_rows if r["side"] == "right" and r["ground_static"] == 0.98],
    }))


def merge_reports(unit_path: Path, g1_path: Path, gpu_foot_path: Path, out_path: Path) -> None:
    unit = json.loads(unit_path.read_text())
    g1 = json.loads(g1_path.read_text())
    gpu_foot = json.loads(gpu_foot_path.read_text())
    ok = bool(unit["passed"] and g1["passed"] and gpu_foot["passed"])
    report = {
        "status": "FRICTION_VERIFY_OK" if ok else "FRICTION_VERIFY_FAIL",
        "test_0_unit_negative_and_precreate": unit,
        "test_a_g1_precreate_vs_postreset": g1,
        "test_b_gpu_physx_urdf_soles": gpu_foot,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(report["status"])
    if not ok:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("unit", "g1", "gpu_foot", "merge"), required=True)
    ap.add_argument("--gpu-sub", choices=("postcreate", "precreate"), default=None)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    unit_path = OUT_DIR / "test_0_unit_negative_tests.json"
    g1_path = OUT_DIR / "test_a_g1_post_reset.json"
    gpu_foot_path = OUT_DIR / "test_b_gpu_physx_urdf_soles.json"
    out_path = OUT_DIR / "friction_physics_report.json"
    if args.mode == "unit":
        run_unit_tests(unit_path)
    elif args.mode == "g1":
        run_g1_test(g1_path)
    elif args.mode == "gpu_foot":
        run_gpu_foot_test(gpu_foot_path)
    else:
        merge_reports(unit_path, g1_path, gpu_foot_path, out_path)


if __name__ == "__main__":
    main()
