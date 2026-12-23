"""Step 2 verification. Run hsgym first and isaaclab with --onnx next."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import traceback

import h5py
import numpy as np
if "--onnx" not in sys.argv:
    import isaacgym  # before torch in hsgym
import torch

from foothold_loss import FootholdLoss, foothold_points, sample_terrain, terrain_maps
from heightmap_cmdcfg import HeightmapCommandCFGDenoiser, TwoPassHeightmapCmdCFG
from policy import Diffusion, continuous_state

HERE = Path(__file__).resolve().parent
WAIST = HERE.parent / "g1_waist_d455_20261201"
CHECKPOINT = WAIST / "waist_v2_cmdcfg_weights/student_final.pt"
EPISODE = WAIST / "stairs_dly_82001/episode_000.h5"
NORMALIZER = HERE.parent / "g1_hardware_dp_20261123/normalizer.json"
REPORT = HERE / "step2_unit_tests.json"
GIB = 2 ** 30
INPUTS = ("state", "velocity_valid", "command", "reference", "heightmap",
          "noise_action", "noise_state")


def fixture():
    rng = torch.Generator().manual_seed(172)
    shapes = ((1, 10, 114), (1, 10), (1, 10, 3), (1, 10, 15),
              (1, 4, 40, 24), (1, 20, 29), (1, 20, 204))
    state, _, cmd, ref, hm, na, ns = [torch.randn(shape, generator=rng) for shape in shapes]
    hm[:, 1:] = torch.sigmoid(hm[:, 1:])
    return (state, torch.ones(1, 10), cmd, ref, hm, na, ns)


def observations(args):
    state, valid, cmd, ref, hm = args[:5]
    return dict(state=state, base_velocity_valid=valid, command=cmd, upper_reference=ref,
                heightmap=hm)


def test_grid_sample_coordinates():
    x = torch.linspace(-0.8, 0.8, 16, dtype=torch.float64)
    y = torch.linspace(-0.5, 0.5, 10, dtype=torch.float64)
    terrain = 0.7 * x[:, None] - 0.3 * y[None, :] - 0.75 + 0.12 * (x[:, None] > 0)
    xy = torch.tensor([[[-0.6, 0.4], [0.5, -0.3], [-0.2, -0.2], [0.3, 0.15]]],
                      dtype=x.dtype, requires_grad=True)
    result = sample_terrain(terrain[None], xy)
    expected = 0.7 * xy[..., 0] - 0.3 * xy[..., 1] - 0.75 + 0.12 * (xy[..., 0] > 0)
    grad = torch.autograd.grad(result.sum(), xy)[0]
    error = (result - expected).abs().max().item()
    grad_error = (grad - xy.new_tensor([0.7, -0.3])).abs().max().item()
    assert max(error, grad_error) <= 1e-6, (error, grad_error)
    return dict(max_value_error_m=error, max_coordinate_gradient_error=grad_error)


def test_foothold_kinematics_on_real_hdf5():
    from teacher_recording_v2.teacher_dataset import future_target, quaternion_matrix

    norm = json.loads(NORMALIZER.read_text())
    with h5py.File(str(EPISODE), "r") as h5:
        available = np.flatnonzero(h5["train_window_valid"][:])
        available = available[available + 20 < len(h5["state"])]
        anchors = available[np.linspace(0, len(available) - 1, 10).astype(int)]
        assert len(set(anchors)) == 10
        targets, expected = [], []
        for anchor in anchors:
            future = slice(anchor + 1, anchor + 21)
            targets.append(future_target(h5, anchor))
            root_r = quaternion_matrix(h5["root_rot"][anchor])
            yaw = np.arctan2(root_r[1, 0], root_r[0, 0])
            c, s = np.cos(yaw), np.sin(yaw)
            heading = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            # The recorder stores sole position in the full pelvis frame
            # and sole orientation in the world frame.
            root_world = h5["root_pos"][future]
            root_rotation = quaternion_matrix(h5["root_rot"][future])
            sole_world = root_world[:, None, :] + np.einsum(
                "tij,tfj->tfi", root_rotation, h5["foot_sole_pos"][future])
            longitudinal = h5["foot_sole_rot"][future][..., :3]
            points_world = np.stack((sole_world, sole_world + .085 * longitudinal,
                                     sole_world - .085 * longitudinal), axis=-2)
            expected.append((points_world - h5["root_pos"][anchor]) @ heading)
        scans = torch.from_numpy(h5["height_scan"][anchors])
        all_scans = torch.from_numpy(h5["height_scan"][:])
    physical = torch.from_numpy(np.stack(targets))
    reference = torch.from_numpy(np.stack(expected))
    errors = (foothold_points(continuous_state(physical)) - reference).abs().amax((0, 1, 2, 4))
    errors = dict(zip(("sole", "toe", "heel"), errors.tolist()))
    assert max(errors.values()) <= 3e-5, errors
    stats = norm["fields"]["future_state"]
    normalized = (physical - torch.tensor(stats["mean"])) / torch.tensor(stats["std"])
    criterion = FootholdLoss(norm)
    terms = criterion(continuous_state(normalized), normalized, scans, physical[..., 192:196])
    values = {name: value.item() for name, value in terms.items()}
    assert max(values.values()) == 0.0, values

    # Identify actual along-x riser transitions and flat interiors directly
    # from the unclamped height scan before evaluating the dilated edge map.
    height, edge, valid = terrain_maps(all_scans)
    raw = (height[:, 1:] - height[:, :-1]).abs()
    risers = (raw > 0.5 * (1.6 / 15)) & valid[:, 1:] & valid[:, :-1]
    patches = height.unfold(1, 5, 1).unfold(2, 5, 1)
    valid_patches = valid.unfold(1, 5, 1).unfold(2, 5, 1)
    flat = ((patches.amax((-1, -2)) - patches.amin((-1, -2))) < .002
            ) & valid_patches.all(-1).all(-1)
    riser_min = edge[:, :-1][risers].min().item()
    flat_max = edge[:, 2:-2, 2:-2][flat].max().item()
    assert riser_min > .5 and flat_max < .2, (riser_min, flat_max)
    return dict(anchors=anchors.tolist(), max_kinematic_error_m=errors, losses=values,
                riser_min_m_per_m=riser_min, tread_center_max_m_per_m=flat_max,
                riser_cells=int(risers.sum()), flat_interior_cells=int(flat.sum()))


def perturbation_fixture():
    norm = json.loads(NORMALIZER.read_text())
    criterion = FootholdLoss(norm)
    physical = torch.zeros(1, 20, 204)
    physical[..., 54:60] = torch.tensor([-.290, -.1, -.765, -.290, .1, -.765])
    physical[..., 192:204] = torch.tensor([1., 0, 0, 0, 1, 0] * 2)
    gt = (physical - criterion.cont_mean) / criterion.cont_std
    delta = torch.zeros_like(physical)
    delta[..., 54:60] = torch.tensor([.05, 0, -.05, .05, 0, -.05])
    scan = torch.full((1, 16, 10), .1)
    scan[:, 8:] = -.1
    contacts = torch.zeros(1, 20, 4)
    contacts[:, 10:, :] = 1
    return criterion, gt, delta / criterion.cont_std, scan, contacts


def gradient_stats(model):
    gradients = {name: p.grad for name, p in model.named_parameters()}
    bad = [name for name, grad in gradients.items()
           if grad is None or not torch.isfinite(grad).all() or not torch.count_nonzero(grad)]
    assert not bad, bad
    return dict(parameter_tensors=len(gradients),
                encoder_parameter_tensors=sum(name.startswith("heightmap_encoder.")
                                              for name in gradients))


def test_perturbed_gradients():
    torch.manual_seed(271)
    criterion, gt, delta, scan, contacts = perturbation_fixture()
    # Also exercise the exact-zero case when the teacher is below the terrain.
    below = gt.clone()
    below[..., [56, 59]] -= .05 / criterion.cont_std[[56, 59]]
    assert all(value.item() == 0 for value in criterion(below, below, scan, contacts).values())
    variable = (gt + delta).requires_grad_()
    terms = criterion(variable, gt, scan, contacts)
    values = {name: term.item() for name, term in terms.items()}
    assert all(value > 0 for value in values.values()), values
    sum(terms.values()).backward()
    assert torch.isfinite(variable.grad).all()
    assert variable.grad[..., 54:60].abs().sum() > 0
    assert variable.grad[..., 192:204].abs().sum() > 0

    model = HeightmapCommandCFGDenoiser()
    args = fixture()
    obs = observations(args)
    obs["command_valid"] = torch.arange(10)[None] % 2 == 0
    time = torch.full((1, 20), 49)
    action, state, contact = model(obs, *args[-2:], time, time)
    pred = gt + delta + .001 * state.tanh()
    terrain_loss = sum(criterion(pred, gt, scan, contacts).values())
    terrain_loss.backward(retain_graph=True)
    encoder_grads = [p.grad for p in model.heightmap_encoder.parameters()]
    assert all(g is not None and torch.isfinite(g).all() and torch.count_nonzero(g)
               for g in encoder_grads)
    # Direct action and contact supervision covers heads outside the terrain loss graph.
    (action.square().mean() + contact.square().mean() +
     .01 * state.square().mean()).backward()
    return dict(losses=values, gradient_max=float(variable.grad.abs().max()),
                **gradient_stats(model))


def test_warm_start_from_waist_v2():
    model = HeightmapCommandCFGDenoiser.from_waist_v2(CHECKPOINT)
    source = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["ema"]
    copied = 0
    for name, dst in model.state_dict().items():
        assert torch.isfinite(dst).all(), name
        if name.startswith("heightmap_encoder."):
            continue
        orig = source["observation_position"][:, :10] if name == "history_pos_embed" else source[name]
        assert torch.equal(dst, orig), name
        copied += 1
    del source
    assert torch.cuda.is_available(), "GPU required for deterministic backward check"
    model = model.cuda()
    args = tuple(value.cuda() for value in fixture())
    obs = observations(args)
    obs["command_valid"] = torch.arange(10, device="cuda")[None] % 2 == 0
    t = torch.full((1, 20), 49, device="cuda")
    torch.use_deterministic_algorithms(True)
    try:
        saved = None
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            outputs = model(obs, *args[-2:], t, t)
            sum(value.square().mean() for value in outputs).backward()
            gradient_stats(model)
            actual = {name: p.grad.detach().cpu() for name, p in model.named_parameters()}
            if saved is not None:
                for name in actual:
                    assert actual[name].numpy().tobytes() == saved[name].numpy().tobytes(), name
            saved = actual
    finally:
        torch.use_deterministic_algorithms(False)
    return dict(exact_backbone_tensors=copied, cuda_device=torch.cuda.get_device_name(0),
                bitwise_cuda_gradient_max_error=0.0)


@torch.no_grad()
def test_two_pass_cfg_and_onnx_dryrun(export_onnx=False):
    torch.manual_seed(319)
    model = HeightmapCommandCFGDenoiser.from_waist_v2(CHECKPOINT).eval()
    args = fixture()
    obs = observations(args)
    with torch.no_grad():
        assert list(model.encode_heightmap(obs).shape) == [1, 60, 512]
        grid = model.heightmap_encoder.coord_grid
        assert torch.equal(grid[0, 0, :, 0], torch.linspace(-1, 1, 40))
        assert torch.equal(grid[0, 1, 0, :], torch.linspace(-1, 1, 24))
    diffusion = Diffusion(torch.device("cpu"))
    off = TwoPassHeightmapCmdCFG(model, diffusion)
    expected = off.denoise(obs, *args[-2:])
    assert [list(x.shape) for x in expected] == [[1, 20, 29], [1, 20, 204]]
    max_error = 0.0
    for mode in ("cfg_step1", "cfg_step2", "cfg_both"):
        wrapper = TwoPassHeightmapCmdCFG(model, diffusion, mode, 1.0)
        actual = wrapper.denoise(obs, *args[-2:])
        max_error = max(max_error, *(float((a - b).abs().max()) for a, b in zip(actual, expected)))
    assert max_error <= 1e-5, max_error
    guided = TwoPassHeightmapCmdCFG(model, diffusion, "cfg_step2", 1.2)
    calls = []
    hook = model.heightmap_encoder.register_forward_hook(lambda *_: calls.append(1))
    try:
        reference = guided(*args)
    finally:
        hook.remove()
    assert reference.shape == (1, 4, 29) and len(calls) == 1 and torch.isfinite(reference).all()
    effect = float((reference - expected[0][:, :4]).abs().max())
    assert effect > 1e-5, effect
    null_obs = dict(obs, command_valid=torch.zeros(1, 10, dtype=torch.bool))
    time = torch.full((1, 20), 49)
    null = model(null_obs, *args[-2:], time, time)
    changed = model(dict(null_obs, command=obs["command"] + 10), *args[-2:], time, time)
    assert all(torch.equal(a, b) for a, b in zip(null, changed))
    results = dict(scale_one_max_error=max_error, null_command_max_error=0.,
                   guided_action_max_delta=effect, heightmap_encoder_calls=len(calls))
    if export_onnx:
        import onnx
        import onnxruntime as ort

        assert shutil.disk_usage(HERE).free >= 7 * GIB
        path = HERE / "test_hm_dryrun.onnx"
        path.touch(exist_ok=False)
        try:
            torch.onnx.export(guided, args, str(path), input_names=list(INPUTS),
                              output_names=["action"], opset_version=17, dynamo=False,
                              external_data=False)
            onnx.checker.check_model(str(path))
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            session = ort.InferenceSession(str(path), sess_options=opts,
                                           providers=["CPUExecutionProvider"])
            actual = session.run(["action"], dict(zip(INPUTS, (x.numpy() for x in args))))[0]
            max_ort_error = float(np.max(np.abs(actual - reference.numpy())))
            assert actual.shape == (1, 4, 29) and max_ort_error <= 2e-5, max_ort_error
            results.update(onnx_max_abs_error=max_ort_error, onnx_provider=session.get_providers()[0],
                           onnx_bytes=path.stat().st_size)
        finally:
            path.unlink()
    return results


def record(results, name, test):
    try:
        results[name] = dict(status="PASS", **test())
    except Exception:
        results[name] = dict(status="FAIL", traceback=traceback.format_exc())
    print(name, results[name], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    if args.onnx:
        report = json.loads(REPORT.read_text())
        report["isaaclab"] = dict(python=sys.version.split()[0], torch=torch.__version__)
    else:
        assert sys.version_info[:2] == (3, 8)
        model = HeightmapCommandCFGDenoiser()
        report = dict(hsgym=dict(python=sys.version.split()[0], torch=torch.__version__),
                      model_config=model.model_config,
                      parameter_counts=dict(encoder=sum(p.numel() for p in model.heightmap_encoder.parameters()),
                                            denoiser=sum(p.numel() for p in model.parameters())),
                      shapes=dict(heightmap_input=[1, 4, 40, 24], coordinate_grid=[1, 2, 40, 24],
                                  heightmap_tokens=[1, 60, 512], transformer_memory=[1, 70, 512],
                                  action=[1, 20, 29], continuous_state=[1, 20, 204], contact=[1, 20, 4]),
                      free_gib_start=shutil.disk_usage(HERE).free / GIB, tests={})
        del model
        for test in (test_grid_sample_coordinates, test_foothold_kinematics_on_real_hdf5,
                     test_perturbed_gradients, test_warm_start_from_waist_v2):
            record(report["tests"], test.__name__, test)
    name = test_two_pass_cfg_and_onnx_dryrun.__name__
    record(report["tests"], name, lambda: test_two_pass_cfg_and_onnx_dryrun(args.onnx))
    if not args.onnx and report["tests"][name]["status"] == "PASS":
        report["tests"][name]["status"] = "PENDING_ONNX"
    report["free_gib_end"] = shutil.disk_usage(HERE).free / GIB
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    assert report["free_gib_end"] >= 6
    return int(any(result["status"] == "FAIL" for result in report["tests"].values()))


if __name__ == "__main__":
    sys.exit(main())
