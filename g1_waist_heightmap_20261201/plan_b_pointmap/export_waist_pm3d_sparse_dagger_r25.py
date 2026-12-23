"""Export the approved Round-2.5 step2000 screen winner with recorded and synthetic CPU parity fixtures."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "export_waist_pm3d_sparse_dagger_r25"
PHASE = HERE / "waist_pm3d_sparse_dagger_r25_phase1_eval.json"
INPUTS = dict(
    state=[1, 10, 114],
    velocity_valid=[1, 10],
    command=[1, 10, 3],
    reference=[1, 10, 15],
    pointmap=[1, 4, 4, 54, 96],
    depth_age=[1, 4],
    noise_action=[1, 20, 29],
    noise_state=[1, 20, 204],
)
SIGNATURE = dict(
    inputs=[[key, 1, value] for key, value in INPUTS.items()],
    outputs=[["plan", 1, [1, 4, 29]]],
)
CAMERA = Path("/var/tmp/g1_waist_d455_20261201/camera_waist_d455.json")
META = dict(
    policy_type="pointmap_3d_sparse",
    history_window=4,
    pointmap_shape=[4, 4, 54, 96],
    keyframe_dist_m=[0.54, 0.36, 0.18, 0.0],
    keyframe_time_fallback_s=[0.90, 0.60, 0.30, 0.0],
    keyframe_time_s=[0.90, 0.60, 0.30, 0.0],
    height_zero="lower_heading_frame_sole",
    camera_sha256="fb381e39c33ad2e49c3dfbd42a040d7ea69e463d73513be78e0abe7adfcf955e",
    normalizer_sha256="0d17c96c730212fbfb4ca7a0459d51adb810da87a46666eca94a5a8a3faf19d8",
    v6_io_signature=SIGNATURE,
)
ATOL = 2e-5


def verify(model, reference):
    import onnx
    if os.environ.get("R25_ORT_DIR"):
        sys.path.insert(0, os.environ["R25_ORT_DIR"])
    import onnxruntime as ort

    onnx.checker.check_model(model)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(model, opts, providers=["CPUExecutionProvider"])
    assert session.get_providers() == ["CPUExecutionProvider"]
    for actual, expected in (
        (session.get_inputs(), SIGNATURE["inputs"]),
        (session.get_outputs(), SIGNATURE["outputs"]),
    ):
        assert [(x.name, x.type, x.shape) for x in actual] == [
            (n, "tensor(float)", s) for n, _, s in expected
        ]
    stats = {}
    with np.load(reference) as data:
        for label in data["fixture_names"]:
            feed = {name: data[str(label) + "/" + name] for name in INPUTS}
            actual = session.run(["plan"], feed)[0]
            expected = data[str(label) + "/plan"]
            assert actual.shape == expected.shape and np.isfinite(actual).all()
            stats[str(label)] = float(np.max(np.abs(actual - expected)))
    print(json.dumps(stats, allow_nan=False))
    assert max(stats.values()) <= ATOL, stats
    return stats


def fixtures():
    import fit_waist_pm3d_sparse as training
    import torch

    rng = np.random.default_rng(20261203)
    dataset = training.PointMapDataset("val", json.loads(training.NORM.read_text()))
    cases = {}
    provenance = {}
    with np.load(training.CACHE_META / "dx_to_riser.npz") as distances:
        for row, anchors, end in zip(dataset.episodes, dataset.dataset.anchors, dataset.ends):
            start = end - len(anchors)
            if row["source_group"] == "flat_clean":
                groups = {"flat": np.arange(len(anchors))}
            elif row["source_group"] == "far_stairs":
                dx = distances[row["episode_id"]][anchors]
                groups = {
                    "far_approach": np.flatnonzero((dx >= 0.65) & (dx <= 2.2)),
                    "stair_climb": np.flatnonzero(dx < -0.10),
                }
            else:
                continue
            for group, candidates in groups.items():
                label = group + "_1"
                if label in cases or not len(candidates):
                    continue
                i = int(candidates[len(candidates) // 2])
                sample = dataset[start + i]
                batch = {
                    key: {n: v[None] for n, v in sample[key].items()}
                    for key in ("obs", "depth_raw")
                }
                with torch.no_grad():
                    training.build_pointmaps_on_gpu(batch)
                obs = batch["obs"]
                mapping = dict(
                    state="state",
                    velocity_valid="base_velocity_valid",
                    command="command",
                    reference="upper_reference",
                    pointmap="pointmap",
                    depth_age="depth_age",
                )
                cases[label] = {
                    name: obs[key].numpy().astype(np.float32) for name, key in mapping.items()
                }
                provenance[label] = dict(
                    episode=row["episode_id"],
                    anchor=int(anchors[i]),
                    source="recorded_simulation",
                    category=group,
                )
            if len(cases) == 3:
                break
    assert len(cases) == 3, cases.keys()
    for label, source in [("blind_zone_sparse", "stair_climb_1"), ("all_invalid", "flat_1")]:
        feed = cases[source].copy()
        pm = feed["pointmap"].copy()
        if label == "all_invalid":
            pm[:] = 0
        else:
            pm[..., :72] = 0
        feed["pointmap"] = pm
        cases[label] = feed
        provenance[label] = dict(source=source, category=label)
    for i, scale in enumerate((1.0, 3.0), 1):
        label = "random_" + str(i)
        feed = {
            key: rng.standard_normal(shape, dtype=np.float32) * scale
            for key, shape in INPUTS.items()
        }
        feed["velocity_valid"] = rng.integers(0, 2, size=INPUTS["velocity_valid"]).astype("f")
        pm = feed["pointmap"]
        pm[:, :, 3] = rng.integers(0, 2, size=pm[:, :, 3].shape)
        pm[:, :, :3] *= pm[:, :, 3:4]
        feed["depth_age"] = np.sort(rng.uniform(0, 1.5, INPUTS["depth_age"]).astype("f"))[:, ::-1].copy()
        cases[label] = feed
        provenance[label] = dict(category="random", scale=scale)
    for feed in cases.values():
        for key in ("noise_action", "noise_state"):
            feed[key] = rng.standard_normal(INPUTS[key], dtype=np.float32)
    det_feed = {k: v.copy() for k, v in cases["stair_climb_1"].items()}
    det_feed["noise_action"] = np.zeros(INPUTS["noise_action"], dtype=np.float32)
    det_feed["noise_state"] = np.zeros(INPUTS["noise_state"], dtype=np.float32)
    cases["stair_climb_detz0"] = det_feed
    provenance["stair_climb_detz0"] = dict(source="stair_climb_1", category="det_z0")
    for feed in cases.values():
        for key, shape in INPUTS.items():
            assert list(feed[key].shape) == shape and feed[key].dtype == np.float32 and np.isfinite(feed[key]).all(), key
    return cases, provenance


def main():
    import fit_waist_pm3d_sparse as training
    import torch
    from checkpoint_io import file_sha256
    from pointmap_cmdcfg import load_pointmap_cmdcfg_policy, TwoPassPointMapCmdCFG

    if OUT.exists():
        raise FileExistsError(OUT)

    def disk():
        data_free = shutil.disk_usage("/data/g1_stairs_work").free / 2**30
        root_free = shutil.disk_usage("/").free / 2**30
        assert data_free >= 10.0, data_free
        assert root_free >= 1.0, root_free
        return dict(data_free_gib=round(data_free, 3), root_free_gib=round(root_free, 3))

    disk()
    weights = HERE / "weights_sparse_dagger_r25/student_final.pt"
    manifest = HERE / "weights_sparse_dagger_r25/training_manifest.json"
    phase = json.loads(PHASE.read_text())
    assert phase['complete'] and phase['export_go'] and phase['winner']['model'] == 'step2000'
    assert all(all(c.values()) for c in phase['checks'].values())
    winner = phase['winner']['variant']
    assert winner in ('cfg_step2_s1.2','cfg_step2_s1.25','cfg_step2_s1.3')
    pin = phase['winner']['checkpoint_sha256']
    assert file_sha256(weights) == pin
    completion = json.loads((weights.parent / 'completed.json').read_text())
    assert completion['passed'] and completion['checkpoint_sha256'] == pin
    assert completion['manifest_sha256'] == file_sha256(manifest)
    assert file_sha256(CAMERA) == META["camera_sha256"]
    assert file_sha256(training.NORM) == META["normalizer_sha256"]
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    model, diff, info = load_pointmap_cmdcfg_policy(weights, training.NORM, "cpu", manifest)
    assert model.history_window == 4
    cases, provenance = fixtures()

    def write(path, data):
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

    meta_out = {k: v for k, v in META.items() if k != "keyframe_time_fallback_s"}
    with TemporaryDirectory(prefix=".pm3d-r25-export-", dir=HERE) as tmp:
        out = Path(tmp) / OUT.name
        out.mkdir()
        for scale in (float(winner.rsplit('_s',1)[1]),):
            disk()
            tag = "step2_s" + str(scale)
            key = "cfg_" + tag
            exporter = TwoPassPointMapCmdCFG(model, diff, "cfg_step2", scale).eval()
            golden = "stair_climb_detz0"
            def args(feed):
                return tuple(torch.from_numpy(feed[k]) for k in INPUTS)
            onnx_path = out / (key + ".onnx")
            ref = out / ("reference_inference_" + tag + ".npz")
            data = dict(fixture_names=np.array(list(cases)))
            with torch.no_grad():
                torch.onnx.export(
                    exporter,
                    args(cases[golden]),
                    str(onnx_path),
                    input_names=list(INPUTS),
                    output_names=["plan"],
                    opset_version=16,
                    dynamo=False,
                )
                for label, feed in cases.items():
                    plan = exporter(*args(feed)).numpy()
                    assert np.isfinite(plan).all()
                    for name, val in dict(feed, plan=plan).items():
                        data[label + "/" + name] = val
                        if label == golden:
                            data[name] = val
            np.savez_compressed(ref, **data)
            stats = verify(str(onnx_path), str(ref))
            print(key, stats, flush=True)
            write(
                out / ("export_" + tag + ".json"),
                dict(
                    **meta_out,
                    variant=key,
                    mode="cfg_step2",
                    scale=scale,
                    det_z0=True,
                    checkpoint_sha256=pin,
                    weights_sha256=pin,
                    training_manifest_sha256=info["manifest_sha256"],
                    export_script_sha256=file_sha256(__file__),
                    opset=16,
                    dynamo=False,
                    atol=ATOL,
                    ort_provider="CPUExecutionProvider",
                    torch_version=str(torch.__version__),
                    max_abs_parity_error=max(stats.values()),
                    parity_by_fixture=stats,
                    fixture_provenance=provenance,
                    golden_fixture=golden,
                    reference_file=ref.name,
                    reference_sha256=file_sha256(ref),
                    onnx_sha256=file_sha256(onnx_path),
                    bytes=onnx_path.stat().st_size,
                    engine_sha256=None,
                    replan_hz=50,
                    action_hz=50,
                    camera_file=CAMERA.name,
                    camera_waist_d455=json.loads(CAMERA.read_text()),
                ),
            )
        write(
            out / "policy_type.json",
            dict(**meta_out, checkpoint_sha256=pin, default_variant=winner, det_z0=True),
        )
        (out / "checksums.sha256").write_text(
            "".join(file_sha256(p) + "  " + p.name + "\n" for p in sorted(out.iterdir()))
        )
        subprocess.run(["sha256sum", "-c", "checksums.sha256"], cwd=out, check=True)
        print("disk:", disk(), flush=True)
        out.rename(OUT)


if __name__ == "__main__":
    verify(*sys.argv[2:]) if sys.argv[1:2] == ["verify"] else main()


