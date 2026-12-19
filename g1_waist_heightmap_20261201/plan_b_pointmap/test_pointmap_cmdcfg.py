"""CPU unit tests for PointMapSpatialEncoder and PointMapCommandCFGDenoiser."""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

try:
    import onnx
except ImportError:
    onnx = None
try:
    import onnxruntime as ort
except ImportError:
    ort = None

HERE = Path("/var/tmp/g1_waist_heightmap_20261201")
NORM = Path("/var/tmp/g1_hardware_dp_20261123/normalizer.json")
sys.path.insert(0, str(HERE / "plan_b_pointmap"))

from action_foothold_loss import ActionFootholdLoss
from pointmap_cmdcfg import (
    ARCH,
    POINTMAP_SHAPE,
    PointMapCommandCFGDenoiser,
    PointMapSpatialEncoder,
    TwoPassPointMapCmdCFG,
)
from policy import Diffusion


def _dummy_obs(B=2):
    return {
        "state": torch.randn(B, 10, 114),
        "base_velocity_valid": torch.ones(B, 10, dtype=torch.bool),
        "command": torch.randn(B, 10, 3),
        "upper_reference": torch.randn(B, 10, 15),
        "pointmap": torch.randn(B, *POINTMAP_SHAPE),
        "depth_age": torch.rand(B, 4) * 0.2,
    }


def _conv2d_macs(enc):
    hw_out = [(27, 48), (14, 24), (7, 12), (3, 6), (3, 6)]
    convs = [m for m in enc.cnn if isinstance(m, torch.nn.Conv2d)]
    total_macs = 0
    for m, (ho, wo) in zip(convs, hw_out):
        kh, kw = m.kernel_size
        macs_per_frame = ho * wo * m.out_channels * (m.in_channels // m.groups) * kh * kw
        total_macs += 4 * macs_per_frame
    total_macs += 4 * (512 + 512 * 512)
    return total_macs


def main():
    torch.manual_seed(20261209)
    torch.backends.mha.set_fastpath_enabled(False)

    # 1. Encoder token shape + static Conv layers check + FLOPs
    enc = PointMapSpatialEncoder(512).eval()
    pm = torch.randn(2, *POINTMAP_SHAPE)
    age = torch.rand(2, 4) * 0.2
    tokens = enc(pm, age)
    assert tokens.shape == (2, 72, 512), tokens.shape
    assert all(not isinstance(m, torch.nn.AdaptiveAvgPool2d) for m in enc.modules())
    enc_params = sum(p.numel() for p in enc.parameters())
    macs = _conv2d_macs(enc)
    print("PASS encoder: shape={}, params={:,}, MACs={:.2f}M (FLOPs={:.2f}M)".format(
        tuple(tokens.shape), enc_params, macs / 1e6, 2 * macs / 1e6))

    # 2. Load from waist_hm_h4_weights/student_final.pt
    h4_ckpt = HERE / "waist_hm_h4_weights/student_final.pt"
    model = PointMapCommandCFGDenoiser.from_waist_hm_h4(h4_ckpt).eval()
    assert model.history_window == 4
    assert model.model_config["command_cfg_arch"] == ARCH
    assert tuple(model.model_config["pointmap_shape"]) == POINTMAP_SHAPE
    total_params = sum(p.numel() for p in model.parameters())
    print("PASS from_waist_hm_h4: total_params={:,}".format(total_params))

    # 3. Forward shapes
    B = 2
    obs = _dummy_obs(B)
    noisy_a = torch.randn(B, 20, 29)
    noisy_s = torch.randn(B, 20, 204)
    t = torch.full((B, 20), 99, dtype=torch.long)
    with torch.no_grad():
        a_out, s_out, c_out = model(obs, noisy_a, noisy_s, t, t)
    assert a_out.shape == (B, 20, 29) and s_out.shape == (B, 20, 204) and c_out.shape == (B, 20, 4)
    assert torch.isfinite(a_out).all() and torch.isfinite(s_out).all() and torch.isfinite(c_out).all()
    print("PASS forward_shapes: a={}, s={}, c={}".format(tuple(a_out.shape), tuple(s_out.shape), tuple(c_out.shape)))

    # 4. Oldest-6-frame invariance == 0.0
    changed = {k: v.clone() for k, v in obs.items()}
    for k in ("state", "command", "upper_reference"):
        changed[k][:, :6] = 1e5
    changed["base_velocity_valid"][:, :6] = ~changed["base_velocity_valid"][:, :6]
    with torch.no_grad():
        a2, s2, c2 = model(changed, noisy_a, noisy_s, t, t)
    oldest6_diff = max((a_out - a2).abs().max().item(), (s_out - s2).abs().max().item(), (c_out - c2).abs().max().item())
    assert oldest6_diff == 0.0, oldest6_diff
    print("PASS oldest6_invariance: diff={}".format(oldest6_diff))

    # 5. Gate 4B parity
    diffusion = Diffusion(torch.device("cpu"), schedule="cosine_zero_snr_v2", num_steps=100)
    null_flag = torch.zeros(B, 10, dtype=torch.bool)
    mod_cmd = dict(obs, command=obs["command"] + 5.0, command_valid=null_flag)
    with torch.no_grad():
        o1 = model(dict(obs, command_valid=null_flag), noisy_a, noisy_s, t, t)
        o2 = model(mod_cmd, noisy_a, noisy_s, t, t)
        null_indep = max((x - y).abs().max().item() for x, y in zip(o1, o2))
        assert null_indep == 0.0, null_indep

        off = TwoPassPointMapCmdCFG(model, diffusion, "off", 1.0).eval()
        base = off.denoise(obs, noisy_a, noisy_s)
        parity = {}
        for mode in ("cfg_step1", "cfg_step2", "cfg_both"):
            wrapped = TwoPassPointMapCmdCFG(model, diffusion, mode, 1.0).eval()
            out = wrapped.denoise(obs, noisy_a, noisy_s)
            parity[mode] = max((x - y).abs().max().item() for x, y in zip(out, base))
            assert parity[mode] <= 1e-5, (mode, parity[mode])
    print("PASS gate4b_parity: null_indep={}, parity={}".format(null_indep, parity))

    # 6. ActionFootholdLoss direct non-zero gradients
    model.train().requires_grad_(True)
    norm = json.loads(NORM.read_text())
    act_loss_fn = ActionFootholdLoss(norm)
    model.zero_grad(set_to_none=True)
    pred_a, pred_s, _ = model(obs, noisy_a, noisy_s, t, t)
    gt_a = torch.randn(B, 20, 29)
    gt_s = torch.randn(B, 20, 208)
    gt_s[..., 192:196] = (torch.rand(B, 20, 4) > 0.5).float()
    hscan = torch.full((B, 16, 10), -0.05)
    hscan[:, 10:, :] = -0.20
    loss_terms = act_loss_fn(pred_a, gt_a, gt_s, hscan)
    sum(loss_terms.values()).backward()
    act_grad_norm = float(model.action_out.weight.grad.norm().item())
    enc_grad_norm = float(model.pointmap_encoder.cnn[0].weight.grad.norm().item())
    assert act_grad_norm > 0.0 and enc_grad_norm > 0.0
    print("PASS ActionFootholdLoss grads: act_out_grad={:.4e}, pm_enc_grad={:.4e}".format(
        act_grad_norm, enc_grad_norm))

    # 7. ONNX export static verification + CPU latency
    model.eval().requires_grad_(False)
    torch.set_num_threads(2)
    wrapper = TwoPassPointMapCmdCFG(model, diffusion, "cfg_step2", 1.3).eval()
    buf = io.BytesIO()
    obs1 = _dummy_obs(1)
    vel_valid = obs1["base_velocity_valid"].float()
    na1 = torch.randn(1, 20, 29)
    ns1 = torch.randn(1, 20, 204)
    args = (obs1["state"], vel_valid, obs1["command"],
            obs1["upper_reference"], obs1["pointmap"], obs1["depth_age"], na1, ns1)
    names = ["state", "velocity_valid", "command", "reference", "pointmap", "depth_age", "noise_action", "noise_state"]
    with torch.no_grad():
        pt_out = wrapper(*args).numpy()
        torch.onnx.export(wrapper, args, buf, opset_version=16,
                          input_names=names, output_names=["plan"])
        # Benchmark PyTorch CPU (2 threads)
        for _ in range(5):
            wrapper(*args)
        lat_pt = []
        for _ in range(25):
            t0 = time.perf_counter()
            wrapper(*args)
            lat_pt.append((time.perf_counter() - t0) * 1000.0)
        # Benchmark encoder only on CPU
        enc_lat = []
        for _ in range(50):
            t0 = time.perf_counter()
            model.pointmap_encoder(obs1["pointmap"], obs1["depth_age"])
            enc_lat.append((time.perf_counter() - t0) * 1000.0)
    raw_bytes = buf.getvalue()
    print("PASS onnx_export: size={:.2f} MiB, pt_cpu_2t_mean={:.2f} ms, enc_cpu_2t_mean={:.2f} ms".format(
        len(raw_bytes) / 2**20, float(np.mean(lat_pt)), float(np.mean(enc_lat))))
    if ort is not None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(raw_bytes, sess_options=opts, providers=["CPUExecutionProvider"])
        feed = {n: t.numpy() for n, t in zip(names, args)}
        ort_out = sess.run(["plan"], feed)[0]
        assert float(np.max(np.abs(pt_out - ort_out))) < 1e-4
        print("PASS ort_parity")
    print("ALL_B2_TESTS_PASS")


if __name__ == "__main__":
    main()
