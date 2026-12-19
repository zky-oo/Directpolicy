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
from route1_guard import disk_guard
from pointmap_cmdcfg_v3 import (
    ARCH,
    POINTMAP_SHAPE,
    PointMapCommandCFGDenoiserV3 as PointMapCommandCFGDenoiser,

    TwoPassPointMapCmdCFGv3 as TwoPassPointMapCmdCFG,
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


def main():
    disk_guard()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(20261209)
    torch.backends.mha.set_fastpath_enabled(False)

    model = PointMapCommandCFGDenoiser.from_v1_backbone().cuda().eval()
    obs = {k:v.cuda() for k,v in _dummy_obs().items()}
    tokens, scan = model.encode_pointmap_with_hscan(obs)
    assert tokens.shape == (2,144,512) and scan.shape == (2,16,10)
    torch.nn.functional.smooth_l1_loss(scan, torch.randn_like(scan), beta=.05).backward()
    grad = model.pointmap_encoder.trunk[0].weight.grad.norm().item()
    assert grad > 0 and np.isfinite(grad)
    print("Shapes, v1 backbone load, hscan trunk gradient passed", grad)
    model.zero_grad(set_to_none=True)
    # 3. Forward shapes
    B = 2
    obs = {k:v.cuda() for k,v in _dummy_obs(B).items()}
    noisy_a = torch.randn(B, 20, 29, device="cuda")
    noisy_s = torch.randn(B, 20, 204, device="cuda")
    t = torch.full((B, 20), 99, dtype=torch.long, device="cuda")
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
    diffusion = Diffusion(torch.device("cuda"), schedule="cosine_zero_snr_v2", num_steps=100)
    null_flag = torch.zeros(B, 10, dtype=torch.bool, device="cuda")
    mod_cmd = dict(obs, command=obs["command"] + 5.0, command_valid=null_flag)
    with torch.no_grad():
        o1 = model(dict(obs, command_valid=null_flag), noisy_a, noisy_s, t, t)
        o2 = model(mod_cmd, noisy_a, noisy_s, t, t)
        null_indep = max((x - y).abs().max().item() for x, y in zip(o1, o2))
        assert null_indep == 0.0, null_indep

        off = TwoPassPointMapCmdCFG(model, diffusion, "off", 1.0).cuda().eval()
        base = off.denoise(obs, noisy_a, noisy_s)
        parity = {}
        for mode in ("cfg_step1", "cfg_step2", "cfg_both"):
            wrapped = TwoPassPointMapCmdCFG(model, diffusion, mode, 1.0).cuda().eval()
            out = wrapped.denoise(obs, noisy_a, noisy_s)
            parity[mode] = max((x - y).abs().max().item() for x, y in zip(out, base))
            assert parity[mode] <= 1e-5, (mode, parity[mode])
    print("PASS gate4b_parity: null_indep={}, parity={}".format(null_indep, parity))

    model.eval().requires_grad_(False)
    wrapper = TwoPassPointMapCmdCFG(model, diffusion, "cfg_step2", 1.25).cuda().eval()
    args = tuple(obs[k][:1] for k in ("state","base_velocity_valid","command","upper_reference","pointmap","depth_age")) + (noisy_a[:1], noisy_s[:1])
    def fail(*args):
        raise AssertionError("decoder invoked during inference")
    model.height_scan_decoder.register_forward_pre_hook(fail)
    buf = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(wrapper.cpu(), tuple(x.cpu() for x in args), buf, opset_version=16)
    graph = onnx.load_model_from_string(buf.getvalue())
    onnx.checker.check_model(graph)
    names = [x.name for x in graph.graph.initializer] + [name for n in graph.graph.node for name in (n.name, *n.input, *n.output)]
    assert all("height_scan" not in name.lower() for name in names)
    assert all(n.op_type != "Resize" for n in graph.graph.node)
    print("ONNX decoder-free, ALL_V3_TESTS_PASS")


if __name__ == "__main__":
    main()
