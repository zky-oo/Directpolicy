"""Export clean_stairs_v4_weights two-pass DDIM rollout to ONNX with external normal draws."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from checkpoint_io import file_sha256, load_policy
from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON

ROOT = Path('/var/tmp/g1_reference_continuity_20261121')
HERE = Path('/var/tmp/g1_head_stairs_20261127')
WEIGHTS = HERE / 'clean_stairs_v4_weights'
NORM = Path('/var/tmp/g1_hardware_dp_20261123/normalizer.json')


class TwoPass(torch.nn.Module):
    def __init__(self, model, diffusion):
        super().__init__()
        self.model = model
        self.register_buffer('high', torch.full((1, HORIZON), 99, dtype=torch.long))
        self.register_buffer('middle', torch.full((1, HORIZON), 49, dtype=torch.long))
        alpha = diffusion.alpha_bar[49].item()
        self.clean_scale = alpha ** .5
        self.noise_scale = (1 - alpha) ** .5

    def forward(self, state, velocity_valid, command, reference, depth, mask, age, noise_action, noise_state):
        obs = dict(state=state, base_velocity_valid=velocity_valid, command=command, upper_reference=reference,
                   depth=depth, depth_valid=mask, depth_age=age)
        features = self.model.encode_depth(obs)
        a, s, _ = self.model(obs, noise_action, noise_state, self.high, self.high, depth_condition=features)
        a, _, _ = self.model(obs, a * self.clean_scale + noise_action * self.noise_scale,
                             s * self.clean_scale + noise_state * self.noise_scale,
                             self.middle, self.middle, depth_condition=features)
        return a[:, :4]


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    protocol = WEIGHTS / 'training_manifest.json'
    manifest = json.loads(protocol.read_text())
    completed = json.loads((WEIGHTS / 'completed.json').read_text())
    pin = completed['checkpoint_sha256']
    assert manifest['controller'] == 'fresh_ddim2_overlap_50hz'
    assert manifest['deployment_reference_sha256'] == file_sha256(ROOT / 'reference_pose.json')
    assert manifest['normalizer_sha256'] == file_sha256(NORM)
    assert manifest['training_policy_sha256'] == file_sha256(ROOT / 'src/policy.py')
    ckpt = WEIGHTS / 'student_final.pt'
    assert file_sha256(ckpt) == pin
    model, diff, info = load_policy(ckpt, NORM, 'cpu', manifest_path=protocol)
    assert info['checkpoint_sha256'] == pin
    sampler = TwoPass(model.eval(), diff).eval()
    names = ('state', 'velocity_valid', 'command', 'reference', 'depth', 'mask', 'age', 'noise_action', 'noise_state')
    shapes = ((1, 10, 114), (1, 10), (1, 10, 3), (1, 10, 15), (1, 4, 1, 54, 96), (1, 4, 1, 54, 96), (1, 4),
              (1, HORIZON, ACTION_DIM), (1, HORIZON, CONTINUOUS_DIM))
    generator = torch.Generator().manual_seed(9702)
    inputs = [torch.randn(s, generator=generator) for s in shapes]
    inputs[1] = (inputs[1] > 0).float()
    inputs[5] = (inputs[5] > 0).float()
    inputs[6] = torch.tensor([[.14, .107, .073, .04]])
    inputs[3][..., -1] = 1.
    with torch.no_grad():
        expected = sampler(*inputs).numpy()
        assert isinstance(model.depth[12], torch.nn.AdaptiveAvgPool2d)
        model.depth[12] = torch.nn.AvgPool2d((2, 1), stride=1)
        np.testing.assert_allclose(sampler(*inputs).numpy(), expected, atol=2e-6, rtol=2e-6)
        torch.onnx.export(sampler, tuple(inputs), str(out / 'policy.onnx'), input_names=list(names),
                          output_names=['plan'], opset_version=16, do_constant_folding=True, dynamo=False)
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(out / 'policy.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
    batch = {k: v.numpy() for k, v in zip(names, inputs)}
    np.testing.assert_allclose(session.run(['plan'], batch)[0], expected, atol=2e-5, rtol=2e-5)
    np.savez(out / 'reference_inference.npz', **batch, plan=expected)
    (out / 'export.json').write_text(json.dumps(dict(
        weights_sha256=pin,
        onnx_sha256=file_sha256(out / 'policy.onnx'),
        normalizer_sha256=file_sha256(NORM),
        reference_sha256=manifest['deployment_reference_sha256'],
        training_manifest_sha256=file_sha256(protocol),
        replan_hz=50,
        action_hz=50,
    ), indent=2) + '\n')
    print((out / 'export.json').read_text(), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
