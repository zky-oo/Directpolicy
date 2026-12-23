"""Verify old-input invariance and ONNX parity with a v1b EMA warm start."""
import argparse
import sys
import tempfile

if '--onnx' not in sys.argv:
    import isaacgym  # before torch on hsgym
import torch

import test_heightmap_model as legacy
from heightmap_cmdcfg import HeightmapCommandCFGDenoiser, TwoPassHeightmapCmdCFG
from heightmap_cmdcfg import load_heightmap_cmdcfg_policy
from step4_support import space

HERE = legacy.HERE


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--onnx', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    base = HERE / 'waist_hm_v1b_weights'
    baseline, diffusion, _ = load_heightmap_cmdcfg_policy(
        base / 'student_final.pt', legacy.NORMALIZER, 'cpu', base / 'training_manifest.json')
    assert baseline.history_window == 10 and 'history_window' not in baseline.model_config
    model = HeightmapCommandCFGDenoiser(**dict(baseline.model_config, history_window=4)).eval()
    model.load_state_dict(baseline.state_dict(), strict=True)
    assert tuple(model.history_pos_embed.shape) == (1, 10, 512)
    assert torch.equal(model.history_pos_embed[:, -4:], baseline.history_pos_embed[:, -4:])
    del baseline
    fixtures = legacy.fixture()
    obs = legacy.observations(fixtures)
    changed = dict(obs)
    rng = torch.Generator().manual_seed(804)
    for key in ('state', 'command', 'base_velocity_valid', 'upper_reference'):
        changed[key] = obs[key].clone()
        oldest = changed[key][:, :6]
        oldest.copy_(torch.randn(oldest.shape, generator=rng) * 1e6)
    t = torch.full((1, 20), 49)
    flags = torch.tensor([[True, False] * 5])
    flipped = flags.clone()
    flipped[:, :6] = ~flipped[:, :6]
    for original, modified in ((obs, changed), (dict(obs, command_valid=flags),
                                                dict(changed, command_valid=flipped))):
        first = model(original, *fixtures[-2:], t, t)
        second = model(modified, *fixtures[-2:], t, t)
        deltas = [(a - b).abs().max().item() for a, b in zip(first, second)]
        assert deltas == [0., 0., 0.], deltas
        print('action/state/contact max_abs_diff:', deltas)
    guided = TwoPassHeightmapCmdCFG(model, diffusion, 'cfg_step2', 1.2).eval()
    reference = guided(*fixtures)
    assert reference.shape == (1, 4, 29) and reference.isfinite().all()
    assert torch.equal(reference, guided(*(changed[key] for key in
                                          ('state', 'base_velocity_valid', 'command',
                                           'upper_reference', 'heightmap')), *fixtures[-2:]))
    print('Strict H=10 load and H=4 two-pass invariance: PASS')
    if args.onnx:
        import numpy as np
        import onnx
        import onnxruntime as ort

        space(224 * 2**20)
        with tempfile.TemporaryDirectory(dir=HERE, prefix='h4_onnx_') as folder:
            path = folder + '/policy.onnx'
            torch.onnx.export(guided, fixtures, path, input_names=list(legacy.INPUTS),
                              output_names=['action'], opset_version=17, dynamo=False,
                              external_data=False)
            onnx.checker.check_model(path)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            session = ort.InferenceSession(path, sess_options=options,
                                           providers=['CPUExecutionProvider'])
            assert [item.name for item in session.get_inputs()] == list(legacy.INPUTS)
            assert session.get_inputs()[0].shape == [1, 10, 114]
            actual, = session.run(['action'], dict(zip(legacy.INPUTS, (x.numpy() for x in fixtures))))
            error = float(np.max(np.abs(actual - reference.numpy())))
            assert actual.shape == (1, 4, 29) and error <= 1e-5, error
            print('H=4 ONNX CPUExecutionProvider max_abs_error:', error)
        space()


if __name__ == '__main__':
    main()
