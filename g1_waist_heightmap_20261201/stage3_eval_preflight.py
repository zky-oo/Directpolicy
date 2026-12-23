"""Check the simulator wiring using warm-start weights without saving a checkpoint."""
import argparse
import sys
import tempfile
from pathlib import Path

import eval_waist_hm as ev
import heightmap_cmdcfg as hm
from fit_waist_hm_v1 import BASE


def warm_start(path, normalizer, device, manifest):
    model = hm.HeightmapCommandCFGDenoiser.from_waist_v2(path).to(device).eval().requires_grad_(False)
    return model, hm.Diffusion(device, **hm.SCHEDULE), dict(checkpoint_sha256='warm-start-preflight')


ev.checkpoint = lambda: (BASE, None, 'warm-start-preflight', {})
ev.load_heightmap_cmdcfg_policy = warm_start
suite = sys.argv[1] if len(sys.argv) > 1 else 'A'
with tempfile.TemporaryDirectory(dir=ev.HERE / 'stage3_runtime', prefix='preflight_') as work:
    output = Path(work) / 'result.json'
    ev.worker(argparse.Namespace(suite=suite, variant='off', seed=501, batch=0,
                                 num_envs=3 if suite == 'A' else 4, output=output))
    output.replace(ev.HERE / 'stage3_runtime' / ('warm_start_{}.json'.format(suite)))
