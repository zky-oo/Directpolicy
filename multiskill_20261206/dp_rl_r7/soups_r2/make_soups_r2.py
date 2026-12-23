import json, sys
from pathlib import Path
import torch

for p in (
    '/data/g1_stairs_work/multiskill_20261206/scripts',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201',
    '/data/g1_stairs_work/g1_waist_d455_20261201',
    '/data/g1_stairs_work/g1_reference_continuity_20261121/src',
):
    if p not in sys.path:
        sys.path.insert(0, p)

from pointmap_student_runtime import run_standing_probe

OUT = Path('/data/g1_stairs_work/multiskill_20261206/dp_rl_r7/soups_r2')
S0 = Path('/data/g1_stairs_work/multiskill_20261206/dp_rl_r7/stage0_distill/stage0_final.pt')
IT025 = Path('/data/g1_stairs_work/multiskill_20261206/dp_rl_r7/stage2_rl/rl_iter025.pt')
IT150 = Path('/data/g1_stairs_work/multiskill_20261206/dp_rl_r7/stage2_rl/rl_iter150.pt')
IT175 = Path('/data/g1_stairs_work/multiskill_20261206/dp_rl_r7/stage2_rl/rl_iter175.pt')
PROBE_H5 = Path('/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5')

srcs = {
    's0': torch.load(S0, map_location='cpu'),
    'it025': torch.load(IT025, map_location='cpu'),
    'it150': torch.load(IT150, map_location='cpu'),
    'it175': torch.load(IT175, map_location='cpu'),
}

keys_ref = set(srcs['s0']['model'].keys())
for name, ck in srcs.items():
    assert set(ck['model'].keys()) == keys_ref, f'model key mismatch in {name}'
all_have_ema = all(isinstance(ck.get('ema'), dict) and set(ck['ema'].keys()) == keys_ref for ck in srcs.values())
print(f'all_have_ema={all_have_ema}', flush=True)

def interp_sd(weights, field):
    out = {}
    for k in srcs['s0'][field]:
        t0 = srcs['s0'][field][k]
        if t0.is_floating_point():
            acc = torch.zeros_like(t0, dtype=torch.float32)
            for sname, w in weights.items():
                acc.add_(srcs[sname][field][k].float(), alpha=w)
            out[k] = acc.to(dtype=t0.dtype)
        else:
            out[k] = t0.clone()
    return out

recipes = {
    'soup_s0_30_it150_40_it175_30': {'s0': 0.30, 'it150': 0.40, 'it175': 0.30},
    'soup_s0_25_it150_40_it175_35': {'s0': 0.25, 'it150': 0.40, 'it175': 0.35},
    'soup_s0_25_it025_25_it150_25_it175_25': {'s0': 0.25, 'it025': 0.25, 'it150': 0.25, 'it175': 0.25},
    'soup_it025_35_it150_35_it175_30': {'it025': 0.35, 'it150': 0.35, 'it175': 0.30},
}

probes = {}
base_meta = {k: v for k, v in srcs['s0'].items() if k not in ('model', 'ema', 'extra')}
for rname, wdict in recipes.items():
    ckpt = dict(base_meta)
    ckpt['model'] = interp_sd(wdict, 'model')
    ckpt['ema'] = interp_sd(wdict, 'ema') if all_have_ema else {k: v.clone() for k, v in ckpt['model'].items()}
    ckpt['extra'] = {'soup_recipe': wdict, 'all_have_ema': all_have_ema}
    out_pt = OUT / f'{rname}.pt'
    torch.save(ckpt, out_pt)
    sp = run_standing_probe(out_pt, PROBE_H5, device='cuda:0', cfg_scale=1.0, cfg_mode='off')
    probes[rname] = sp
    print(f'PROBE {rname}: {json.dumps(sp)}', flush=True)

(OUT / 'standing_probes.json').write_text(json.dumps(probes, indent=2) + '\n')
