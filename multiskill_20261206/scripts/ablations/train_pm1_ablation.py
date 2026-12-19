"""1-Frame PointMap ablation trainer (identical architecture/tokens, latest frame replicated across all 4 slots)."""
from __future__ import annotations
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_dp_ddp_r5 as base

_orig_build = base.build_pointmaps_on_gpu

def _build_1frame(batch: dict, augment: bool = False) -> dict:
    out = _orig_build(batch, augment=augment)
    pm = out['obs']['pointmap']
    age = out['obs']['depth_age']
    out['obs']['pointmap'] = pm[:, -1:].expand(-1, pm.shape[1], -1, -1, -1).contiguous()
    out['obs']['depth_age'] = age[:, -1:].expand(-1, age.shape[1]).contiguous()
    return out

base.build_pointmaps_on_gpu = _build_1frame

if __name__ == '__main__':
    base.main()
