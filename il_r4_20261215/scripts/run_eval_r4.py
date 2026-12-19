"""R4 isolated deterministic launcher for eval_r2.py: enables deterministic PyTorch before eval_r2 runs."""
from __future__ import annotations

from pathlib import Path
import runpy
import sys

R4_SCRIPTS = Path('/data/g1_stairs_work/il_r4_20261215/scripts')
R3_SCRIPTS = Path('/data/g1_stairs_work/il_r3_20261215/scripts')
R2_SCRIPTS = Path('/data/g1_stairs_work/il_r2_20261215/scripts')
for p in (
    '/data/g1_stairs_work/multiskill_20261206/scripts',
    '/data/g1_stairs_work/g1_waist_d455_20261201',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201',
    '/data/g1_stairs_work/ref_runtime/reference/teacher_screening',
    '/data/g1_stairs_work/ref_runtime/reference/teacher_recording_v2',
    '/data/g1_stairs_work/ref_runtime',
    '/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma',
    str(R2_SCRIPTS),
    str(R3_SCRIPTS),
    str(R4_SCRIPTS),
):
    if p not in sys.path:
        sys.path.insert(0, p)

# Import isaacgym (via screen_teachers) before torch when running eval; enable deterministic kernels if CUDA/torch loaded.
if '--cpu-only' not in sys.argv:
    try:
        import isaacgym  # noqa: F401
    except Exception:
        pass
    import torch

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

EVAL_R2 = R2_SCRIPTS / 'eval_r2.py'
sys.argv = [str(EVAL_R2), *sys.argv[1:]]
runpy.run_path(str(EVAL_R2), run_name='__main__')
