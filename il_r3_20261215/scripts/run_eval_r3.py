"""R3 isolated launcher for eval_r2.py: injects R3/R2 script dirs after stage3_env and runs eval_r2 as __main__."""
from __future__ import annotations

from pathlib import Path
import runpy
import sys

R3_SCRIPTS = Path('/data/g1_stairs_work/il_r3_20261215/scripts')
R2_SCRIPTS = Path('/data/g1_stairs_work/il_r2_20261215/scripts')
for p in (str(R2_SCRIPTS), str(R3_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

EVAL_R2 = R2_SCRIPTS / 'eval_r2.py'
sys.argv = [str(EVAL_R2), *sys.argv[1:]]
runpy.run_path(str(EVAL_R2), run_name='__main__')
