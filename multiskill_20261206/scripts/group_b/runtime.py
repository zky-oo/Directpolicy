"""Keep every Group B entry point inside the data-mount runtime."""
import os
from pathlib import Path

BASE = Path("/data/g1_stairs_work")
PATH_VARS = ("TMPDIR", "TEMP", "TMP", "TORCH_HOME", "WARP_CACHE_DIR", "XDG_CACHE_HOME",
             "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH", "TRITON_CACHE_DIR")


def require_runtime():
    for key in PATH_VARS:
        value = Path(os.environ.get(key, ".")).resolve()
        area = BASE / ("tmp" if key in {"TMPDIR", "TEMP", "TMP"} else "cache")
        if value != area and area not in value.parents:
            raise SystemExit(f"{key} is outside {area}; invoke through scripts/group_b/run.sh")
