"""Run the frozen v2 recorder with an extended flat lead-in."""
from dataclasses import replace
from pathlib import Path
import sys


V2 = Path(__file__).resolve().parent.parent / 'teacher_recording_v2'
sys.path.insert(0, str(V2))
import record_episodes


original_configure = record_episodes.core.configure


def configure(ckpt, args):
    if args.push:
        raise ValueError('The approach pilot uses no push disturbances')
    cfg = original_configure(ckpt, args)
    terrain = cfg.terrain.terrain_term
    spawn = replace(terrain.spawn, xy_offset_terrain_mask=[],
                    xy_offset_range_x_masked=[-.70, -.62],
                    xy_offset_range_y_masked=[-.04, .04],
                    query_terrain_height=True, use_grid_sampling=False)
    terrain = replace(terrain, platform_size=3.1, spawn=spawn)
    return replace(cfg, terrain=replace(cfg.terrain, terrain_term=terrain))


if __name__ == '__main__':
    record_episodes.core.configure = configure
    record_episodes.main()
