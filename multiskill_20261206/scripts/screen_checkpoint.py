"""Extended checkpoint screener supporting Wave 2 terrains (gap, low_platforms, low_platforms_single)."""
from __future__ import annotations

import argparse
from dataclasses import replace
import pathlib
from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def main() -> None:
    if '--checkpoint' in sys.argv:
        idx = sys.argv.index('--checkpoint')
        ckpt_override = Path(sys.argv[idx + 1]).resolve()
        del sys.argv[idx : idx + 2]
        orig_glob = pathlib.Path.glob

        def patched_glob(self, pattern):
            if pattern == '*/model_74998.pt' and 'rpl_training/data/models' in str(self):
                return iter([ckpt_override])
            return orig_glob(self, pattern)

        pathlib.Path.glob = patched_glob

    from wave2_presets import install_wave2_terrains
    install_wave2_terrains()

    sys.path.insert(0, '/data/g1_stairs_work/ref_runtime/reference/teacher_screening')
    orig_add = argparse.ArgumentParser.add_argument

    def patched_add(self, *args, **kwargs):
        if args and args[0] == '--terrain' and 'choices' in kwargs:
            kwargs['choices'] = list(kwargs['choices']) + ['gap', 'low_platforms', 'low_platforms_single']
        return orig_add(self, *args, **kwargs)

    argparse.ArgumentParser.add_argument = patched_add
    import screen_teachers

    orig_configure = screen_teachers.configure

    def patched_configure(ckpt, args):
        cfg = orig_configure(ckpt, args)
        tt = cfg.terrain.terrain_term
        if args.terrain == 'gap':
            cfg = replace(
                cfg,
                terrain=replace(
                    cfg.terrain,
                    terrain_term=replace(
                        tt,
                        gap_size_max=0.60,
                        gap_depth_range=[0.4, 1.0],
                        raw_base_height_terrain_mask=['gap'],
                        spawn=replace(tt.spawn, xy_offset_range=0.05, xy_offset_terrain_mask=[]),
                    ),
                ),
            )
        elif args.terrain in ('low_platforms', 'low_platforms_single'):
            cfg = replace(
                cfg,
                terrain=replace(
                    cfg.terrain,
                    terrain_term=replace(
                        tt,
                        spacing_size=1.0,
                        raw_base_height_terrain_mask=[],
                        spawn=replace(tt.spawn, xy_offset_range=0.20, xy_offset_terrain_mask=[]),
                    ),
                ),
            )
        return cfg

    screen_teachers.configure = patched_configure
    screen_teachers.main()


if __name__ == '__main__':
    main()
