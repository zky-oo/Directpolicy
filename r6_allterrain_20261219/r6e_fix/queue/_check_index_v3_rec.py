import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, '/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts')
import train_r6e_fix_single_gpu as tr
import r6e_fix_sampler as fs
idx = json.loads(Path('/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/dataset_index_v3/r6e_fix_merged_index.json').read_text())
new_idx = json.loads(Path('/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/dataset_index_v3/r6e_fix_index.json').read_text())
idx_sum = json.loads(Path('/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/dataset_index_v3/r6e_fix_index_summary.json').read_text())
forb = tr.parse_seed_spec('61221101..61221107,61222101..61222107,61223101..61223107,61224101..61224107,61225101..61225107')
tr.validate_index_exclusions(idx, probe_h5=Path('/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5'), expected_split='train', forbidden_eval_seeds=forb, merged_index_path=Path('/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/dataset_index_v3/r6e_fix_merged_index.json'))
norm = json.loads(tr.NORM_PATH.read_text())
ds = tr.R6DDataset(idx, 'train', norm)
paths = [str(Path(r['h5_path']).resolve()) for r in ds.episodes]
assert len(paths) == len(set(paths)) == len(idx)
new_paths = {str(Path(r['h5_path']).resolve()) for r in new_idx.values()}
loaded_new = [r for r in ds.episodes if str(Path(r['h5_path']).resolve()) in new_paths]
assert len(loaded_new) == len(new_paths)
assert all(fs._is_new_group(str(r.get('source_group', ''))) for r in loaded_new)
dirs_loaded = sorted({str(Path(r['h5_path']).resolve().parent.name) for r in loaded_new})
roots = ['/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/datasets', '/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/datasets_vy0_inc', '/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/datasets_lowg_supp']
dirs_expected = sorted(p.name for root in roots for p in Path(root).iterdir() if p.is_dir() and (p / 'summary.json').is_file() and len(json.loads((p / 'summary.json').read_text()).get('episodes', [])) > 0)
assert dirs_loaded == dirs_expected, (dirs_loaded, dirs_expected)
out = {
    'status': 'INDEX_V3_REAL_R6DDATASET_RECOGNITION_OK',
    'merged_episodes_loaded': len(ds.episodes),
    'new_r6e_fix_episodes_loaded': len(loaded_new),
    'dirs_recognized_count': len(dirs_loaded),
    'dirs_recognized': dirs_loaded,
    'new_r6e_fix_by_terrain': dict(Counter(r['terrain'] for r in loaded_new)),
    'duplicate_paths': 0,
    'terrain_seed_strict_check_passed': True,
    'forbidden_eval_seeds_count': len(forb),
    'max_errors': idx_sum.get('r6e_fix_max_errors', {}),
}
Path('/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/dataset_index_v3/dataset_recognition_check.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
