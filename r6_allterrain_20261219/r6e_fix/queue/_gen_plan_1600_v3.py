import hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts')
import r6e_fix_sampler as fs
import r6e_fix_deploy_candidate_sampler as dcs
import train_r6e_fix_single_gpu as tr
def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
idx_p = Path('/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/dataset_index_v3/r6e_fix_merged_index.json')
out_d = Path('/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/cpu_audit/fusion_plus1600_v3')
index = json.loads(idx_p.read_text())
norm = json.loads(tr.NORM_PATH.read_text())
ds = tr.R6DDataset(index, 'train', norm)
pools = fs.build_r6e_fix_pools(ds, read_h5_extras=True)
ctx = dcs._load_dataset_context(ds, pools, merged_index=idx_p)
steps = 1600
bs = 64
ga = 2
seed = 20261223
audit, plan = dcs.make_deploy_candidate_batches(
    ds, pools, ctx,
    batch_size=bs, pair_ratio=0.5,
    num_batches=steps * ga, sampler_seed=seed + 101,
    skill_weights=tr.SKILL_WEIGHTS,
    max_repeat_per_window=8, max_global_repeat=12,
)
audit['sampler_mode'] = 'deploy_candidate'
audit['skill_weights'] = dict(tr.SKILL_WEIGHTS)
audit['grad_accum'] = ga
plan_sha = {k: _sha(plan[k]) for k in ('primary_ids', 'want_pair', 'episode_idx', 'anchor_tick')}
plan_p = out_d / 'standalone_sampling_plan.npz'
np.savez_compressed(plan_p, **plan)
cand_full = dcs._evaluate_plan(plan_p, pools=pools, ctx=ctx, key_sets=ctx['key_sets'], subset='full')
cand_new = dcs._evaluate_plan(plan_p, pools=pools, ctx=ctx, key_sets=ctx['key_sets'], subset='new')
gv = dcs.validate_deploy_vy0_acceptance_gates(
    init_from=Path('/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p10_s400_v2/student_final.pt'),
    expected_init_sha256='f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546',
    allow_legacy_init=False,
    pools=pools, audit=audit, ctx=ctx,
    cand_full=cand_full, cand_new=cand_new,
    max_repeat_per_window=8, max_global_repeat=12,
)
assert gv.get('passed') is True and gv.get('status') == 'DEPLOY_VY0_GATES_PASSED', gv
parity = {
    'status': 'DEPLOY_CANDIDATE_4ARRAY_PARITY_OK',
    'steps': steps, 'num_batches': steps * ga, 'batch_size': bs, 'seed': seed,
    'total_draws': int(len(plan['primary_ids'])),
    'merged_index': str(idx_p.resolve()),
    'sha256': plan_sha,
}
(out_d / 'deploy_candidate_plan_parity.json').write_text(json.dumps(parity, indent=2) + '\n')
(out_d / 'standalone_gate_verdict.json').write_text(json.dumps(gv, indent=2) + '\n')
audit['plan_array_sha256'] = plan_sha
audit['gate_verdict'] = gv
(out_d / 'standalone_sampling_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
print(json.dumps({'parity': parity, 'gate_status': gv['status'], 'max_cap': audit.get('max_repeat_capped_buckets'), 'max_glob': audit.get('max_repeat_global')}))
