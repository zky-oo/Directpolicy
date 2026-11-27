"""Receipts for component verification and the separate functional launch gate."""
import hashlib
import json
import math
from pathlib import Path


def source_manifest(source):
    source = Path(source)
    return {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(source.rglob('*.py'))}


def require_preflight(receipt, source):
    if receipt.get('kind') != 'zkydp_v2_component_checks' or receipt.get('passed') is not True:
        raise ValueError('Run v2 component preflight first')
    if receipt.get('tests_run', 0) < 1 or receipt.get('skipped', 1) or receipt.get('failures', 1) or receipt.get('errors', 1):
        raise ValueError('Component checks contain missing, failed or skipped tests')
    if receipt.get('source_sha256') != source_manifest(source):
        raise ValueError('Source changed after component checks')


def require_functional_gate(receipt, source, manifest_hash, norm_hash, manifest):
    if receipt.get('kind') != 'trained_policy_functional_gate_v2' or receipt.get('split') != 'val':
        raise ValueError('Expected a trained v2 validation functional gate')
    if receipt.get('source_sha256') != source_manifest(source):
        raise ValueError('Functional gate was run against different code')
    if receipt.get('manifest_sha256') != manifest_hash or receipt.get('normalizer_sha256') != norm_hash:
        raise ValueError('Functional gate uses different data')
    ids = {r['episode_id'] for r in manifest['episodes'] if r['split'] == 'val' and r['terrain'] == 'flat'}
    rows = receipt.get('episodes', [])
    if len(rows) < 4 or len({r['episode_id'] for r in rows}) != len(rows):
        raise ValueError('Functional gate needs at least four distinct flat validation episodes')
    for row in rows:
        if row['episode_id'] not in ids or row.get('success') != 1 or row.get('status') != 'completed':
            raise ValueError('A required flat validation episode did not pass')
        if row.get('frames', 0) < 1000 or row.get('survived_20s') is not True:
            raise ValueError('Functional gate must finish the entire 20 seconds')
        if row.get('teacher_action_steps') != 0 or row.get('history_initialization') != 'sensor_hold':
            raise ValueError('Functional gate must use student-only control')
        if row.get('controller', {}).get('student_steps', 0) < 900:
            raise ValueError('Functional gate must actually run student control for the episode')
        if row.get('checkpoint_format') != 'zkydp_joint_v2_cmd' or not row.get('checkpoint_sha256'):
            raise ValueError('Functional gate is not a trained v2 EMA checkpoint')
        excess = row.get('actual_joint_limit_excess_deg', math.inf)
        if not math.isfinite(excess) or not 0 <= excess <= 10:
            raise ValueError('Actual joint limit tolerance was exceeded')
        phases = row.get('flat_command_tracking', [])
        if len(phases) != 5 or not all(p.get('tracked') is True for p in phases):
            raise ValueError('All five flat command segments must track')
        targets = [p.get('target', []) for p in phases]
        if not all(len(t)==3 and all(math.isfinite(x) for x in t) for t in targets):
            raise ValueError('Functional gate needs physical command targets')
        types = {(1 if t[0]>0 else -1 if t[0]<0 else 0, bool(t[2])) for t in targets}
        if types != {(0,False),(1,False),(-1,False),(0,True),(1,True)}:
            raise ValueError('Missing stand, forward, backward or either turn mode')
    if len({r['checkpoint_sha256'] for r in rows}) != 1:
        raise ValueError('Do not combine different policies to pass the launch gate')
    if receipt.get('passed') is not True:
        raise ValueError('Functional gate was not marked passed')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
    temporary.replace(path)
