"""Push-schedule assertions for B0-6 (plan v19 §5 C/D).

基线事实（本次逐位复核，勿再改述）:
  现网 `student_eval_v2_2_cmd_20261110/src/evaluation_bridge.py` 已对
  `teacher_recording_v2/heldout_scenes.json` 收录的场景做 step+delta_v 全等校验；
  该文件收录全部 40 条 seed1000 楼梯场景, 其 `scheduled_pushes` 与本次
  `teacher_push_map.json` 逐条完全一致（40/40）。
  ⇒ 「楼梯推扰计划无人校验」是**错误前提**。

本次新增（基线没有的部分）:
  1. applied / recovered 标记自洽断言;
  2. 教师配对来源的显式溯源（source sha256 + split）与**键集合覆盖校验**;
  3. 教师条目缺失时的 fail-closed（键集合与教师配对集必须完全一致）。

语义: 任一不符 ⇒ 抛 `PushConsistencyError` ⇒ case 失败 ⇒ 批次记 execution error
（fail-closed 停机, 不得只在报告里口头声明）。
"""
import json
from pathlib import Path


class PushConsistencyError(RuntimeError):
    """Raised when the student and teacher push schedules disagree."""


def episode_key(record):
    """Teacher pair record -> canonical episode key '<case>_env<NNN>'."""
    env = int(Path(record['episode']).stem.split('_')[1])
    return "%s_env%03d" % (record['case'], env)


def build_expected_map(pairs_path):
    """episode_id -> [{'step': int, 'delta_v': [x, y, z]}] from the teacher pair dump."""
    payload = json.loads(Path(pairs_path).read_text())
    out = {}
    for rec in payload:
        key = episode_key(rec)
        if key in out:
            raise ValueError('Duplicate teacher pair key: ' + key)
        out[key] = [
            {'step': int(p['step']), 'delta_v': [float(v) for v in p['delta_v']]}
            for p in rec.get('push_events') or []
        ]
    return out


def assert_map_coverage(expected_push_schedule, expected_keys, expected_count=None):
    """One-off check: the map key set must equal the teacher pairing set exactly.

    `expected_keys` is the set of episode ids the teacher pairing claims to cover.
    Missing or extra keys are configuration errors and are raised, not warned.
    """
    got = set(expected_push_schedule)
    want = set(expected_keys)
    if got != want:
        missing = sorted(want-got)
        extra = sorted(got-want)
        raise PushConsistencyError(
            'Teacher push map coverage mismatch: missing=%r extra=%r' % (missing, extra))
    if expected_count is not None and len(got) != int(expected_count):
        raise PushConsistencyError(
            'Teacher push map covers %d episodes, expected %d' % (len(got), int(expected_count)))
    return True


def check_case_coverage(episode_ids, expected_push_schedule):
    """A case is either fully covered by the teacher map or not covered at all.

    Partial coverage is a configuration error (fail-closed): the teacher pairing
    was built per case, so a half-covered case means the map and the run disagree.
    """
    covered = [eid for eid in episode_ids if eid in expected_push_schedule]
    if covered and len(covered) != len(episode_ids):
        raise PushConsistencyError(
            'Partial teacher push coverage for case: covered=%r all=%r'
            % (sorted(covered), sorted(episode_ids)))
    return covered


def normalize(events):
    return [{'step': int(p['step']), 'delta_v': [float(v) for v in p['delta_v']]} for p in events or []]


def assert_push_schedule(episode_id, scheduled, expected, delta_tol=0.0):
    got = normalize(scheduled)
    want = normalize(expected)
    if len(got) != len(want):
        raise PushConsistencyError(
            f'{episode_id}: push count {len(got)} != teacher {len(want)}: {got} vs {want}')
    for g, w in zip(got, want):
        if g['step'] != w['step']:
            raise PushConsistencyError(
                f"{episode_id}: push step {g['step']} != teacher {w['step']}")
        for axis, (gv, wv) in enumerate(zip(g['delta_v'], w['delta_v'])):
            if abs(gv - wv) > delta_tol:
                raise PushConsistencyError(
                    f'{episode_id}: push delta_v[{axis}] {gv!r} != teacher {wv!r} (tol={delta_tol})')
    return True


def assert_push_flags(episode_id, events):
    for p in events or []:
        if 'applied' not in p:
            raise PushConsistencyError(f"{episode_id}: push event without 'applied' flag")
        applied = bool(p['applied'])
        recovered = p.get('recovered')
        if not applied and recovered is not None:
            raise PushConsistencyError(
                f'{episode_id}: push not applied but recovered={recovered!r}')
        if applied and recovered is None:
            raise PushConsistencyError(f'{episode_id}: push applied but recovered is None')
    return True
