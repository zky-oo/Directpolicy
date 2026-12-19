"""Optional next-round audited collection hook & offline extractor (leaves collect_il2_online.py untouched).

In live branch / compact mode (--r2-hook collect_il2_audited --r2-compact-hook), wraps
collect_il2_online.OnlineCollector without modifying it and emits a standalone
`il2_substep_audit.json` alongside `il2_manifest.json`. Records for every branch
(accepted and rejected):
  - 500 Hz substep execution & torque-flip audit (`audit_effective_substep_window`)
  - `final_progress_from_origin_m` and `max_lateral_from_initial_m`
  - code / harness / weight SHA-256 hashes
  - explicit rejection reasons, missing audit items, and `qualified_for_training` status
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_il2_substeps import (
    _as_source_mapping,
    _scalar_int,
    _stack_field,
    audit_effective_substep_window,
)
from collect_il2_windows import HORIZON

SHADOW_TEACHER = True


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _meta_scalar_str(meta: dict[str, Any], key: str) -> str | None:
    if key not in meta or meta[key] is None:
        return None
    val = meta[key]
    arr = np.asarray(val)
    if arr.size == 1:
        val = arr.reshape(()).item()
    return str(val)


def _meta_scalar_int_opt(meta: dict[str, Any], key: str) -> int | None:
    if key not in meta or meta[key] is None:
        return None
    return _scalar_int(meta[key], key)


def extract_trajectory_envelope(source: Any, eid: int) -> dict[str, Any]:
    """Extract `final_progress_from_origin_m` and `max_lateral_from_initial_m` for env `eid`, truncated before first termination."""
    rows, meta = _as_source_mapping(source)
    if eid < 0:
        raise ValueError(f'Negative eid: {eid}')

    post_all = _stack_field(rows, 'post_root')
    live_all = _stack_field(rows, 'live')
    if post_all.ndim != 3 or post_all.shape[2] < 2:
        raise ValueError(f'Invalid post_root shape: {post_all.shape}')
    if live_all.shape != post_all.shape[:2]:
        raise ValueError(f'Invalid live shape {live_all.shape}, expected {post_all.shape[:2]}')
    if eid >= post_all.shape[1]:
        raise ValueError(f'Env id {eid} out of range for post_root N={post_all.shape[1]}')

    if 'origins' not in meta:
        raise ValueError('Missing required metadata field: origins')
    if 'initial' not in meta:
        raise ValueError('Missing required metadata field: initial')

    origins = np.asarray(meta['origins'], dtype=np.float64)
    initial = np.asarray(meta['initial'], dtype=np.float64)
    if origins.ndim != 2 or eid >= origins.shape[0] or origins.shape[1] < 1:
        raise ValueError(f'Invalid origins shape {origins.shape} for eid={eid}')
    if initial.ndim != 2 or eid >= initial.shape[0] or initial.shape[1] < 2:
        raise ValueError(f'Invalid initial shape {initial.shape} for eid={eid}')

    live_e = np.asarray(live_all[:, eid], dtype=bool)
    end_idx = int(np.flatnonzero(~live_e)[0]) if (~live_e).any() else int(len(live_e))
    if end_idx <= 0:
        raise ValueError(f'No live ticks before termination for env {eid}')

    post = np.asarray(post_all[:end_idx, eid, :2], dtype=np.float64)
    if not np.isfinite(post).all():
        raise ValueError(f'Nonfinite post_root[:{end_idx}, {eid}, :2]')
    if not np.isfinite(origins[eid, 0]) or not np.isfinite(initial[eid, 1]):
        raise ValueError(f'Nonfinite origins/initial for eid={eid}')

    final_progress = float(post[-1, 0] - origins[eid, 0])
    max_lateral = float(np.max(np.abs(post[:, 1] - initial[eid, 1])))
    return {
        'live_tick_count': end_idx,
        'final_progress_from_origin_m': round(final_progress, 6),
        'max_lateral_from_initial_m': round(max_lateral, 6),
    }


def collect_code_hashes(meta: dict[str, Any], manifest: dict[str, Any] | None = None) -> dict[str, str | None]:
    mmeta = (manifest or {}).get('metadata', {})
    return {
        'collect_il2_audited_sha256': _sha256_file(Path(__file__)),
        'collect_il2_online_sha256': _sha256_file(SCRIPTS_DIR / 'collect_il2_online.py'),
        'collect_il2_windows_sha256': _sha256_file(SCRIPTS_DIR / 'collect_il2_windows.py'),
        'audit_il2_substeps_sha256': _sha256_file(SCRIPTS_DIR / 'audit_il2_substeps.py'),
        'harness_source_sha256': mmeta.get('harness_source_sha256') or _meta_scalar_str(meta, 'source_sha256'),
        'manifest_collection_hook_sha256': mmeta.get('collection_hook_sha256'),
        'baseline_sha256': mmeta.get('baseline_sha256'),
        'teacher_sha256': mmeta.get('teacher_sha256'),
        'normalizer_sha256': mmeta.get('normalizer_sha256'),
    }


def _infer_branches_from_source(meta: dict[str, Any], rows: dict[str, Any], eids: list[int] | None = None) -> dict[int, dict[str, Any]]:
    if 'start_switch' not in meta:
        raise ValueError('Cannot infer branches without start_switch metadata')
    sw = np.asarray(meta['start_switch'], dtype=np.int64)
    total_ticks = len(_stack_field(rows, 'step')) if 'step' in rows else None
    out: dict[int, dict[str, Any]] = {}
    targets = eids if eids is not None else [int(i) for i in range(len(sw)) if int(sw[i]) >= 0 and (total_ticks is None or int(sw[i]) < total_ticks)]
    for eid in targets:
        out[int(eid)] = {'start_tick': int(sw[eid]), 'kind': None}
    return out


def build_audited_branch_report(
    source: Any,
    *,
    branches: dict[int, dict[str, Any]] | None = None,
    manifest: dict[str, Any] | Path | None = None,
    compact_hook: bool | None = None,
    horizon: int = HORIZON,
    mode: str = 'branch',
    eids: list[int] | None = None,
) -> dict[str, Any]:
    """Build standalone substep + envelope audit report for every planned branch (accepted & rejected)."""
    rows, meta = _as_source_mapping(source)
    manifest_obj: dict[str, Any] | None
    if isinstance(manifest, (str, Path)):
        manifest_obj = json.loads(Path(manifest).read_text())
    else:
        manifest_obj = manifest

    if branches is None:
        branch_map = _infer_branches_from_source(meta, rows, eids=eids)
    else:
        branch_map = {int(k): dict(v) for k, v in sorted(branches.items()) if eids is None or int(k) in eids}

    mmeta = (manifest_obj or {}).get('metadata', {})
    mwindows = (manifest_obj or {}).get('windows', {})

    branch_reports: dict[str, Any] = {}
    accepted_count = 0
    rejected_count = 0
    substep_passed_count = 0
    substep_failed_count = 0
    missing_envelope_count = 0
    audit_complete_count = 0

    for eid in sorted(branch_map):
        binfo = branch_map[eid]
        start_tick = int(binfo['start_tick'])
        win_entry = mwindows.get(str(eid)) if manifest_obj is not None else None

        missing_items: list[str] = []
        non_qual_reasons: list[str] = ['pending_review']

        if manifest_obj is None:
            manifest_accepted: bool | None = None
            manifest_rejection: str | None = None
            missing_items.append('il2_manifest')
            non_qual_reasons.append('no_il2_manifest')
        elif win_entry is None:
            manifest_accepted = False
            manifest_rejection = 'missing_manifest_window_entry'
            missing_items.append('manifest_window_entry')
            non_qual_reasons.append('missing_manifest_window_entry')
        else:
            manifest_accepted = bool(win_entry.get('accepted', False))
            manifest_rejection = None if manifest_accepted else str(win_entry.get('rejection') or 'rejected_without_reason')
            if manifest_accepted:
                accepted_count += 1
            else:
                rejected_count += 1
                non_qual_reasons.append(f'manifest_rejected:{manifest_rejection}')

        substep_audit: dict[str, Any] | None = None
        substep_error: str | None = None
        try:
            substep_audit = audit_effective_substep_window(source, eid, start_tick=start_tick, horizon=horizon)
            substep_ok = True
            substep_passed_count += 1
        except Exception as exc:
            substep_ok = False
            substep_error = f'{type(exc).__name__}: {exc}'
            substep_failed_count += 1
            missing_items.append('substep_audit')
            non_qual_reasons.append(f'substep_audit_failed:{substep_error}')

        live_tick_count: int | None = None
        final_progress_m: float | None = None
        max_lateral_m: float | None = None
        envelope_error: str | None = None
        try:
            env_metrics = extract_trajectory_envelope(source, eid)
            live_tick_count = env_metrics['live_tick_count']
            final_progress_m = env_metrics['final_progress_from_origin_m']
            max_lateral_m = env_metrics['max_lateral_from_initial_m']
        except Exception as exc:
            envelope_error = f'{type(exc).__name__}: {exc}'
            missing_envelope_count += 1
            missing_items.extend(['final_progress_from_origin_m', 'max_lateral_from_initial_m'])
            non_qual_reasons.append(f'trajectory_envelope_failed:{envelope_error}')

        audit_complete = bool(
            substep_ok
            and final_progress_m is not None
            and max_lateral_m is not None
            and envelope_error is None
        )
        if audit_complete:
            audit_complete_count += 1

        branch_reports[str(eid)] = {
            'env': int(eid),
            'start_tick': int(start_tick),
            'kind': binfo.get('kind') or (win_entry or {}).get('sample_category'),
            'manifest_accepted': manifest_accepted,
            'manifest_rejection': manifest_rejection,
            'live_tick_count': live_tick_count,
            'final_progress_from_origin_m': final_progress_m,
            'max_lateral_from_initial_m': max_lateral_m,
            'trajectory_envelope_error': envelope_error,
            'substep_audit_ok': substep_ok,
            'substep_audit_error': substep_error,
            'substep_audit': substep_audit,
            'audit_complete': audit_complete,
            'missing_audit_items': missing_items,
            'qualified_for_training': False,
            'qualification_status': 'pending_review',
            'non_qualification_reasons': non_qual_reasons,
        }

    batch_reasons: list[str] = ['pending_review']
    if len(branch_reports) == 0:
        batch_reasons.append('no_branches_audited')
    if manifest_obj is None:
        batch_reasons.append('no_il2_manifest')
    if substep_failed_count > 0:
        batch_reasons.append(f'substep_audit_failed_count={substep_failed_count}')
    if missing_envelope_count > 0:
        batch_reasons.append(f'missing_envelope_count={missing_envelope_count}')
    if manifest_obj is not None and accepted_count == 0:
        batch_reasons.append('zero_manifest_accepted_branches')

    batch_audit_complete = bool(
        len(branch_reports) > 0
        and substep_failed_count == 0
        and missing_envelope_count == 0
    )
    return {
        'schema_version': 'il2_substep_audit.v1',
        'mode': mode,
        'compact_hook': compact_hook,
        'metadata': {
            'seed': mmeta.get('seed') if mmeta.get('seed') is not None else _meta_scalar_int_opt(meta, 'seed'),
            'split': mmeta.get('split'),
            'terrain': mmeta.get('terrain') or _meta_scalar_str(meta, 'terrain'),
            'delay_ticks': mmeta.get('delay_physics_ticks') if mmeta.get('delay_physics_ticks') is not None else _meta_scalar_int_opt(meta, 'delay_ticks'),
            'horizon_ticks': int(horizon),
        },
        'code_hashes': collect_code_hashes(meta, manifest_obj),
        'summary': {
            'total_branches': len(branch_reports),
            'accepted_branch_count': accepted_count,
            'rejected_branch_count': rejected_count,
            'substep_audit_passed_count': substep_passed_count,
            'substep_audit_failed_count': substep_failed_count,
            'missing_envelope_count': missing_envelope_count,
            'audit_complete_branch_count': audit_complete_count,
        },
        'audit_complete': batch_audit_complete,
        'qualified_for_training': False,
        'qualification_status': 'pending_review',
        'non_qualification_reasons': batch_reasons,
        'branches': branch_reports,
    }


def make_hook(args: Any, student: Any, online: Any, trace: Any) -> Any:
    """Factory used by eval_r2.py (`--r2-hook collect_il2_audited`). Lazy-imports collect_il2_online."""
    import collect_il2_online

    BaseCollector = collect_il2_online.OnlineCollector

    class AuditedOnlineCollector(BaseCollector):
        def finish(self, rows: Any, result: dict[str, Any]) -> None:
            super().finish(rows, result)
            if self.mode != 'branch':
                return

            out_dir = Path(self.args.output)
            manifest_path = out_dir / 'il2_manifest.json'
            manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
            branches = {
                int(eid): {
                    'start_tick': int(w.start_tick),
                    'kind': getattr(w, 'kind', None),
                }
                for eid, w in sorted(self.windows.items())
            }
            report = build_audited_branch_report(
                self.trace,
                branches=branches,
                manifest=manifest,
                compact_hook=bool(getattr(self.args, 'r2_compact_hook', False)),
                horizon=HORIZON,
                mode=self.mode,
            )
            (out_dir / 'il2_substep_audit.json').write_text(json.dumps(report, indent=2))

    return AuditedOnlineCollector(args, student, online, trace)


def main() -> None:
    ap = argparse.ArgumentParser(description='Offline audited branch extractor for diag/*/trace.npz (no GPU/sim).')
    ap.add_argument('--npz', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, default=None)
    ap.add_argument('--envs', type=int, nargs='*')
    ap.add_argument('--horizon', type=int, default=HORIZON)
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()

    with np.load(args.npz, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}

    report = build_audited_branch_report(
        data,
        manifest=args.manifest,
        compact_hook=None,
        horizon=args.horizon,
        mode='offline_diag' if args.manifest is None else 'branch',
        eids=args.envs,
    )
    rendered = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.write_text(rendered)
    print(rendered)


if __name__ == '__main__':
    main()
