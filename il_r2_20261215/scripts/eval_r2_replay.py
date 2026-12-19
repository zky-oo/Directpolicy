"""Replay the recorded student action prefix while preserving online student telemetry."""
from pathlib import Path

WRAPPER = Path(__file__).with_name('eval_r2.py')


def install_replay_overrides():
    replace_once(
        "    ap.add_argument('--r2-compact-hook', action='store_true')\n",
        """    ap.add_argument('--r2-compact-hook', action='store_true')
    ap.add_argument('--r2-replay-reference', type=Path, required=True)
""")
    replace_once(
        "    hook = hook_module.make_hook(args=args, student=student, online=online, trace=trace) if hook_module else None\n",
        """    hook = hook_module.make_hook(args=args, student=student, online=online, trace=trace) if hook_module else None
    if args.r2_mode != 'takeover' or args.r2_return_after is not None or hook is not None:
        raise ValueError('The replay diagnostic requires a permanent takeover and no collection hook')
    switch_ids = switch <= steps
    if not switch_ids.any():
        raise ValueError('No environments have a teacher takeover tick')
    last_switch = int(switch[switch_ids].max())
    with np.load(args.r2_replay_reference) as ref:
        if ref['mode'].item() != 'student':
            raise ValueError('Replay reference must be a no-takeover student trace')
        for key in ('initial', 'levels', 'columns', 'origins', 'seed', 'dt', 'delay_ticks',
                    'terrain', 'checkpoint', 'onboard', 'source_sha256'):
            if not np.array_equal(ref[key], trace.meta[key]):
                raise ValueError(f'Replay reference mismatch: {key}')
        if len(ref['step']) <= last_switch:
            raise ValueError('Replay reference ends before the last takeover')
        exact = {field: ref[field][:last_switch + 1] for field in ('student_raw', 'student_target', 'raw_exec')}
    trace.meta['replay_reference'] = str(args.r2_replay_reference.resolve())
    trace.meta['replay_last_switch'] = last_switch
""")
    replace_once(
        """                student_target = target
                was_live = live.copy()
""",
        """                online_student_raw = st_raw.copy()
                online_student_target = target.copy()
                replay_applies = (step <= last_switch) & (step < switch)
                if replay_applies.any():
                    st_raw = np.where(replay_applies[:, None], exact['student_raw'][step], st_raw)
                    target = np.where(replay_applies[:, None], exact['student_target'][step], target)
                    raw_exec = np.where(replay_applies[:, None], exact['raw_exec'][step], raw_exec)
                student_target = target
                was_live = live.copy()
""")
    replace_once(
        """                             last_target=last_before, student_raw=st_raw, student_target=student_target,
""",
        """                             last_target=last_before, student_raw=st_raw, student_target=student_target,
                             online_student_raw=online_student_raw, online_student_target=online_student_target,
                             replay_applies=replay_applies,
""")
    replace_once(
        """    trace.meta['replay_reference'] = str(args.r2_replay_reference.resolve())
""",
        """    trace.meta['replay_reference'] = str(args.r2_replay_reference.resolve())
    trace.meta['replay_wrapper_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
""")


entry = "exec(compile(source, str(SOURCE), 'exec'))"
implementation = WRAPPER.read_text()
if implementation.count(entry) != 1:
    raise RuntimeError('Frozen evaluator compile entry changed')
implementation = implementation.replace(entry, 'install_replay_overrides()\n' + entry)
exec(compile(implementation, str(WRAPPER), 'exec'))
