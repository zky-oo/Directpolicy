from review import *
groups=review(sorted(Path('formal_n32').rglob('result.json')))
assert set(groups)=={'stairs_up','stairs_down'}
for d in groups.values():
    assert set(d)==set('ABCD') and all(len(rows)==32 for rows in d.values())
    for rows in d.values():
        assert collections.Counter(r['level'] for r in rows)=={2:8,4:8,6:8,8:8}
        for r in rows:
            assert r['fell']==bool(r['reset_reasons']) and not r['timeout_reasons']
            assert bool(r['first_ankle_p_95_100ms'])==bool(r['ankle_p_100ms'])
up=sum(groups['stairs_up'].values(),[])
down=sum(groups['stairs_down'].values(),[])
allrows=up+down
assert sum(r['passed'] for r in up)==120
assert sum(r['forward_exit_pass'] for r in up)==117
assert all(r['forward_exit_pass'] and not r['knee_max_contig_95_ms'] for r in down)
assert all(r['passed'] or r['level']==8 for r in up)
assert sum(r['fell'] for r in up)==7
assert sum(r['fell'] and r['goal_reached'] for r in up)==4
assert all(r['ankle_p_hit'] and not r['knee_100ms'] for r in allrows)
events=[r['first_ankle_p_95_100ms'] for r in allrows if r['ankle_p_100ms']]
assert len(events)==183 and all(e['side']=='L' for e in events)
assert sum(.58<=e['onset_s']<=.618 for e in events)==179
right=[r for r in allrows if r['ankle_p_R_95_contig_ms']>=100]
assert len(right)==4 and all(r['fell'] and r['level']==8 for r in right)
assert all(r['terrain']=='stairs_up' for r in right)
print('right ankle >=100ms',[(r['cell'],r['env'],r['ankle_p_R_95_contig_ms']) for r in right])
print('knee at limit',[(r['cell'],r['env'],r['knee_max_contig_95_ms']) for r in allrows if r['knee_hit']])
print('exits vs reported pass',[(r['cell'],r['env']) for r in up if r['passed'] and not r['forward_exit_pass']])
print('All checks passed.')
