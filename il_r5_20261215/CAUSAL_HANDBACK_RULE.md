# R5 Frozen Causal Handback Rule (`CAUSAL_HANDBACK_V1`)

Frozen prior to any `il_r5_20261215` simulation run. **Never retrofitted, never tuned post-hoc, and never fed to the student policy.**

## 1. Search Horizon & Non-Backtracking Commit
- Given paired early switch tick `s` (`start_early`), evaluate candidate handback ticks strictly sequentially in increasing time order:
  - `t in [s + 20, min(live_len - 1, s + 100)]` (`H = t - s in [20, 100]`, i.e. `0.40 s` to `2.00 s` teacher takeover).
- Pick the **first** tick `t` where ALL predicates below hold simultaneously. Once committed, `t_hb` is **never rewound or re-selected** even if post-handback velocity/saturation spikes occur later.
- **Timeout**: If no `t <= min(live_len - 1, s + 100)` satisfies all predicates, assign `H = null` (`handback_timed_out = True`). Timed-out environments remain under teacher control through termination (`teacher_use = True`) and **must never count as handback recovery**.

## 2. Strict Causal Information Boundary at Candidate Tick `t`
- **Step-start observables (`<= t`)**: Only state/sensor arrays available at the start of control tick `t`: `live[0..t]`, `foot_force4[0..t]`, `gravity[0..t]`, `root[0..t]` (offline labels declare use of `root` ground-truth velocity/orientation for `t_hb` and diagnostic lateral flags only; never exposed to student), and `dq[0..t]`.
- **500 Hz physics & end-of-tick exclusions**: Only completed control ticks strictly preceding `t` are allowed for physics outputs: `tau[0..t-1]` (`substeps < t * 10`). Step `t`'s own end-of-tick outputs (`reset[t]`, `post_root[t]`, `tau[t]`, `dq_substep[t]`) and any data `> t` are **strictly forbidden** (if the robot terminates right after handback at `t`, that counts separately as a post-handback failure).

## 3. Joint Stability & Stance Predicates Across Last 5 Ticks `[t-4..t]` (`t >= 4`)
1. **Live trailing window**: `live[t - 4 : t + 1].all()` is `True` (strictly step-start `live`, never checking `reset[t]`).
2. **Any-foot force support across last 5 ticks (`[t-4..t]`)**: Defining per-foot support `sup[k, f] = foot_force4[k].reshape(2, 2).max(axis=-1)[f] > 10.0 N`, every `k in [t-4..t]` satisfies `sup[k, 0] or sup[k, 1]`.
3. **Same-foot stability across last 2 ticks (`[t-1, t]`)**: `(sup[t-1, 0] and sup[t, 0]) or (sup[t-1, 1] and sup[t, 1])`.
4. **Body tilt across all last 5 ticks (`[t-4..t]`)**: `max_{k in [t-4..t]} degrees(arccos(clip(-gravity[k, 2], -1.0, 1.0))) <= 15.0°`.
5. **Trunk angular speed across all last 5 ticks (`[t-4..t]`)**: `max_{k in [t-4..t]} ||root[k, 10:13]||_2 <= 2.0 rad/s`.
6. **50 Hz joint velocity bound across all last 5 ticks (`[t-4..t]`)**: `max_{k in [t-4..t]} max(|dq[k]|) <= 18.0 rad/s`.
7. **5-tick (`[t-4..t]`) heading-frame base velocity averages** (computed by rotating `root[:, 7:9]` by yaw `psi = atan2(2*(w*z+x*y), 1-2*(y^2+z^2))`):
   - `|mean(v_lat[t-4 : t+1])| <= 0.30 m/s`
   - `mean(v_fwd[t-4 : t+1]) > 0.10 m/s`
8. **No sustained `>= 20 ms` (`>= 10` substeps) torque saturation in the 3 preceding complete ticks (`[t-3..t-1]`, 30 substeps)**:
   - Over the 6 diagnostic load joints (`LOAD_JOINTS = (3, 4, 5, 9, 10, 11)`), `max(longest_run(|tau[t-3 : t, LOAD_JOINTS] / torque_limits[LOAD_JOINTS]| >= 0.95)) < 10`.
