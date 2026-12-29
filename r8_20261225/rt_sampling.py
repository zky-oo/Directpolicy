"""R8-v2 sampling and gentle normalizer scale floors.

The sampler consumes only the original BCData fields ``_runs``, ``_run_data`` and
``_splits``.  It does not fit statistics or read validation data for fitting.
"""

from copy import deepcopy
import numpy as np


# State114 layout used by the collectors:
#   0:29 q | 29:58 dq | 58:61 gravity | 61:64 base_lin_vel (masked) |
#   64:67 angular | 67:96 last_target | 96:102 foot_pos |
#   102:108 foot_vel | 108:114 hands
# Hands are the left then right wrist_yaw_link FK positions (2 x 3), row-major.
STATE_ARM_Q = (15, 29)
STATE_ARM_DQ = (44, 58)
STATE_LAST_ARM = (82, 96)
STATE_HANDS = (108, 114)
ACTION_ARM = (15, 29)

# Verified against the training host's ref_runtime/rpl_training/config_values/
# robot.py default_joint_angles order (29 DOF): left shoulder pitch/roll/yaw,
# left elbow, left wrist roll/pitch/yaw, then the same seven right-arm joints.
ARM_JOINT_ORDER = (
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
ARM_SHOULDER_ELBOW_REL = (0, 1, 2, 3, 7, 8, 9, 10)
ARM_WRIST_REL = (4, 5, 6, 11, 12, 13)


def _arm_abs_indices(base, relative):
    return tuple(int(base + i) for i in relative)


SCALE_RULES = (
    ("state_arm_q_shoulder_elbow", "state",
     _arm_abs_indices(15, ARM_SHOULDER_ELBOW_REL), 0.12, "rad",
     "state q[15:29] shoulder/elbow joints (left 15:19, right 22:26)"),
    ("state_arm_q_wrist", "state",
     _arm_abs_indices(15, ARM_WRIST_REL), 0.06, "rad",
     "state q[15:29] wrist joints (left 19:22, right 26:29)"),
    ("state_arm_dq", "state", tuple(range(44, 58)), 0.30, "rad/s",
     "state dq[44:58] arm joints"),
    ("state_last_arm_shoulder_elbow", "state",
     _arm_abs_indices(82, ARM_SHOULDER_ELBOW_REL), 0.12, "rad",
     "state last_target[67:96] arm shoulder/elbow part"),
    ("state_last_arm_wrist", "state",
     _arm_abs_indices(82, ARM_WRIST_REL), 0.06, "rad",
     "state last_target[67:96] arm wrist part"),
    ("state_hands", "state", tuple(range(108, 114)), 0.05, "m",
     "hands [108:114] = left_x,left_y,left_z,right_x,right_y,right_z "
     "from wrist_yaw_link FK positions"),
    ("action_arm_shoulder_elbow", "action",
     _arm_abs_indices(15, ARM_SHOULDER_ELBOW_REL), 0.12, "rad",
     "action[15:29] shoulder/elbow joints"),
    ("action_arm_wrist", "action",
     _arm_abs_indices(15, ARM_WRIST_REL), 0.06, "rad",
     "action[15:29] wrist joints"),
)

STATE_LAYOUT = {
    "q": (0, 29),
    "dq": (29, 58),
    "gravity": (58, 61),
    "base_lin_vel_masked": (61, 64),
    "angular_velocity": (64, 67),
    "last_target": (67, 96),
    "foot_pos": (96, 102),
    "foot_vel": (102, 108),
    "hands_left_right_wrist_yaw_link": (108, 114),
}

STARTUP_TICKS = 30
REQ_ZERO_EPS = 1e-4
REQ_FULL_EPS = 1e-3
FULL_STICK_MPS = 0.55
VX_MOVE_EPS = 0.05
TURN_YAW_MIN_RPS = 0.05
STOP_HOLD_TICKS = 30
RELEASE_FALLBACK_TICKS = 8
RESTART_FULL_PAD = 8
FOOT_CONTACT_SLICE = (192, 196)

EVENT_PROBS = {
    "ordinary": 0.85,
    "startup_stand": 0.04,
    "brake_hold": 0.035,
    "stop_go": 0.035,
    "turn": 0.04,
}
EVENT_ORDER = tuple(EVENT_PROBS)

OTHER_SCENARIOS = ("stairs_up", "gap", "slopes", "low_platforms", "stepping_stones_columns")
TERRAIN_ORDER = ("stairs_down", "flat") + OTHER_SCENARIOS
TERRAIN_WEIGHTS = {t: 0.16 if t == "flat" else 0.14 for t in TERRAIN_ORDER}
MANEUVER_WEIGHTS = {"stairs_down": 9, "flat": 13}

VALIDATION_GROUPS = (
    "startup_stand",
    "turn",
    "stop_go_460_468",
    "stairs_down_on_stairs",
)


def fit_scales(norm):
    """Apply gentle per-group physical std floors; return serializable norm.

    Raw and applied std are recorded per rule and for the complete state/action
    vectors.  Lower limbs, waist, gravity, feet, command, future_state and
    contact conventions are not changed.
    """
    out = deepcopy(norm)
    fields = out.get("fields")
    if not isinstance(fields, dict) or "state" not in fields or "action" not in fields:
        raise ValueError("normalizer must contain fields.state and fields.action")
    for field in ("state", "action"):
        if "std" not in fields[field]:
            raise ValueError("normalizer field {} missing std".format(field))
    state_len = len(fields["state"]["std"])
    action_len = len(fields["action"]["std"])
    if state_len != 114 or action_len != 29:
        raise ValueError("unexpected normalizer lengths: state=%d action=%d" % (state_len, action_len))

    raw_state = [float(v) for v in fields["state"]["std"]]
    raw_action = [float(v) for v in fields["action"]["std"]]
    applied_state = list(raw_state)
    applied_action = list(raw_action)
    rules = []

    for name, field, indices, floor, unit, description in SCALE_RULES:
        raw = raw_state if field == "state" else raw_action
        applied = applied_state if field == "state" else applied_action
        raw_values = [raw[i] for i in indices]
        applied_values = [max(float(v), float(floor)) for v in raw_values]
        for i, value in zip(indices, applied_values):
            applied[i] = value
        rules.append({
            "name": name,
            "field": field,
            "slice": [min(indices), max(indices) + 1],
            "indices": [int(i) for i in indices],
            "floor": float(floor),
            "unit": unit,
            "description": description,
            "raw_std": raw_values,
            "applied_std": applied_values,
            "changed": [bool(a != r) for r, a in zip(raw_values, applied_values)],
        })

    fields["state"]["std"] = applied_state
    fields["action"]["std"] = applied_action
    # Read only the incoming fitted values. BCData already maps std < 1e-5
    # and contact scales to 1.0, so pre-fallback values cannot be recovered.
    future = fields.get("future_state", {}).get("std", [])
    smallest = sorted(range(len(future)), key=future.__getitem__)[:15]
    out["std_floor"] = {
        "version": 2,
        "future_state_min_stds": [
            {"dim": i, "raw_std": float(future[i])} for i in smallest
        ],
        "future_state_std_source": (
            "BCData fitted std before fit_scales (std < 1e-5 and contacts already set to 1)"
        ),
        # Unit scales outside contact channels could indicate the fallback.
        # A genuine std of 1 is indistinguishable here.
        "future_state_unit_std_dims": [
            i for i, v in enumerate(future) if v == 1.0 and i not in range(*FOOT_CONTACT_SLICE)
        ],
        "rules": rules,
        "raw_std": {"state": raw_state, "action": raw_action},
        "applied_std": {"state": applied_state, "action": applied_action},
        "state_layout": {k: [int(a), int(b)] for k, (a, b) in STATE_LAYOUT.items()},
        "arm_joint_order": list(ARM_JOINT_ORDER),
        "arm_shoulder_elbow_relative_indices": list(ARM_SHOULDER_ELBOW_REL),
        "arm_wrist_relative_indices": list(ARM_WRIST_REL),
        "hands_slice": [int(STATE_HANDS[0]), int(STATE_HANDS[1])],
        "hands_source": "left_wrist_yaw_link xyz then right_wrist_yaw_link xyz",
        "contact_slice_unchanged": list(FOOT_CONTACT_SLICE),
    }
    return out


def _terrain_bucket(scenario):
    if scenario in ("straight", "turn"):
        return "stairs_down"
    if scenario == "flat":
        return "flat"
    if scenario in OTHER_SCENARIOS:
        return scenario
    raise ValueError("unknown scenario for terrain bucket: {!r}".format(scenario))


def _event_masks_lane(req):
    """Per-lane masks from actual request ticks, shape [T, 3].

    brake_hold = release transition + first zero-request tick + the following
    30 zero ticks.  stop_go = first nonzero tick after a post-motion stop through
    8 ticks after first full-stick (or 8 ticks if no full-stick is reached).
    turn excludes small straight heading trims (< TURN_YAW_MIN_RPS).
    """
    req = np.asarray(req)
    T = req.shape[0]
    vx = req[:, 0]
    zero = np.max(np.abs(req), axis=1) <= REQ_ZERO_EPS
    turn = np.abs(req[:, 2]) >= TURN_YAW_MIN_RPS
    moving = (vx > VX_MOVE_EPS) | turn
    brake = np.zeros(T, dtype=bool)
    stop_go = np.zeros(T, dtype=bool)

    runs = []
    i = 0
    while i < T:
        j = i + 1
        while j < T and bool(zero[j]) == bool(zero[i]):
            j += 1
        runs.append((bool(zero[i]), i, j))
        i = j

    for idx, (is_zero, a, b) in enumerate(runs):
        if not is_zero or idx == 0:
            continue
        _, p, _ = runs[idx - 1]  # nonzero run immediately before this zero run
        if not bool(np.any(moving[p:a])):
            continue

        full = np.flatnonzero(vx[p:a] >= FULL_STICK_MPS - REQ_FULL_EPS)
        if len(full):
            release_start = p + int(full[-1])
        else:
            release_start = max(p, a - RELEASE_FALLBACK_TICKS)
        hold_end = min(b, a + STOP_HOLD_TICKS + 1)
        brake[release_start:hold_end] = True

        if idx + 1 < len(runs):
            _, nb, nc = runs[idx + 1]  # nonzero run after the stop
            next_full = np.flatnonzero(vx[nb:nc] >= FULL_STICK_MPS - REQ_FULL_EPS)
            if len(next_full):
                end = min(nc, nb + int(next_full[0]) + RESTART_FULL_PAD + 1)
            else:
                end = min(nc, nb + RESTART_FULL_PAD + 1)
            stop_go[nb:end] = True
    return turn, brake, stop_go, zero


def _normalized(weights):
    total = sum(weights.values())
    return {key: value / total for key, value in weights.items()}


def _pool_mixture(pools):
    """Solve joint anchor probabilities once for this set of nonempty pools.

    Special events have fixed conditionals. Ordinary draws fill the residual
    terrain mass. With partial smoke data, condition on available events and
    terrains, redistributing infeasible residuals over ordinary support.
    """
    support = {}
    for ev in EVENT_ORDER:
        weights = TERRAIN_WEIGHTS if ev in ("ordinary", "startup_stand") else MANEUVER_WEIGHTS
        available = {t: w for t, w in weights.items() if t in pools[ev] and len(pools[ev][t])}
        if available:
            support[ev] = available
    if not support:
        return {}
    event_p = _normalized({ev: EVENT_PROBS[ev] for ev in support})
    remaining = _normalized({t: w for t, w in TERRAIN_WEIGHTS.items()
                             if any(t in pool for pool in support.values())})
    joint = {}
    for ev, weights in support.items():
        if ev == "ordinary":
            continue
        for t, q in _normalized(weights).items():
            joint[ev, t] = event_p[ev] * q
            remaining[t] -= joint[ev, t]

    if "ordinary" in support:
        ordinary = {t: remaining[t] for t in support["ordinary"]}
        if len(ordinary) != len(remaining) or min(ordinary.values()) < 0:
            # Incomplete support can leave unreachable or negative residuals.
            positive = {t: p for t, p in ordinary.items() if p > 0}
            fallback = _normalized(positive or support["ordinary"])
            ordinary = {t: event_p["ordinary"] * q for t, q in fallback.items()}
        for t, mass in ordinary.items():
            joint["ordinary", t] = mass
    return joint


class Sampler:
    """Batch sampler with terrain/event quotas and strict t+1 adjacent pairs.

    ``draw`` returns ``ids`` (train global indices), ``pair_rows`` (row positions
    in this batch that are adjacent-pair anchors), and ``next_ids`` (train global
    indices of their same-run/same-lane t+1 samples).  Half of the batch
    (``B // 2``) is always paired.
    """

    def __init__(self, data):
        self.data = data
        d = data._splits["train"]
        self.n = int(d["n"])
        if self.n <= 0:
            raise ValueError("empty train split")
        self.run_idx = np.asarray(d["run_idx"], dtype=np.int64)
        self.t = np.asarray(d["t"], dtype=np.int64)
        self.env = np.asarray(d["env"], dtype=np.int64)
        if len(self.run_idx) != self.n or len(self.t) != self.n or len(self.env) != self.n:
            raise ValueError("train split arrays do not match n")

        run_scenario = {}
        for ri in np.unique(self.run_idx):
            run_scenario[int(ri)] = data._runs[int(ri)]["scenario"]
        self.scenario = np.array([run_scenario[int(ri)] for ri in self.run_idx], dtype=object)
        self.terrain = np.array([_terrain_bucket(s) for s in self.scenario], dtype=object)
        self.event = self._split_events(self.run_idx, self.t, self.env)

        # Strict same (run, env, t+1) lookup; never a global +1 across env.
        sample_at = {}
        for i in range(self.n):
            sample_at[(int(self.run_idx[i]), int(self.env[i]), int(self.t[i]))] = i
        self._next = np.full(self.n, -1, dtype=np.int64)
        for i in range(self.n):
            key = (int(self.run_idx[i]), int(self.env[i]), int(self.t[i]) + 1)
            self._next[i] = sample_at.get(key, -1)

        self._pools = {ev: {} for ev in EVENT_ORDER}
        self._pair_pools = {ev: {} for ev in EVENT_ORDER}
        for ev in EVENT_ORDER:
            for terr in TERRAIN_ORDER:
                ids = np.flatnonzero((self.event == ev) & (self.terrain == terr))
                if len(ids):
                    self._pools[ev][terr] = ids.astype(np.int64)
                    pair_ids = ids[self._next[ids] >= 0]
                    if len(pair_ids):
                        self._pair_pools[ev][terr] = pair_ids.astype(np.int64)

        self._mixture = _pool_mixture(self._pools)
        self._pair_mixture = _pool_mixture(self._pair_pools)
        self.stats = {
            "draw_calls": 0,
            "rows": 0,
            "pair_rows": 0,
            "terrain_counts": {},
            "event_counts": {},
        }

    def _split_events(self, run_idx, t_arr, env_arr):
        n = len(run_idx)
        events = np.full(n, "ordinary", dtype=object)
        for ri in np.unique(run_idx):
            pos = np.flatnonzero(run_idx == ri)
            req = np.asarray(self.data._run_data[int(ri)].ticks["req"])
            T = req.shape[0]
            for e in np.unique(env_arr[pos]):
                lp = pos[env_arr[pos] == e]
                turn, brake, stop_go, zero = _event_masks_lane(req[:, int(e), :])
                tick_event = np.full(T, "ordinary", dtype=object)
                tick_event[stop_go] = "stop_go"
                tick_event[brake & (tick_event == "ordinary")] = "brake_hold"
                tick_event[turn & (tick_event == "ordinary")] = "turn"
                startup = (np.arange(T) < STARTUP_TICKS) | zero
                tick_event[startup & (tick_event == "ordinary")] = "startup_stand"
                events[lp] = tick_event[t_arr[lp]]
        return events

    @staticmethod
    def _sample_pool_mixture(pools, mixture, count, rng):
        if count <= 0:
            return np.zeros(0, dtype=np.int64)
        if not mixture:
            raise ValueError("no samples in sampling pools")
        counts = rng.multinomial(count, list(mixture.values()))
        parts = []
        for (ev, terr), k in zip(mixture, counts):
            if k == 0:
                continue
            arr = pools[ev][terr]
            parts.append(arr[rng.integers(0, len(arr), size=int(k))])
        return np.concatenate(parts)

    def expected_marginal_fractions(self, batch_size=64):
        """Analytic draw fractions, including unequal pool support and odd batches."""
        if not isinstance(batch_size, (int, np.integer)) or int(batch_size) <= 0:
            raise ValueError("batch_size must be positive")
        paired = (int(batch_size) // 2) / int(batch_size)
        terrain = dict.fromkeys(TERRAIN_ORDER, 0.0)
        event = dict.fromkeys(EVENT_ORDER, 0.0)
        for mixture, share in ((self._pair_mixture, paired), (self._mixture, 1 - paired)):
            if share and not mixture:
                raise ValueError("no samples in sampling pools")
            for (ev, terr), probability in mixture.items():
                terrain[terr] += share * probability
                event[ev] += share * probability
        return {"terrain": terrain, "event": event, "pair_rows_fraction": paired}

    def draw(self, batch_size, rng):
        if not isinstance(batch_size, (int, np.integer)) or int(batch_size) <= 0:
            raise ValueError("batch_size must be positive")
        if not hasattr(rng, "integers"):
            raise TypeError("rng must be numpy.random.Generator")
        B = int(batch_size)
        n_pairs = B // 2
        pair_ids = self._sample_pool_mixture(self._pair_pools, self._pair_mixture, n_pairs, rng)
        single_ids = self._sample_pool_mixture(self._pools, self._mixture, B - n_pairs, rng)
        raw_ids = np.concatenate([pair_ids, single_ids]).astype(np.int64, copy=False)
        if len(raw_ids) != B:
            raise AssertionError("sampler produced %d ids for batch %d" % (len(raw_ids), B))
        perm = rng.permutation(B)
        ids = raw_ids[perm]
        pair_rows = np.flatnonzero(perm < n_pairs).astype(np.int64)
        next_ids = self._next[ids[pair_rows]].astype(np.int64, copy=False)
        if np.any(next_ids < 0):
            raise AssertionError("non-adjacent sample selected as a pair anchor")

        stats = self.stats
        stats["draw_calls"] += 1
        stats["rows"] += B
        stats["pair_rows"] += int(len(pair_rows))
        tc = stats["terrain_counts"]
        ec = stats["event_counts"]
        for i in ids:
            terr = str(self.terrain[int(i)])
            ev = str(self.event[int(i)])
            tc[terr] = tc.get(terr, 0) + 1
            ec[ev] = ec.get(ev, 0) + 1
        return ids.astype(np.int64, copy=False), pair_rows, next_ids

    def actual_fractions(self):
        """Cumulative realized terrain/event fractions and paired row fraction."""
        rows = int(self.stats["rows"])
        if rows == 0:
            return {"rows": 0, "terrain": {}, "event": {}, "pair_rows_fraction": 0.0}
        return {
            "rows": rows,
            "draw_calls": int(self.stats["draw_calls"]),
            "terrain": {k: float(v) / rows for k, v in self.stats["terrain_counts"].items()},
            "event": {k: float(v) / rows for k, v in self.stats["event_counts"].items()},
            "pair_rows_fraction": float(self.stats["pair_rows"]) / rows,
        }

    def validation(self, seed, per_group=64):
        if not isinstance(per_group, (int, np.integer)) or int(per_group) <= 0:
            raise ValueError("per_group must be positive")
        d = self.data._splits["val"]
        n = int(d["n"])
        if n <= 0:
            raise ValueError("empty val split")
        run_idx = np.asarray(d["run_idx"], dtype=np.int64)
        t = np.asarray(d["t"], dtype=np.int64)
        env = np.asarray(d["env"], dtype=np.int64)
        run_scenario = {int(ri): self.data._runs[int(ri)]["scenario"] for ri in np.unique(run_idx)}
        scenario = np.array([run_scenario[int(ri)] for ri in run_idx], dtype=object)
        val_events = self._split_events(run_idx, t, env)
        startup_stand = self._validation_startup_stand_mask(d, run_idx, t, env)

        turn_restart = np.flatnonzero((scenario == "turn") & (t >= 460) & (t <= 468))

        stair_mask = np.zeros(n, dtype=bool)
        down_runs = np.unique(run_idx[(scenario == "straight") | (scenario == "turn")])
        for ri in down_runs:
            meta = self.data._runs[int(ri)]
            specs = meta["terrain_specs"]
            rd = self.data._run_data[int(ri)]
            pos = np.flatnonzero(run_idx == ri)
            tt = t[pos]
            ee = env[pos]
            root_x = np.asarray(rd.ticks["root"])[tt, ee, 0]
            first = np.array([float(specs[int(e)]["riser_x"][0]) for e in ee], dtype=np.float64)
            last = np.array([float(specs[int(e)]["riser_x"][-1]) for e in ee], dtype=np.float64)
            on_stairs = (root_x >= first) & (root_x <= last)
            stair_mask[pos[on_stairs]] = True

        group_pools = {
            "startup_stand": np.flatnonzero(startup_stand),
            "turn": np.flatnonzero(val_events == "turn"),
            "stop_go_460_468": turn_restart,
            "stairs_down_on_stairs": np.flatnonzero(stair_mask),
        }
        rng = np.random.default_rng(int(seed))
        out = {}
        for name in VALIDATION_GROUPS:
            pool = group_pools[name]
            if len(pool) < int(per_group):
                raise ValueError(
                    "validation group %s has %d samples, need %d"
                    % (name, len(pool), int(per_group))
                )
            out[name] = np.asarray(
                rng.choice(pool, size=int(per_group), replace=False), dtype=np.int64
            )
        return out

    def _validation_startup_stand_mask(self, d, run_idx, t, env):
        mask = t < STARTUP_TICKS
        for ri in np.unique(run_idx):
            pos = np.flatnonzero(run_idx == ri)
            rd = self.data._run_data[int(ri)]
            req = np.asarray(rd.ticks["req"])[t[pos], env[pos]]
            zero = np.max(np.abs(req), axis=1) <= REQ_ZERO_EPS
            mask[pos[zero]] = True
        return mask
