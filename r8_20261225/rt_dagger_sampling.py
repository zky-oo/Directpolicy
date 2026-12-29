"""P1/P2/P3/P3B/P4 fixed global schedules. No per-rank sampling, replacement draws or mutable cursors."""
from collections import Counter, defaultdict
from hashlib import sha256
import json

import numpy as np

import rt_sampling

CYCLE = ((45, 19, 23), (45, 19, 22), (45, 19, 23), (45, 19, 22), (44, 20, 22))
STEPS, WORLD, SEGMENT = 2000, 3, 500
OLD = (82714000, 82715000)
STRAIGHT = dict(flight8=11520, landing8=5760, landing4=5760, exit8=3840,
                exit4=3840, platform=7680, approach=3840, other=3840)
TURN = dict(zip(("t0", "t100", "t130", "t350", "t420", "t460", "t469", "t535"),
                (7680, 3840, 7680, 9600, 11520, 4608, 10752, 13440)))
BUDGET = dict(STRAIGHT, **TURN)
STRAIGHT_P2 = dict(flight8=19200, landing8=8640, landing4=5760, exit8=5760,
                   exit4=3840, platform=6720, approach=3840, other=3840)
TURN_P2 = dict(zip(("t0", "t100", "t130", "t350", "t420", "t460", "t469", "t535"),
                   (5760, 2880, 5760, 7680, 11520, 4608, 7872, 11520)))
STRAIGHT_P3 = dict(flight8=13440, landing8=6720, landing4=3840, exit8=4800,
                   exit4=2880, platform=5760, approach=2880, other=2880)
TURN_P3 = dict(t0=3840, t100=2880, t130=3840, t350=9600, t420=14400,
               t460=4608, t469=5760, t535=6912)
NATIVE_P3 = dict(up_high=19200, up_low=6720, lp_high=19200, lp_low=6720,
                 stone_high=19200, stone_low=6720)
STRAIGHT_P3B = dict(flight8=14400, landing8=6720, landing4=3840, exit8=4800,
                    exit4=2880, platform=4800, approach=2880, other=2880)
TURN_P3B = dict(t0=2880, t100=1920, t130=2880, t350=7680, t420=13440,
                t460=4608, t469=4800, t535=4992)
NATIVE_P3B = dict(up_high=7200, up_low=2400, lp_high=7200, lp_low=2400,
                  stone_high=7200, stone_low=2400)
STRAIGHT_P4 = dict(flight8=21600, landing8=10080, landing4=5760, exit8=7200,
                   exit4=4320, platform=7200, approach=4320, other=4320)
TURN_P4 = dict(t0=4320, t100=2880, t130=4320, t350=11520, t420=20160,
               t460=6912, t469=7200, t535=7488)
NATIVE_P4 = dict(up_high=10800, up_low=3600, lp_high=10800, lp_low=3600,
                 stone_high=10800, stone_low=3600)
PROFILE_STEPS = {"p1": STEPS, "p2": STEPS, "p3": 3000, "p3b": STEPS, "p4": 3000}
BUDGET_PROFILES = {
    "p3": (STRAIGHT_P3, TURN_P3, dict(STRAIGHT_P3, **TURN_P3, **NATIVE_P3)),
    "p1": (STRAIGHT, TURN, BUDGET),
    "p2": (STRAIGHT_P2, TURN_P2, dict(STRAIGHT_P2, **TURN_P2)),
    "p3b": (STRAIGHT_P3B, TURN_P3B, dict(STRAIGHT_P3B, **TURN_P3B, **NATIVE_P3B)),
    "p4": (STRAIGHT_P4, TURN_P4, dict(STRAIGHT_P4, **TURN_P4, **NATIVE_P4)),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _round_robin(ids, lanes, rng, priority=None):
    """Randomize time within lane, then visit each active lane once per round."""
    if not len(ids):
        return np.empty(0, dtype=np.int64)
    ids = rng.permutation(ids)
    if priority is not None:
        ids = ids[np.argsort(priority[ids], kind="stable")]
    ids = ids[np.argsort(lanes[ids], kind="stable")]
    first = np.r_[True, np.diff(lanes[ids]) != 0]
    ix = np.arange(len(ids))
    depth = ix - np.maximum.accumulate(np.where(first, ix, 0))
    return ids[np.lexsort((rng.random(len(ids)), depth))]


def _apportion(counts, total):
    n = sum(counts)
    require(n >= total, "BC pool too small: {} for {}".format(n, total))
    if not total:
        return [0] * len(counts)
    q = [total * c // n for c in counts]
    order = sorted(range(len(q)), key=lambda i: -(total * counts[i] % n))
    for i in order[:total - sum(q)]:
        q[i] += 1
    return q


class BCIndex:
    def __init__(self, sampler, run_digests):
        self.s = s = sampler
        self.runs = tuple(run_digests)
        require(len(set(self.runs)) == len(self.runs), "duplicate BC run digest")
        self.lanes = s.run_idx * (int(s.env.max()) + 1) + s.env
        require(len(np.unique(self.lanes * (int(s.t.max()) + 1) + s.t)) == s.n,
                "duplicate BC physical key")
        old = []
        for seed in OLD:
            matches = [i for i, r in enumerate(s.data._runs) if r["split"] == "train"
                       and r["scenario"] == "turn" and r["seed"] == seed]
            require(len(matches) == 1, "missing/duplicate protected turn batch")
            old.append(matches[0])
        self.old = np.isin(s.run_idx, old)
        ids = np.flatnonzero((s.terrain == "stairs_down") & (s.event == "stop_go"))
        expected = [(self.runs[r], i, k) for r in old for i in range(32) for k in range(460, 469)]
        self.keys = tuple(expected)
        actual = {self.key(i): i for i in ids}
        require(len(ids) == 576 and set(actual) == set(expected), "expected exact 576 stop_go keys")
        self.protected = np.array([actual[key] for key in expected]).reshape(64, 9)
        self.old_lane = np.full(s.n, -1, dtype=np.int64)
        for j, r in enumerate(old):
            mask = s.run_idx == r
            self.old_lane[mask] = j * 32 + s.env[mask]
        self.single_ok = ~(self.old & (s.t >= 440) & (s.t <= 477))
        self.pair_ok = (s._next >= 0) & ~(self.old & (s.t >= 439) & (s.t <= 477))
        p = np.flatnonzero(self.pair_ok)
        f = s._next[p]
        require(np.all((self.lanes[p] == self.lanes[f]) & (s.t[f] == s.t[p] + 1)),
                "cross-lane or discontinuous BC pair")

    def key(self, i):
        s = self.s
        return self.runs[s.run_idx[i]], int(s.env[i]), int(s.t[i])

    def exceptions(self, rng, n_segments=4):
        require(n_segments in (4, 6), "invalid segment count")
        parts = [[] for _ in range(n_segments)]
        for lane, row in enumerate(self.protected):
            for j, i in enumerate(rng.permutation(row[::2])):
                # Preserve legacy lane assignment and RNG calls exactly. For six
                # segments each lane contributes once to five distinct segments.
                seg = (lane % 4 if j == 4 else j) if n_segments == 4 else (5 * lane + j) % 6
                parts[seg].append(int(i))
        return parts

    def segments(self, rng, n_segments=4):
        s = self.s
        pools = {terrain: [pool[terrain] for pool in s._pools.values() if terrain in pool]
                 for terrain in rt_sampling.TERRAIN_ORDER}
        used = np.zeros(s.n, np.int8)
        for exceptions in self.exceptions(rng, n_segments):
            seen = np.zeros(s.n, bool)
            draws = []
            for paired in (True, False):
                take = [] if paired else list(exceptions)
                allowed = (self.pair_ok if paired else self.single_ok) & ~seen
                for terrain, pools_t in pools.items():
                    quota = 5376 if terrain == "flat" else 4704
                    if not paired and terrain == "stairs_down":
                        quota -= len(exceptions)
                    available = [p[allowed[p]] for p in pools_t]
                    counts = _apportion([len(p) for p in available], quota)
                    for pool, count in zip(available, counts):
                        if count:
                            order = _round_robin(pool, self.lanes, rng)
                            order = order[np.argsort(used[order], kind="stable")]
                            take.extend(order[:count])
                take = rng.permutation(take)
                require(len(take) == 33600 and not seen[take].any()
                        and len(np.unique(take)) == len(take), "duplicate BC primary")
                seen[take] = True
                used[take] += 1
                draws.append(take)
            yield draws

    def exposure(self, anchors, followers):
        """Count all old physical touches, including BOTH windows of every pair."""
        s = self.s
        counts = np.zeros((3, 576), np.int64)
        for row, ids in enumerate((anchors, followers)):
            ids = np.asarray(ids, dtype=np.int64)
            ids = ids[self.old[ids]]
            for i in ids:
                t = int(s.t[i])
                lo, hi = max(460, t - 9), min(468, t + 20)
                if lo > hi:
                    continue
                offset = self.old_lane[i] * 9
                require(row == 0 and t in (460, 462, 464, 466, 468),
                        "forbidden old restart window at {}".format(self.key(i)))
                counts[row, offset + t - 460] += 1
                counts[2, offset + lo - 460:offset + hi - 459] += 1
        check_exposure(counts)
        return counts


def check_exposure(counts):
    direct, follower, touch = counts
    require(direct.max() <= 1 and not follower.any() and touch.max() <= 5
            and touch.sum() <= 2880, "protected exposure cap exceeded")


def protected_quota(segment, n_segments):
    base, extra = divmod(320, n_segments)
    return base + int(segment < extra)


def _family(event):
    if event in NATIVE_P3:
        return event.split("_")[0]
    return "turn" if event in TURN else "straight"


def _strata(event):
    if event in NATIVE_P3:
        if event.startswith("stone_"):
            levels = (4, 5, 6) if event.endswith("_high") else (1, 2, 3)
        else:
            levels = (6, 8) if event.endswith("_high") else (2, 4)
        return [(level, 0) for level in levels]
    if event in TURN:
        return [(level, direction) for level in (6, 8) for direction in (0, 1)]
    if event.endswith(("8", "4")):
        return [(int(event[-1]), 0)]
    return [(level, 0) for level in (2, 4, 6, 8)]


def _nearness(source, dest):
    """Prefer neighboring time cells within the same level and direction."""
    e, level, direction = source
    other, x, y = dest
    require(_family(e) == _family(other), "cross-terrain or cross-motion D fallback")
    if e in NATIVE_P3:
        return (other != e, abs(x - level), dest)
    order = list(TURN) if e in TURN else ["approach", "flight8", "other", "landing", "exit", "platform"]
    def position(name):
        return order.index(name.rstrip("48") if name.startswith(("landing", "exit")) else name)
    return (x != level, y != direction, abs(position(other) - position(e)), dest)


def allocate_d(rows, budget_profile="p1"):
    require(budget_profile in BUDGET_PROFILES, "unknown budget profile")
    _, _, budget_map = BUDGET_PROFILES[budget_profile]
    pools = {(e, l, v): [] for e in budget_map for l, v in _strata(e)}
    lanes = defaultdict(set)
    seen = set()
    for i, r in enumerate(rows):
        require(r.key not in seen, "duplicate D physical key")
        seen.add(r.key)
        cell = (r.event, r.level, r.direction)
        require(cell in pools and r.motion == ("native" if r.event in NATIVE_P3 else _family(r.event)),
                "invalid D event, level or motion")
        # Keep the original physical indices but exclude zero-command startup
        # from both native capacity and sampling for P3B and P4.
        if budget_profile in ("p3b", "p4") and r.motion == "native" and r.k < 30:
            continue
        pools[cell].append(i)
        if r.motion == "straight" and r.e is not None and r.k > r.e:
            lanes[("post", r.level)].add(r.key[:2])
        if r.event == "t460":
            lanes[(r.level, r.direction, r.key[:2])].add(r.k)
    full = Counter((a[0], a[1]) for a, ks in lanes.items() if len(a) == 3
                   and ks == set(range(460, 469)))
    coverage = dict(post8=len(lanes["post", 8]), post4=len(lanes["post", 4]),
                    restart=sum(full.values()), combos={str(k): full[k] for k in _strata("t460")})
    quota = {c: budget_map[c[0]] // len(_strata(c[0])) for c in pools}
    actual = {c: min(q, 5 * len(pools[c])) for c, q in quota.items()}
    report = dict(coverage=coverage, cells={}, transfers=[], unmet={})
    # Restore an underfilled event from its other strata before moving to neighbors.
    for same_event in (True, False):
        for c in pools:
            deficit = quota[c] - min(quota[c], 5 * len(pools[c]))
            deficit -= sum(n for src, _, n in report["transfers"] if src == c)
            if not deficit:
                continue
            targets = [p for p in pools if _family(p[0]) == _family(c[0])
                       and (p[0] == c[0]) == same_event]
            for p in sorted(targets, key=lambda x: _nearness(c, x)):
                take = min(deficit, 5 * len(pools[p]) - actual[p])
                if take > 0:
                    report["transfers"].append((c, p, take))
                    actual[p] += take
                    deficit -= take
                if not deficit:
                    break
            if not same_event and deficit:
                report["unmet"][str(c)] = deficit
    for ev, target in budget_map.items():
        cells = [c for c in pools if c[0] == ev]
        report["cells"][ev] = dict(budget=target, actual=sum(actual[c] for c in cells),
                                   unique=sum(len(pools[c]) for c in cells),
                                   strata={str(c): [len(pools[c]), actual[c]] for c in cells})
    require(min(coverage["post8"], coverage["post4"]) >= 8 and coverage["restart"] >= 96
            and min(coverage["combos"].values()) >= 20 and not report["unmet"]
            and all(v["actual"] * 4 >= v["budget"] * 3 for v in report["cells"].values()),
            "D coverage/capacity gate: " + json.dumps(report))
    return pools, actual, report


def d_segments(rows, rng, budget_profile="p1"):
    straight_map, turn_map, budget_map = BUDGET_PROFILES[budget_profile]
    pools, actual, report = allocate_d(rows, budget_profile=budget_profile)
    lane_ids = {}
    lanes = np.array([lane_ids.setdefault(r.key[:2], len(lane_ids)) for r in rows])
    priority = np.array([r.priority for r in rows])
    n_segments = PROFILE_STEPS[budget_profile] // SEGMENT
    segments = [[] for _ in range(n_segments)]
    groups = [straight_map, turn_map]
    if budget_profile in ("p3", "p3b", "p4"):
        groups.extend([e for e in budget_map if _family(e) == terrain]
                      for terrain in ("up", "lp", "stone"))
    for events in groups:
        cursor = 0
        for cell, pool in pools.items():
            if cell[0] not in events or not actual[cell]:
                continue
            order = []
            while len(order) < actual[cell]:
                for p in sorted(set(priority[pool])):
                    ids = np.asarray(pool)[priority[pool] == p]
                    order.extend(_round_robin(ids, lanes, rng))
            order = order[:actual[cell]]
            # Split contiguous rounds across segments, balancing all rounding remainders.
            start = 0
            q, remain = divmod(len(order), n_segments)
            for seg in range(n_segments):
                size = q + int((seg - cursor) % n_segments < remain)
                segments[seg].extend(order[start:start + size])
                start += size
            cursor = (cursor + remain) % n_segments
        require(cursor == 0, "unbalanced D scene segments")
    require(max(Counter(i for seg in segments for i in seg).values()) <= 5, "D cap")
    return [rng.permutation(seg) for seg in segments], report


def _segment_slices(length):
    bounds = []
    cursor = 0
    for offset in range(SEGMENT):
        b, n, m = CYCLE[offset % 5]
        size = n * WORLD
        bounds.append((cursor, cursor + size))
        cursor += size
    require(cursor == length, "D segment length {} != {}".format(length, cursor))
    return bounds


def _no_collisions(draws, start=None, size=None):
    """Permute a whole segment so every global step slice has disjoint D keys.

    Partitioning happens before the table is populated, so swaps may use any
    other step slice of the same segment (earlier or later).  A final-step
    duplicate therefore never fails with an empty forward search range.
    Swaps preserve exact per-key counts for the segment and the whole run.
    """
    bounds = _segment_slices(len(draws))
    if start is not None:
        end = start + int(size)
        require(size is not None, "D slice size required")
        require(any(s == start and e == end for s, e in bounds),
                "D slice is not aligned to a global step")
        targets = [(start, end)]
    else:
        targets = bounds
    for s, e in targets:
        used = set()
        for i in range(s, e):
            if draws[i] in used:
                swapped = False
                for os_, oe_ in bounds:
                    if os_ == s and oe_ == e:
                        continue
                    for j in range(os_, oe_):
                        if draws[j] in draws[s:e] or draws[i] in draws[os_:oe_]:
                            continue
                        draws[i], draws[j] = draws[j], draws[i]
                        swapped = True
                        break
                    if swapped:
                        break
                if not swapped:
                    raise ValueError("cannot disjointly partition D slices")
            used.add(draws[i])
        require(len(set(np.asarray(draws[s:e]).tolist())) == e - s,
                "duplicate D anchor remains in global step")


def _partition_segment_d(draws):
    """In-place disjoint-step partition of one complete 28,800-draw segment."""
    require(len(draws) == 28800, "D segment size")
    _no_collisions(draws)
    return draws


def _counts(values):
    return {str(k): int(v) for k, v in Counter(values).items()}


class Plan:
    """Signed index maps + immutable [step,rank,slot] table. Slots are pair anchors,
    singles, D, then a separate follower area padded with -1."""
    def __init__(self, sampler, rows, run_digests, seed, budget_profile="p1"):
        self.bc = BCIndex(sampler, run_digests)
        self.rows = rows
        self.budget_profile = budget_profile
        require(budget_profile in PROFILE_STEPS, "unknown budget profile")
        self.steps = PROFILE_STEPS[budget_profile]
        n_segments = self.steps // SEGMENT
        budget = BUDGET_PROFILES[budget_profile][2]
        per_segment = Counter()
        for event, count in budget.items():
            per_segment[_family(event)] += count // n_segments
        rng = np.random.default_rng(seed)
        ds, self.capacity = d_segments(rows, rng, budget_profile=budget_profile)
        table = np.full((self.steps, WORLD, 87), -1, dtype="<i4")
        for seg, (pair, single) in enumerate(self.bc.segments(rng, n_segments)):
            d = ds[seg]
            require(len(d) == 28800, "D segment size")
            _partition_segment_d(d)
            p = a = j = 0
            for step in range(seg * SEGMENT, (seg + 1) * SEGMENT):
                b, n, m = CYCLE[step % 5]
                for row in table[step]:
                    row[:m] = pair[p:p + m]
                    row[m:b] = single[a:a + b - m]
                    row[b:64] = d[j:j + n]
                    row[64:64 + m] = sampler._next[row[:m]]
                    p, a, j = p + m, a + b - m, j + n
            require((p, a, j) == (33600, 33600, 28800), "segment cursor")
        self.table = np.frombuffer(table.tobytes(), dtype="<i4").reshape(table.shape)
        index = sha256(digest(self.bc.runs).encode())
        for x in (sampler.run_idx, sampler.env, sampler.t):
            index.update(x.astype("<i8").tobytes())
        for r in rows:
            index.update((repr(tuple(r)) + "\n").encode())
        self.index_sha256 = index.hexdigest()
        index.update(self.table.tobytes())
        self.sha256 = index.hexdigest()
        self.ledger = []
        totals = np.zeros((3, 576), np.int64)
        d_counts = np.zeros(len(rows), np.int64)
        for seg in range(n_segments):
            lo, hi = SEGMENT * seg, SEGMENT * (seg + 1)
            ids, follow, did = self.indices(lo, hi)
            exp = self.bc.exposure(ids, follow)
            per_lane = exp[0].reshape(64, 9).sum(1)
            require(exp[0].sum() == protected_quota(seg, n_segments)
                    and (per_lane.min() >= 1 if n_segments == 4 else per_lane.max() <= 1),
                    "old segment quota")
            totals += exp
            np.add.at(d_counts, did, 1)
            d_rows = [rows[i] for i in did]
            require(Counter(_family(r.event) for r in d_rows) == per_segment,
                    "D motion/terrain budget")
            self.ledger.append(dict(
                end=hi, bc=len(ids), pairs=len(follow), d=len(did),
                terrain=_counts(sampler.terrain[ids]), events=_counts(sampler.event[ids]),
                bc_lanes=_counts(self.bc.lanes[ids]), bc_batches=_counts(sampler.run_idx[ids]),
                d_events=_counts(r.event for r in d_rows), d_lanes=_counts(r.key[:2] for r in d_rows),
                old=exp.tolist(), prefix_sha256=self.prefix(hi)))
        check_exposure(totals)
        require(totals[0].sum() == 320 and totals[2].sum() == 2880 and d_counts.max() <= 5,
                "plan exposure mismatch")
        self.max_d = int(d_counts.max())
        self.exposure_totals = totals
        self.d_counts = d_counts
        self.d_count_histogram = {str(k): int(v) for k, v in sorted(Counter(d_counts.tolist()).items())}
        self.d_draw_counts_by_value = [
            int(np.count_nonzero(d_counts == value)) for value in range(1, 6)
        ]

    def prefix(self, end):
        return sha256(self.table[:end].tobytes()).hexdigest()

    def batch(self, step, rank):
        require(1 <= step <= self.steps and 0 <= rank < WORLD, "step/rank out of range")
        row = self.table[step - 1, rank]
        b, n, m = CYCLE[(step - 1) % 5]
        return row[:b], np.arange(m), row[64:64 + m], row[b:64]

    def indices(self, start, end):
        block = self.table[start:end]
        b = np.array([CYCLE[i % 5][0] for i in range(start, end)])
        mask = np.broadcast_to(np.arange(64) < b[:, None, None], block[:, :, :64].shape)
        f = block[:, :, 64:]
        return block[:, :, :64][mask], f[f >= 0], block[:, :, :64][~mask]

    def counters(self, end):
        ids, followers, d = self.indices(0, end)
        old = self.bc.exposure(ids, followers)
        draws = np.bincount(d, minlength=len(self.rows))
        require(draws.max() <= 5, "D prefix cap")
        return np.concatenate((old.ravel(), draws))

    def report(self):
        return dict(seed_scope="global", budget_profile=self.budget_profile, steps=self.steps,
                    sha256=self.sha256, index_sha256=self.index_sha256,
                    bc_runs=self.bc.runs, protected=self.bc.keys, segments=self.ledger,
                    capacity=self.capacity, max_d=self.max_d,
                    old_direct_total=int(self.exposure_totals[0].sum()),
                    old_follower_total=int(self.exposure_totals[1].sum()),
                    old_window_touch_total=int(self.exposure_totals[2].sum()),
                    old_window_touch_max=int(self.exposure_totals[2].max()),
                    d_draw_histogram=self.d_count_histogram)


class FrozenPlan:
    """Read-only table view reconstructed from a verified rank-0 plan broadcast."""

    def __init__(self, table, sha256, index_sha256, report):
        table = np.array(table, dtype="<i4", order="C", copy=True)
        self.budget_profile = report.get("budget_profile", "p1")
        require(self.budget_profile in PROFILE_STEPS, "unknown frozen plan profile")
        self.steps = PROFILE_STEPS[self.budget_profile]
        require(table.shape == (self.steps, WORLD, 87), "frozen plan table shape")
        table.setflags(write=False)
        self.table = table
        self.sha256 = str(sha256)
        self.index_sha256 = str(index_sha256)
        self._report = report
        require(report["sha256"] == self.sha256 and report["index_sha256"] == self.index_sha256,
                "frozen plan digest mismatch")

    def prefix(self, end):
        return sha256(self.table[:end].tobytes()).hexdigest()

    def batch(self, step, rank):
        require(1 <= step <= self.steps and 0 <= rank < WORLD, "step/rank out of range")
        row = self.table[step - 1, rank]
        b, n, m = CYCLE[(step - 1) % 5]
        return row[:b], np.arange(m), row[64:64 + m], row[b:64]

    def report(self):
        return self._report

    def batch_table_digest(self):
        return sha256(self.table.tobytes()).hexdigest()

