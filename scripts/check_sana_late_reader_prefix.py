"""Search causal reader prefixes with the archived SANA bank and queue model."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import round_bf16
from sana_residual_bank_last_read import LANES, PANELS, ROOT, WORD, bank_map, panel_arrays


REPORTS = ROOT / "reports/statistics"
PRIOR = REPORTS / "2026-12-20-shared-original-capture/result-sana.json"
BASE = REPORTS / "2026-12-20-sana-residual-bank-last-read/result.json"
CAPTURE = REPORTS / "2026-12-02-sana-causal-projection-risk/sana-projection-capture-20261202"
COUNT = PANELS * 2
TARGET = 32
ZERO = (0, 0, (0, 0), 0)


def indices(bits):
    return [i for i in range(COUNT) if bits & (1 << i)]


@dataclass(frozen=True)
class Policy:
    stripe: str
    banks: tuple
    staging: int
    extra: int
    placement: str

    @property
    def footprint(self):
        return (sum(self.banks) + self.staging + self.extra + 2) * WORD


class Prefix:
    def __init__(self, policy, disclose, horizon, row_deadlines):
        self.policy = policy
        self.disclose = disclose
        self.horizon = horizon
        self.row_deadlines = row_deadlines
        self.bank = bank_map(2, policy.stripe)
        self.prefix = [[sum(x == b for x in self.bank[:n]) for n in range(COUNT + 1)] for b in range(2)]

    def fits(self, r, w, drain, held, need):
        if w > r or r - w + max(0, held.bit_count() - self.policy.extra) > self.policy.staging:
            return False
        raw = indices(need & ~held & ((1 << r) - 1))
        if self.policy.placement == "alias" and any(i < w for i in raw):
            return False
        for bank, counts in enumerate(self.prefix):
            occupants = counts[-1] - counts[r] + sum(self.bank[i] == bank for i in raw)
            occupants += counts[w] - sum(counts[row * PANELS + d] - counts[row * PANELS]
                                         for row, d in enumerate(drain))
            if occupants > self.policy.banks[bank]:
                return False
        return True

    def moves(self, t, state, need, *, disclosed):
        r, w, drain, held = state
        arrived = min(COUNT, t + 1)
        if arrived - r > 2:
            return
        raw = indices(need & ~held)
        for write in (False, True) if w < r else (False,):
            if write and self.policy.placement == "pool":
                # No release from a different event on this bank can happen
                # in the same tick as this write.
                if not self.fits(r, w + 1, drain, held, need):
                    # A second-bank read may free a staging word but cannot
                    # free the bank of this write. A write itself frees one
                    # staging word, so the guard is always legitimate here.
                    continue
            for read in (False, True) if r < arrived else (False,):
                actions = tuple((name, index) for name, take, index in (("write", write, w), ("read", read, r)) if take)
                busy = {self.bank[index] for _, index in actions}
                if len(busy) != len(actions):
                    continue
                for row in (-1, 0, 1):
                    order = actions
                    after = list(drain)
                    banks = busy.copy()
                    if row >= 0:
                        if w < (row + 1) * PANELS or drain[row] == PANELS:
                            continue
                        index = row * PANELS + drain[row]
                        if self.bank[index] in banks:
                            continue
                        banks.add(self.bank[index])
                        after[row] += 1
                        order += (("drain", index),)
                    variants = [(held, need, order)]
                    if read and r in raw:
                        variants.append((held | (1 << r), need, order + (("tap", r),)))
                    for i in raw:
                        if self.bank[i] not in banks:
                            variants.append((held | (1 << i), need, order + (("copy", i),)))
                            if disclosed:
                                variants.append((held, 0, order + (("late_raw", i),)))
                    if disclosed and held and not write:
                        variants.append((0, 0, order + (("late_saved", held.bit_length() - 1),)))
                    new_w = w + write
                    if any(t + 1 >= stop and new_w < (row + 1) * PANELS
                           for row, stop in enumerate(self.row_deadlines)):
                        continue
                    for saved, remaining, ops in variants:
                        following = r + read, new_w, tuple(after), saved
                        if self.fits(*following, remaining):
                            yield following, remaining, ops

    @lru_cache(maxsize=None)
    def suffix(self, t, state, need):
        if state[:3] == (COUNT, COUNT, (PANELS, PANELS)) and not need:
            return t, ()
        drain = state[2]
        if t >= self.horizon or t + 2 * PANELS - sum(drain) > self.horizon:
            return None
        best = None
        for after, remaining, ops in self.moves(t, state, need, disclosed=True):
            child = self.suffix(t + 1, after, remaining)
            if child is not None and (best is None or child[0] < best[0]):
                best = child[0], (ops, *child[1])
        return best

    def prefix_states(self, initial, start, stop, need):
        front = {initial: ()}
        profiles = []
        for tick in range(start, stop):
            next_front = {}
            for state, path in front.items():
                for after, _, ops in self.moves(tick, state, need, disclosed=False):
                    next_front.setdefault(after, (*path, ops))
            front = next_front
            profiles.append(len(front))
        return front, profiles

    def solve(self, options, *, initial=ZERO, start=0):
        common = sum(1 << i for i in options)
        front, profiles = self.prefix_states(initial, start, self.disclose, common)
        best = None
        minima = []
        for state, path in front.items():
            r, w, drain, saved = state
            minima.append(saved.bit_count())
            endings = {}
            for request in (*options, None):
                need = (1 << request) if request is not None else 0
                after = (r, w, drain, saved & need)
                outcome = self.suffix(self.disclose, after, need)
                if outcome is None:
                    break
                endings[request] = outcome
            if len(endings) != len(options) + 1:
                continue
            score = max(finish for finish, _ in endings.values()), saved.bit_count()
            if best is None or score < best["score"]:
                best = dict(score=score, prefix=path, branches={str(k): v[1] for k, v in endings.items()}, boundary=state)
        self.suffix.cache_clear()
        return dict(prefix_states=profiles, minimum_saved=min(minima, default=None), best=best)


def policies(budget):
    for stripe in ("stream", "panel", "same"):
        mapping = bank_map(2, stripe)
        raw = tuple(mapping.count(i) for i in range(2))
        for staging in (1, 2):
            for extra in range((budget // WORD) - COUNT - 2 - staging + 1):
                spare = budget // WORD - COUNT - 2 - staging - extra
                for bank0 in range(spare + 1):
                    banks = (raw[0] + bank0, raw[1] + spare - bank0)
                    for placement in ("alias", "pool"):
                        if placement == "alias" and spare:
                            continue
                        yield Policy(stripe, banks, staging, extra, placement)


def trial(budget, support, disclose, horizon, row_deadlines):
    chosen = None
    summary = []
    for policy in policies(budget):
        test = Prefix(policy, disclose, horizon, row_deadlines).solve(support)
        best = test.pop("best")
        summary.append(dict(policy=vars(policy), feasible=bool(best), **test))
        if best is not None and (chosen is None or best["score"] < chosen["score"]):
            chosen = dict(policy=vars(policy), **best)
    return dict(chosen=chosen, support=support, budget=budget, horizon=horizon, row_deadlines=row_deadlines, results=summary)


def latest_hint(support, disclose, budget, horizon, deadlines, split):
    groups = ((split,), tuple(i for i in support if i != split))
    demand = sum(1 << i for i in support)
    widths = {g: sum(1 << i for i in g) for g in groups}

    def at_tick(tick):
        for policy in policies(budget):
            model = Prefix(policy, disclose, horizon, deadlines)
            before, _ = model.prefix_states(ZERO, 0, tick, demand)
            for state, path in before.items():
                r, w, drain, saved = state
                alternatives = []
                for group in groups:
                    initial = r, w, drain, saved & widths[group]
                    outcome = model.solve(group, initial=initial, start=tick)["best"]
                    if outcome is None:
                        break
                    alternatives.append(dict(policy=vars(policy), support=group,
                                             **(outcome | {"prefix": (*path, *outcome["prefix"])})))
                if len(alternatives) == 2:
                    return alternatives
        return None

    lo, hi = 0, disclose
    witness = at_tick(lo)
    if witness is None:
        return dict(split=split, latest=None)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        attempt = at_tick(mid)
        if attempt is None:
            hi = mid
        else:
            lo, witness = mid, attempt
    return dict(split=split, latest=lo, unavailable_at=hi, alternatives=witness)


def run():
    source = PRIOR.read_bytes()
    prior = json.loads(source)["unknown_support"]
    base = json.loads(BASE.read_bytes())
    archive = (CAPTURE / "report.json.gz").read_bytes()
    assert sha256(archive).hexdigest() == base["archive_sha256"]
    support, disclose = tuple(map(int, prior["candidates"])), prior["disclose"]
    control, = [r for r in base["plans"] if r.get("feasible") and r["alias"] and r["banks"] == 2
                and r["input_striping"] == "stream" and r["drains"] and r["queue_limit"] == 2
                and r["interval"] == 1 and r["stages"] == 2]
    strict = tuple(control["row_ready_ticks"][str(i)] for i in range(2))
    assert control["ticks"] == TARGET and len(support) == 3
    settings = [(5632, (i,), TARGET, strict) for i in support]
    settings += [(5632, support, TARGET, strict), (5632, support, TARGET, ()),
                 (5888, support, TARGET, strict), (5632, support, 38, ())]
    pairs = ((support[0], support[1]), (support[0], support[2]), (support[1], support[2]))
    settings += [(5632, pair, TARGET, strict) for pair in pairs]
    rows = [trial(budget, mask, disclose, horizon, limits) for budget, mask, horizon, limits in settings]
    comparisons = []
    for budget, deadlines in ((5632, strict), (5632, ()), (5888, strict)):
        singles = [trial(budget, (i,), disclose, 38, deadlines) for i in support]
        rows.extend(singles)
        if any(row["chosen"] is None for row in singles):
            comparisons.append(dict(budget=budget, row_deadlines=deadlines, oracle_bound=None))
            continue
        oracle_bound = max(row["chosen"]["score"][0] for row in singles)
        common = trial(budget, support, disclose, oracle_bound, deadlines)
        grouped = [trial(budget, pair, disclose, oracle_bound, deadlines) for pair in pairs]
        rows.extend([common, *grouped])
        comparisons.append(dict(budget=budget, row_deadlines=deadlines, oracle_bound=oracle_bound,
                                common=common["chosen"] is not None,
                                admissible_one_bit_groups=[row["support"] for row in grouped if row["chosen"] is not None]))
    matched = comparisons[0]
    hint = latest_hint(support, disclose, matched["budget"], matched["oracle_bound"], strict, support[0])
    call = json.loads(gzip.decompress(archive))["calls"][0]
    values, projection, gate = panel_arrays(CAPTURE, call)
    original = values[:2].reshape(-1, LANES)
    expected = round_bf16(values[:2] + round_bf16(projection[:2] * gate)).reshape(-1, LANES)
    checks = 0
    for row in rows:
        if row["chosen"] is not None:
            checks += audit(row["chosen"], disclose, row["support"], original, expected)
    if hint["latest"] is not None:
        for alternative in hint["alternatives"]:
            checks += audit(alternative, disclose, support, original, expected,
                            narrowed=(hint["latest"], alternative["support"]))
    return dict(disclose=disclose, hint=hint, parent_sha256=sha256(source).hexdigest(), rows=rows, matched_oracle_comparisons=comparisons, verified_branches=checks)


def audit(witness, disclose, support, original, expected, *, narrowed=None):
    p = Policy(**witness["policy"])
    mapping = bank_map(2, p.stripe)
    initial = {i: (mapping[i], mapping[:i].count(mapping[i])) for i in range(COUNT)}
    prefixes = set()
    count = 0
    for request, tail in witness["branches"].items():
        request = int(request) if request != "None" else None
        raw = {i: (slot, original[i].copy()) for i, slot in initial.items()}
        outputs, pending, captured, drained = {}, {}, {}, {}
        next_read, next_write = 0, 0
        wanted, answered = set(support), False
        for tick, events in enumerate((*witness["prefix"], *tail)):
            if narrowed is not None and tick == narrowed[0]:
                wanted = set(narrowed[1])
                captured = {i: value for i, value in captured.items() if i in wanted}
                raw = {i: record for i, record in raw.items() if i >= next_read or i in wanted - captured.keys()}
            if tick == disclose:
                prefixes.add(tuple(sorted((i, address) for i, (address, _) in outputs.items())))
                wanted = {request} if request is not None else set()
                captured = {i: value for i, value in captured.items() if i in wanted}
                raw = {i: record for i, record in raw.items() if i >= next_read or i in wanted - captured.keys()}
            assert min(COUNT, tick + 1) - next_read <= 2
            access = []
            for op, i in events:
                if op in ("read", "write", "drain", "copy", "late_raw"):
                    access.append(mapping[i])
                if op == "read":
                    assert i == next_read and i <= tick
                    assert raw[i][1].tobytes() == original[i].tobytes()
                    pending[i] = expected[i].copy()
                    next_read += 1
                elif op == "write":
                    assert i == next_write and i in pending
                    used = {slot for slot, _ in (*raw.values(), *outputs.values())}
                    if p.placement == "alias":
                        slot = initial[i]
                    else:
                        slot = next((mapping[i], a) for a in range(p.banks[mapping[i]]) if (mapping[i], a) not in used)
                    assert slot not in used
                    outputs[i] = slot, pending.pop(i)
                    next_write += 1
                elif op == "drain":
                    assert (i // PANELS + 1) * PANELS <= next_write
                    drained[i] = outputs.pop(i)[1]
                elif op in ("tap", "copy"):
                    assert i in wanted and i not in captured
                    if op == "tap":
                        assert ("read", i) in events
                    captured[i] = raw[i][1].copy()
                elif op in ("late_raw", "late_saved"):
                    assert tick >= disclose and request == i and not answered
                    if op == "late_saved":
                        assert not any(action == "write" for action, _ in events)
                    value = raw[i][1] if op == "late_raw" else captured.pop(i)
                    assert value.tobytes() == original[i].tobytes()
                    answered = True
                    wanted.clear()
                else:
                    raise ValueError(op)
            raw = {i: record for i, record in raw.items() if i >= next_read or i in wanted - captured.keys()}
            assert len(access) == len(set(access))
            assert len(pending) + max(0, len(captured) - p.extra) <= p.staging
        assert answered == (request is not None) and not pending and not outputs and not raw
        assert all(drained[i].tobytes() == expected[i].tobytes() for i in range(COUNT))
        count += 1
    assert len(prefixes) == 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":"), sort_keys=True) + "\n")
