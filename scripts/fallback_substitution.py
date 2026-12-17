"""Capacity-monotone substitution certificates for optional narrow operands."""

from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from itertools import product

from exact_gap_recourse import compatible, history, narrow_option
from exact_operand_gap import Gap, Service, menus, minimum


def subsets(count):
    return tuple(tuple(bool(mask & (1 << index)) for index in range(count)) for mask in range(1 << count))


def subordinate(narrow, exact, reveal):
    """Equal prefix and no increase of any byte or service coordinate."""
    return (narrow is not None
            and history(narrow, reveal) == history(exact, reveal)
            and all(a <= b for a, b in zip(narrow.resident, exact.resident, strict=True))
            and all(a <= b for a, b in zip(narrow.temporary, exact.temporary, strict=True))
            and all(not (a & ~b) for a, b in zip(narrow.leases, exact.leases, strict=True)))


def restrict_exact(reject, narrow, mask, reveal):
    return tuple(tuple(choice for choice in options if not take or subordinate(low, choice, reveal))
                 for options, low, take in zip(reject, narrow, mask, strict=True))


def plan_cost(options, cap, service):
    return minimum(options, cap, service)["cost"] if all(options) else None


def optimize_envelope(reject, narrow, reveal, cap, service):
    """Find a minimum-cost exact fallback among maximum-cardinality envelopes."""
    penalty = 1 + sum(max(choice.cost for choice in options) for options in reject)
    flags = tuple(tuple(subordinate(low, choice, reveal) for choice in options)
                  for low, options in zip(narrow, reject, strict=True))
    scored = tuple(tuple(replace(choice, cost=choice.cost + (0 if enabled else penalty))
                         for choice, enabled in zip(options, capability, strict=True))
                   for options, capability in zip(reject, flags, strict=True))
    result = minimum(scored, cap, service)
    if result["cost"] is None:
        return None
    enabled = []
    chosen_cost = 0
    for name, leases, options, allowed in zip(result["modes"], result["slots"], reject, flags, strict=True):
        found = [i for i, choice in enumerate(options) if (name, tuple(leases)) == (choice.name, choice.leases)]
        index, = found
        enabled.append(allowed[index])
        chosen_cost += options[index].cost
    assert result["cost"] == chosen_cost + penalty * (len(reject) - sum(enabled))
    return dict(mask=enabled, fallback_cost=chosen_cost)


def per_history(options, reveal):
    table = defaultdict(list)
    for choice in options:
        table[history(choice, reveal)].append(choice)
    return {key: tuple(value) for key, value in table.items()}


def factor_joint(accept, reject, reject_profiles, reveal, solve):
    """Match histories first, then solve the two conditional schedules independently."""
    lower_yes, lower_no = solve(accept), solve(reject)
    if lower_yes is None or lower_no is None:
        return None
    lower = lower_yes + lower_no
    accept_profiles = tuple(per_history(options, reveal) for options in accept)
    common = tuple(tuple(key for key in yes if key in no)
                   for yes, no in zip(accept_profiles, reject_profiles, strict=True))
    best = None
    for prefix in product(*common):
        reject = tuple(layer[key] for layer, key in zip(reject_profiles, prefix, strict=True))
        cost_no = solve(reject)
        if cost_no is None or (best is not None and cost_no + lower_yes >= best):
            continue
        yes = tuple(layer[key] for layer, key in zip(accept_profiles, prefix, strict=True))
        cost_yes = solve(yes)
        if cost_yes is not None:
            cost = cost_yes + cost_no
            best = cost if best is None else min(best, cost)
            if best == lower:
                break
    return best


def families(gaps, prefix, reveal, cap, service, *, crosscheck=False):
    reject = menus(gaps, service, "both")
    horizon = len(reject[0][0].resident)
    narrow = tuple(narrow_option(gap, horizon, prefix, reveal, service) for gap in gaps)
    envelope = optimize_envelope(reject, narrow, reveal, cap, service)
    reject_profiles = tuple(per_history(options, reveal) for options in reject)

    @lru_cache(maxsize=256)
    def solve(options):
        return plan_cost(options, cap, service)

    records = []
    for mask in subsets(len(gaps)):
        expected = tuple((() if low is None else (low,)) if required else options
                         for required, low, options in zip(mask, narrow, reject, strict=True))
        exact = restrict_exact(reject, narrow, mask, reveal)
        scoped = solve(exact)
        before = all(not required or gap.first < reveal for required, gap in zip(mask, gaps, strict=True))
        complete = before and all(gap.raw_bytes >= prefix and (gap.packed_bytes is None or gap.packed_bytes >= prefix)
                                  for gap in gaps)
        paired = (None if complete and scoped is None and not crosscheck
                  else factor_joint(expected, reject, reject_profiles, reveal, solve))
        if crosscheck:
            assert paired == plan_cost(compatible(expected, reject, reveal), cap, service)
        if scoped is not None:
            assert paired is not None
        if complete:
            assert (scoped is None) == (paired is None)
        records.append(dict(mask=mask, fallback=scoped, joint=paired, all_starts_before_report=before))
    maximum = max((sum(row["mask"]) for row in records if row["fallback"] is not None), default=-1)
    assert (sum(envelope["mask"]) if envelope else -1) == maximum
    if envelope:
        assert envelope["fallback_cost"] == min(row["fallback"] for row in records
                                               if row["fallback"] is not None and sum(row["mask"]) == maximum)
    return dict(max_envelope=envelope, masks=records)


def contained(left, right):
    return all(not a or b for a, b in zip(left, right, strict=True))


def controls():
    checked = equivalent = envelope_complete = beyond = 0
    witness = None
    for shifts, decode, scratch, reveal, cap in product(
            ((0, 1, 2), (0, 2, 4), (0, 0, 2)), (1, 2), (False, True), (1, 2, 3), (768, 1024, 1280)):
        gaps = tuple(Gap(start, 5 + i, 256 + i * 64, 5 + i) for i, start in enumerate(shifts))
        service = Service(decode=decode, shared=scratch)
        shapes = families(gaps, 132, reveal, cap, service, crosscheck=True)
        accepted = {tuple(row["mask"]) for row in shapes["masks"] if row["fallback"] is not None}
        assert all(candidate in accepted for row in accepted for candidate in subsets(len(gaps))
                   if contained(candidate, row))
        for row in shapes["masks"]:
            checked += 1
            equivalent += row["all_starts_before_report"]
            envelope_complete += (row["fallback"] is None) == (row["joint"] is None)
            if row["joint"] is not None and row["fallback"] is None:
                beyond += 1
                if witness is None:
                    witness = dict(gaps=[vars(gap) for gap in gaps], service=vars(service),
                                   cap=cap, reveal=reveal, row=row)
    assert beyond
    return dict(checked=checked, equivalent=equivalent, envelope_complete=envelope_complete,
                late_new_service=beyond, witness=witness)
