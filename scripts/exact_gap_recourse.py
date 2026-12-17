"""Nonanticipating representation choices before a format report."""

from collections import defaultdict
from itertools import product

from exact_operand_gap import Gap, Option, Service, menus, minimum


def narrow_option(gap, horizon, prefix, reveal, service):
    """Keep the exact suffix until a report permits discarding it."""
    encoded = gap.first + service.encode
    admitted = max(encoded, reveal)
    if gap.packed_bytes is None or gap.next_use < admitted:
        return None
    resident = [0] * horizon
    resident[gap.first:encoded] = [gap.raw_bytes] * service.encode
    resident[encoded:admitted] = [gap.packed_bytes] * (admitted - encoded)
    resident[admitted:gap.next_use] = [prefix] * (gap.next_use - admitted)
    scratch = [0] * horizon
    scratch[gap.first:encoded] = [gap.packed_bytes] * service.encode
    if service.shared:
        resident = [a + b for a, b in zip(resident, scratch, strict=True)]
        scratch = [0] * horizon
    lease = ((1 << service.encode) - 1) << gap.first
    return Option("narrow", tuple(resident), tuple(scratch), (lease, 0, 0), service.codec_cost)


def history(option, reveal):
    before = (1 << reveal) - 1
    # In-flight operations cannot be cancelled by the report. An operation
    # that started before the report has to keep its full reserved interval.
    return (option.resident[:reveal], option.temporary[:reveal],
            tuple(lease if lease & before else 0 for lease in option.leases))


def paired_option(accept, reject):
    horizon = len(accept.resident)
    return Option(accept.name + "/" + reject.name, accept.resident + reject.resident,
                  accept.temporary + reject.temporary,
                  tuple(a | b << horizon for a, b in zip(accept.leases, reject.leases, strict=True)),
                  accept.cost + reject.cost)


def compatible(accept, reject, reveal):
    per_operand = []
    for yes, no in zip(accept, reject, strict=True):
        by_history = defaultdict(list)
        for option in no:
            by_history[history(option, reveal)].append(option)
        pairs = (paired_option(option, unchanged)
                 for option in yes for unchanged in by_history[history(option, reveal)])
        per_operand.append(tuple(sorted(set(pairs), key=lambda x: (x.cost, x.name, x.leases))))
    return tuple(per_operand)


def paired(gaps, mask, prefix, reveal, cap, service):
    assert 0 < reveal <= max(gap.next_use for gap in gaps)
    reject = menus(gaps, service, "both")
    horizon = len(reject[0][0].resident)
    accept = []
    for allowed, gap, options in zip(mask, gaps, reject, strict=True):
        low = narrow_option(gap, horizon, prefix, reveal, service)
        accept.append((() if low is None else (low,)) if allowed else options)
    rejections = minimum(reject, cap, service)
    admissions = minimum(accept, cap, service) if all(accept) else dict(cost=None)
    joint = compatible(accept, reject, reveal)
    combined = minimum(joint, cap, service) if all(joint) else dict(cost=None)
    if combined["cost"] is not None:
        assert admissions["cost"] is not None and rejections["cost"] is not None
        assert combined["cost"] >= admissions["cost"] + rejections["cost"]
    return dict(accept=admissions, reject=rejections, joint=combined)


def witness():
    gaps = (Gap(0, 5, 384, None), Gap(1, 6, 256, None), Gap(3, 4, None, None))
    service = Service(encode=2, decode=2)
    result = paired(gaps, (True, False, False), 264, 3, 1290, service)
    assert result["accept"]["cost"] == 3 and result["reject"]["cost"] == 3
    assert result["joint"]["cost"] is None
    return result


def learned_pairs(captured):
    rows = {row["row"]: row["int8_total"] for row in captured["rows"]}
    adjacent = [pair for pair in captured["diagonal_positive"] if pair["pairing"] == "adjacent"]
    assert len(adjacent) == 24
    records = []
    for index, lead, reveal, reduction in product(range(0, 24, 3), (0, 3), (1, 2, 3), (64, 128, 256)):
        cohort = adjacent[index:index + 3]
        mask = [next(v["int8_guard"] for v in pair["decisions"] if v["divisor"] == 64) for pair in cohort]
        gaps = [Gap(i, i + 3 + lead, rows[pair["right"]], i + 3 + lead)
                for i, pair in enumerate(cohort)]
        cap = len(cohort) * 512 - reduction
        result = paired(gaps, mask, 260, reveal, cap, Service())
        records.append(dict(row=index, lead=lead, mask=mask, reveal=reveal, capacity=cap, result=result))
    return records
