"""Model checkpoint admission and paid wide replay after a finite result."""

from dataclasses import dataclass
from math import ceil

from observed_receiver_box import (
    Box, compress_error, difference, joint_risk, minimum_joint_risk, reference_box, relu_box, risk_at, separate_risk,
)


DIVISORS = (16, 32, 64)
ENCODINGS = ("exact", "e8", "e4", "fine8")
CHUNK = 32


@dataclass(frozen=True)
class Assessment:
    truth: int
    joint: int
    separate: int

    prospective: int | None = None


def view(domain, values, boxes, receiver):
    observed = tuple(item.observed for item in values)
    exact = tuple(item.exact for item in values)
    if receiver == "local":
        return observed, exact, boxes
    relu = lambda row: tuple(max(0, v) for v in row)
    candidate, truth = relu(observed), relu(exact)
    bands = tuple(relu_box(box) for box in boxes)
    if receiver == "relu":
        return candidate, truth, bands
    assert receiver == "relu-difference" and domain in ("gemm", "gemm-fixed", "sana")
    step = 128 if domain.startswith("gemm") else 1
    assert len(candidate) % (2 * step) == 0
    pairs = [(base + i, base + i + step) for base in range(0, len(candidate), 2 * step) for i in range(step)]
    return (tuple(candidate[b] - candidate[a] for a, b in pairs),
            tuple(truth[b] - truth[a] for a, b in pairs),
            tuple(difference(bands[a], bands[b]) for a, b in pairs))


def assess(case):
    receivers = ("local",) if case["domain"] == "wan" else ("local", "relu", "relu-difference")
    results = {}
    for mode, values in case["values"].items():
        originals = tuple(item.error for item in values)
        alternatives = {}
        for encoding in ENCODINGS:
            if encoding == "exact":
                errors = originals
            else:
                pieces = tuple(item.fine for item in values) if encoding == "fine8" else originals
                bits = int(encoding[-1])
                errors = tuple(band for start in range(0, len(pieces), CHUNK)
                               for band in compress_error(pieces[start:start + CHUNK], bits)[0])
            references = tuple(reference_box(value.observed, error) for value, error in zip(values, errors, strict=True))
            for receiver in receivers:
                observed, exact, boxes = view(case["domain"], values, references, receiver)
                assert all(box.contains(ref) for box, ref in zip(boxes, exact, strict=True))
                for divisor in DIVISORS:
                    prediction = tuple(v.fine_prospective if encoding == "fine8" else v.prospective for v in values)
                    lower = (minimum_joint_risk(prediction, errors, divisor)
                             if receiver == "local" and all(box is not None for box in prediction) else None)
                    truth = sum(risk_at(y, r, divisor) for y, r in zip(observed, exact, strict=True))
                    joint = joint_risk(observed, boxes, divisor)
                    separate = separate_risk(observed, boxes, divisor)
                    assert truth <= joint <= separate
                    assert lower is None or lower <= joint
                    alternatives[encoding, receiver, divisor] = Assessment(truth, joint, separate, lower)
        results[mode] = alternatives
    return results


def bytes_and_work(case, mode, encoding):
    values = case["values"][mode]
    n = len(values)
    issue, width = case["source_groups"][mode]
    assert width in (128, 256)
    if encoding == "exact":
        width = 1 + max(max(abs(item.error.lo), abs(item.error.hi)).bit_length() for item in values)
        message = ceil(2 * width * n / 8)
    else:
        bits = int(encoding[-1])
        message = ceil(2 * bits * n / 8) + 4 * ceil(n / CHUNK)
    updates = sum(x.fine_updates if encoding == "fine8" else x.packets for x in values)
    return dict(raw=case["raw_bytes"], values=4 * n, bounds=message, issues=issue, updates=updates,
                endpoints=2 * n, operand_bytes=issue * 256)


def pooled(batch, mode, key, field, unit):
    risks = []
    for case, results in batch:
        record = results[mode][key]
        value = getattr(record, field)
        if value is None:
            return None
        risks.append(value << (2 * (case["unit"] - unit)))
    return sum(risks)


def service(batch, mode, encoding, descriptor_rate, endpoint_rate):
    items = tuple(bytes_and_work(case, mode, encoding) for case, _ in batch)
    array = sum(x["issues"] for x in items)
    observe = sum(ceil(x["updates"] / descriptor_rate) for x in items)
    check = ceil(sum(x["endpoints"] for x in items) / endpoint_rate)
    return dict(ticks=array + observe + check, issues=array, observation=observe, check=check,
                retention=sum(x["raw"] + x["values"] + x["bounds"] for x in items),
                return_storage=sum(x["values"] + x["bounds"] for x in items),
                operand_bytes=sum(x["operand_bytes"] for x in items))


def selective_retries(batch, mode, key, field, unit, credit, rates):
    """Retry a current high-debt block; future wide scores are still hidden."""
    encoding, _, _ = key
    debts = [pooled((row,), mode, key, field, unit) for row in batch]
    selected = [mode] * len(batch)
    costs = [service((row,), "wide", encoding, *rates) for row in batch]
    attempts = []
    scans = 0
    while credit + sum(debts) > 0:
        active = [i for i, current in enumerate(selected) if current == mode]
        if not active:
            break
        # The cost is fixed by the wide plan. Only debt already observed
        # in the current group goes into this ranking.
        scans += 1
        worst = max(active, key=lambda i: (debts[i], -costs[i]["ticks"], -i))
        selected[worst] = "wide"
        attempts.append(costs[worst])
        debts[worst] = pooled((batch[worst],), "wide", key, field, unit)
    return sum(debts), selected, attempts, scans


def replay(sequence, mode, key, field, checkpoint, capacity, rates, selective=False, precheck=False):
    encoding, _, _ = key
    unit = min(case["unit"] for case, _ in sequence)
    spent = dict(ticks=0, issues=0, operand_bytes=0, accepted=0, retried=0, capacity_fallback=0,
                 completed=0, finite_blocks=0, worst=0, peak=0, wide_cases=0, selection_ticks=0)
    credit = true_credit = 0
    spent["capacity_blocked"] = spent["precheck_bypass"] = spent["precheck_ticks"] = 0
    for start in range(0, len(sequence), checkpoint):
        batch = sequence[start:start + checkpoint]
        speculative = service(batch, mode, encoding, *rates)
        fallback = service(batch, "wide", encoding, *rates)
        # Raw words survive until release only for a speculative issue.
        # A predetermined wide-only block releases each raw source at readout.
        speculative_peak = max(speculative["retention"], fallback["retention"])
        capacity_ok = mode != "wide" and speculative_peak <= capacity
        wide_peak = fallback["return_storage"] + max(case["raw_bytes"] for case, _ in batch)
        if not capacity_ok and wide_peak > capacity:
            spent["capacity_blocked"] += 1
            break
        prospective = pooled(batch, mode, key, "prospective", unit) if precheck and capacity_ok else None
        precheck_ticks = 0
        bypass = prospective is not None and credit + prospective > 0
        if prospective is not None:
            endpoints = sum(len(case["values"][mode]) for case, _ in batch)
            precheck_ticks = ceil(8 * endpoints / rates[1])
            if bypass:
                precheck_ticks += speculative["observation"]
                spent["precheck_bypass"] += 1
        spent["precheck_ticks"] += precheck_ticks
        spent["ticks"] += precheck_ticks
        attempted = capacity_ok and not bypass
        branch = speculative if attempted else fallback
        if mode != "wide" and not capacity_ok:
            spent["capacity_fallback"] += 1
        choice = mode if attempted else "wide"
        selected = [choice] * len(batch)
        candidate = pooled(batch, choice, key, field, unit)
        executed = [branch]
        scans = 0
        tried_wide = not attempted
        if attempted and credit + candidate > 0:
            spent["retried"] += 1
            tried_wide = True
            if selective:
                candidate, selected, attempts, scans = selective_retries(batch, mode, key, field, unit, credit, rates)
                executed.extend(attempts)
            else:
                selected[:] = ["wide"] * len(batch)
                candidate = pooled(batch, "wide", key, field, unit)
                executed.append(fallback)
        spent["wide_cases"] += sum(choice == "wide" for choice in selected)
        spent["selection_ticks"] += scans
        spent["ticks"] += scans
        success = credit + candidate <= 0
        for option in executed:
            for field_name in ("ticks", "issues", "operand_bytes"):
                spent[field_name] += option[field_name]
        peak = speculative["retention"] if capacity_ok else wide_peak
        if capacity_ok and tried_wide:
            peak = max(peak, fallback["retention"])
            assert peak <= capacity
        spent["peak"] = max(spent["peak"], peak)
        spent["worst"] = max(spent["worst"], precheck_ticks + scans + sum(x["ticks"] for x in executed))
        if not success:
            break
        credit += candidate
        true_credit += sum(pooled((row,), choice, key, "truth", unit)
                           for row, choice in zip(batch, selected, strict=True))
        assert true_credit <= credit <= 0
        spent["accepted"] += 1
        spent["completed"] += len(batch)
        spent["finite_blocks"] += int(attempted and not tried_wide)
    spent["success"] = spent["completed"] == len(sequence)
    return spent
