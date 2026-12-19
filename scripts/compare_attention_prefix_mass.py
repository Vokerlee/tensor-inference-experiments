"""Audit signed causal receive boxes at fixed precision on captured PV rows."""

from collections import Counter
import json

from attention_selective_precision import probability_error
from attention_value_certificate import PROTOCOL, heads, interval, value_summary


WIDTH = 64
DENOMINATOR = 64
MODES = ("local", "unsigned", "signed", "known", "outward16", "outward8", "nearest8")


def add(left, right):
    return tuple(a + b for a, b in zip(left, right, strict=True))


def enclosure_ok(lower, maximum, error):
    return all(a <= e <= b for a, b, e in zip(lower, maximum, error, strict=True))


def grid_for(bits, mass_upper, vmax):
    maximum = (1 << (bits - 1)) - 1
    needed = (mass_upper * vmax + DENOMINATOR * maximum - 1) // (DENOMINATOR * maximum)
    return 1 << (max(1, needed) - 1).bit_length()


def quantize(box, step, mode):
    lo, hi = box
    if mode.startswith("outward"):
        return tuple(v // step for v in lo), tuple(-(-v // step) for v in hi)

    def nearest(x):
        quotient, remainder = divmod(x, step)
        return quotient + int(2 * remainder > step or (2 * remainder == step and quotient % 2))

    return tuple(map(nearest, lo)), tuple(map(nearest, hi))


def test_row(p, values, vmax, mass_upper):
    total = sum(p)
    assert 0 < total <= mass_upper
    width = len(values[0])
    zero = (0,) * width
    data = []
    for start in range(0, len(p), WIDTH):
        block = p[start:start + WIDTH]
        vals = values[start:start + WIDTH]
        residual = probability_error(block, 4, "nearest")
        bounds = tuple(tuple(a) for a in interval(residual, [value_summary(vals, list(range(len(vals))))], True))
        actual = tuple(sum(e * v for e, v in zip(residual, column, strict=True))
                       for column in zip(*vals, strict=True))
        assert enclosure_ok(*bounds, actual)
        data.append((len(block), sum(block), bounds, actual))

    result = {}
    for mode in MODES:
        bits = 16 if mode == "outward16" else 8 if mode.endswith("8") else None
        step = grid_for(bits, mass_upper, vmax) if bits else 1
        exact, accumulated_mass = zero, 0
        lo = hi = zero
        telemetry = Counter()
        mask = []
        for size, mass, box, actual in data:
            accumulated_mass += mass
            cap = (total if mode == "known" else accumulated_mass) * vmax // DENOMINATOR
            if mode == "local":
                cap = mass * vmax // DENOMINATOR
                trial_lo, trial_hi = box
            elif mode == "unsigned":
                envelope = tuple(max(abs(a), abs(b)) for a, b in zip(*box, strict=True))
                trial_lo, trial_hi = add(lo, tuple(-v for v in envelope)), add(hi, envelope)
            elif bits:
                delta_lo, delta_hi = quantize(box, step, mode)
                trial_lo, trial_hi = add(lo, delta_lo), add(hi, delta_hi)
            else:
                trial_lo, trial_hi = add(lo, box[0]), add(hi, box[1])
            fits = all(-cap <= a * step <= b * step <= cap
                       for a, b in zip(trial_lo, trial_hi, strict=True))
            if bits:
                minimum, maximum = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
                fits &= all(minimum <= a <= b <= maximum for a, b in zip(trial_lo, trial_hi, strict=True))
            if fits:
                exact = add(exact, actual)
                if mode != "local":
                    lo, hi = trial_lo, trial_hi
                telemetry["positions"] += size
                telemetry["blocks"] += 1
            if bits:
                contained = enclosure_ok(tuple(v * step for v in lo), tuple(v * step for v in hi), exact)
                telemetry["escaped_prefixes"] += not contained
                if mode.startswith("outward"):
                    assert contained
            if mode != "known":
                violated = max(map(abs, exact)) * DENOMINATOR > accumulated_mass * vmax
                telemetry["unsafe_prefixes"] += violated
                if mode != "nearest8":
                    assert not violated
            mask.append(bool(fits))

        # Reconstruct the represented input directly from the selected
        # chunks, independently of the running accumulator.
        changed = []
        for start, narrow in zip(range(0, len(p), WIDTH), mask, strict=True):
            block = p[start:start + WIDTH]
            residual = probability_error(block, 4, "nearest") if narrow else [0] * len(block)
            changed.extend(x + e for x, e in zip(block, residual, strict=True))
        direct = tuple(sum((b - a) * v for a, b, v in zip(p, changed, col, strict=True))
                       for col in zip(*values, strict=True))
        assert exact == direct
        unsafe = max(map(abs, direct)) * DENOMINATOR > total * vmax
        telemetry["unsafe_final"] += unsafe
        if mode != "nearest8":
            assert not unsafe
        result[mode] = dict(telemetry, mask=mask, state_bytes=len(zero)*2*bits//8 if bits else None)
    return result


def main():
    rows = []
    totals = {mode: Counter() for mode in MODES}
    for head, probabilities, values, exponent, _ in heads(json.loads(PROTOCOL.read_bytes())):
        assert exponent <= 0
        mass_upper = 2 << -exponent
        vmax = max(max(map(abs, row)) for row in values)
        for query, row in enumerate(probabilities):
            results = test_row(row, values, vmax, mass_upper)
            rows.append(dict(head=head, query=query, positions=len(row), modes=results))
            for mode, counts in results.items():
                totals[mode].update({k: v for k, v in counts.items() if isinstance(v, int) and k != "state_bytes"})
    assert len(rows) == 48
    assert totals["known"]["positions"] == 22369, totals["known"]
    assert sum(row["positions"] for row in rows) == 30960
    print(json.dumps(dict(totals=totals, rows=rows), indent=2))


if __name__ == "__main__":
    main()
