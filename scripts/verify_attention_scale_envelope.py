"""Measure a one-pass moment certificate before the packet scale is resolved."""

import argparse
from bisect import bisect_left
from hashlib import sha256
from io import BytesIO
from math import ceil
import json
from pathlib import Path
from zipfile import ZipFile

from attention_common_path_guard import PROTOCOL, ceil_div, ceil_root, error_bounds, matched, profile, reduce_error
from attention_packet_operands import E4_CODES, e4_encode
from attention_value_certificate import CAPTURE, PROTOCOL as CAPTURE_SPEC, array
from compare_attention_protected_path import ROOT, archive


PARENT = ROOT / "reports/statistics/2026-12-20-attention-ingress-deadline/unified.json"
CAP_BITS = tuple(range(8))
CASES = (18, 21)


def shift_for(value):
    shift = value.bit_length() - 9
    while 448 << max(0, shift) < value << max(0, -shift):
        shift += 1
    return shift


def fixed_round(value, shift):
    quantum = 1 << max(0, shift - 9)
    divisor = 1 << max(0, 9 - shift)
    upper = bisect_left(E4_CODES, ceil_div(value * divisor, quantum))
    assert upper < len(E4_CODES)
    lower = max(0, upper - 1)
    code = min((lower, upper), key=lambda k: (abs(E4_CODES[k] * quantum - value * divisor), k % 2))
    decoded, remainder = divmod(E4_CODES[code] * quantum, divisor)
    assert not remainder
    return decoded


def envelope(values, upper, grid=None):
    """Observe at a fixed cap, counting only contributions safe at every finer scale."""
    cap_shift = shift_for(upper)
    peak = 0
    low = high = upper_q = 0
    lower_exact = upper_exact = upper_q_exact = 0
    enclosed = exact_groups = hypotheses = 0
    hypothesis_samples = 0
    observed_mass_bits = observed_square_bits = 0
    rounded_low = rounded_high = rounded_square = peak_rounded = 0
    for value in values:
        peak = max(peak, value)
        if peak > upper:
            return dict(refuse=True)
        if value == 0:
            current_low = current_high = error = 0
        else:
            error = fixed_round(value, cap_shift) - value
            variants = range(shift_for(peak), cap_shift + 1)
            outcomes = [fixed_round(value, shift) - value for shift in variants]
            exact_groups += int(len(set(outcomes)) == 1)
            hypotheses = max(hypotheses, len(variants))
            hypothesis_samples += len(variants)
            normal = value << max(0, 9 - cap_shift) >= 8 << max(0, cap_shift - 9)
            # Below the normal range a finer grid can change the
            # sign, but cannot increase the error magnitude.
            current_low, current_high = (error, error) if normal else (-abs(error), abs(error))
            assert all(current_low <= result <= current_high for result in outcomes)
            lower_exact += min(outcomes)
            upper_exact += max(outcomes)
            upper_q_exact += max(result * result for result in outcomes)
        enclosed += int(current_low != current_high)
        low += current_low
        high += current_high
        upper_q += max(current_low * current_low, current_high * current_high)
        if grid is not None:
            word, square = grid
            rounded_low += current_low // word
            rounded_high += ceil_div(current_high, word)
            rounded_square += ceil_div(max(current_low * current_low, current_high * current_high), square)
            peak_rounded = max(peak_rounded, abs(rounded_low), abs(rounded_high))
        observed_mass_bits = max(observed_mass_bits, max(abs(low), abs(high)).bit_length() + 1)
        observed_square_bits = max(observed_square_bits, upper_q.bit_length())
    return dict(refuse=False, cheap=(low, high, upper_q),
                rounded=(rounded_low, rounded_high, rounded_square), peak_rounded=peak_rounded,
                all_scales=(lower_exact, upper_exact, upper_q_exact),
                enclosed=enclosed, exact_groups=exact_groups, hypotheses=hypotheses,
                hypothesis_samples=hypothesis_samples, widths=(observed_mass_bits, observed_square_bits),
                cap_shift=cap_shift, final_shift=shift_for(peak) if peak else None)


def bound(summary, item, count):
    low, high, squares = summary
    min_abs = 0 if low <= 0 <= high else min(abs(low), abs(high))
    max_abs = max(abs(low), abs(high))
    radius = ceil_div(ceil_root((count * squares - min_abs * min_abs) * item.spread), count)
    return radius + max_abs * item.mean


def bounded24(row, packet_bounds, ep, head_max):
    """Fixed outward grids in dyadic units, with refusal on counter overflow."""
    word = 1 << max(0, -ep - 24)
    square = 1 << max(0, -2 * ep - 44)
    amount = max(1, ceil_div(head_max * word, 16))
    minimum_normal = 1 << max(0, -126 - ep)
    probability_mass = sum(((x * 255) // 256) // word for x in row if x >= minimum_normal)
    error = 0
    peak_signed = peak_square = 0
    for intervals, intermediate, metadata, length in packet_bounds:
        lower, upper, squares = intervals
        peak_signed = max(peak_signed, intermediate)
        peak_square = max(peak_square, squares)
        safe = bound((lower * word, upper * word, squares * square), metadata, length)
        error += ceil_div(safe, amount)
    overflow = (peak_signed >= 1 << 23 or max(peak_square, probability_mass, error) >= 1 << 24)
    upper_bound = error * amount
    limit = probability_mass * word * head_max // 128
    return dict(overflow=overflow, bound=upper_bound, limit=limit,
                accepts=not overflow and upper_bound <= limit, state_bytes=15,
                grids=dict(word=word, square=square, bound=amount))


def evaluate(case, p, raw_p, raw_v, metadata, ep, scale, recipe):
    head_max = max(abs(x) for row in raw_v for x in row)
    minimum_normal = 1 << max(0, -126 - ep)
    rows = []
    for pos, index in enumerate(case["pair"]):
        route = tuple(tuple(packet) for packet in case["paths"][recipe[pos]][0])
        stats = {}
        caps = {bits: [] for bits in CAP_BITS}
        compact = []
        for packet in route:
            start, end, kind = packet
            if kind != "direct":
                continue
            values = p[index][start:end]
            item = metadata[2][packet]
            native = [x - y for x, y in zip(e4_encode(values), values, strict=True)]
            stats[packet] = [reduce_error(native, item)]
            for bits in CAP_BITS:
                upper = 1 << max(0, -ep - bits)
                grid = (1 << max(0, -ep - 24), 1 << max(0, -2 * ep - 44)) if bits == 0 else None
                result = envelope(values, upper, grid)
                if bits == 0:
                    assert not result["refuse"]
                    compact.append((result["rounded"], result["peak_rounded"], item, len(values)))
                result.update(span=(start, end), upper=upper, max_probability=max(values))
                if not result["refuse"]:
                    for field in ("cheap", "all_scales"):
                        lower, high, squares = result[field]
                        assert lower <= sum(native) <= high and sum(e * e for e in native) <= squares
                        result[field + "_bound"] = bound(result[field], item, len(values))
                caps[bits].append(result)
        mass_floor = sum((x * 255) // 256 for x in p[index] if x >= minimum_normal)
        limit = mass_floor * head_max // 128
        assert limit <= sum(raw_p[index]) * head_max // 128
        original = error_bounds(route, stats, metadata, scale)[1]
        assert original == case["paths"][recipe[pos]][1][pos][1]
        outcomes = {}
        for bits, packets in caps.items():
            refused = any(packet["refuse"] for packet in packets)
            numbers = {field: sum(packet[field + "_bound"] for packet in packets) if not refused else None
                       for field in ("cheap", "all_scales")}
            assert refused or numbers["cheap"] >= original and numbers["all_scales"] >= original
            outcomes[bits] = dict(packets=packets, refused=refused, bounds=numbers,
                                  cheap_accepts=not refused and numbers["cheap"] <= limit)
        quantized = bounded24(p[index], compact, ep, head_max)
        assert quantized["bound"] >= outcomes[0]["bounds"]["cheap"] and quantized["limit"] <= limit
        rows.append(dict(limit=limit, mass_floor_bits=mass_floor.bit_length(), original=original,
                         caps=outcomes, compact=quantized))
    return dict(rows=rows, compact_accepts=all(row["compact"]["accepts"] for row in rows), caps_passing=[bits for bits in CAP_BITS if all(
        row["caps"][bits]["cheap_accepts"] for row in rows
    )])


def load_head(head):
    resolution, call, head_number = head
    spec = json.loads(CAPTURE_SPEC.read_bytes())
    payload = (CAPTURE / f"resolution-{resolution}.npz").read_bytes()
    assert sha256(payload).hexdigest() == spec["captures"][str(resolution)]
    with ZipFile(BytesIO(payload)) as data:
        raw_p, ep = array(data, f"call{call}-head{head_number}-p")
        raw_v, ev = array(data, f"call{call}-head{head_number}-v")
    p, v = matched(raw_p, raw_v, ep, ev)
    settings = json.loads(PROTOCOL.read_bytes())
    scale = settings["coefficient_scale"]
    metadata, _ = profile(v, 128, scale, settings["group_width"])
    return p, raw_p, raw_v, metadata, ep, scale


def price_state(cases, cap, deadline, ingress_finish, source_slack):
    """Size the explicit integer accumulators of this realization on the replay."""
    rows = []
    for pos in range(2):
        evidence = [case["rows"][pos] for case in cases]
        values = [row["caps"][cap] for row in evidence]
        assert all(not row["refused"] for row in values)
        widths = [p["widths"] for row in values for p in row["packets"]]
        signed = max(width[0] for width in widths)
        squares = max(width[1] for width in widths)
        probability_mass = max(row["mass_floor_bits"] for row in evidence)
        result_bound = max(row["bounds"]["cheap"].bit_length() for row in values)
        rows.append(dict(signed_lower=signed, signed_upper=signed, squares=squares,
                         probability_mass=probability_mass, accumulated_bound=result_bound))
    bits = sum(sum(fields.values()) for fields in rows)
    return dict(rows=rows, bits=bits, dense_bytes=ceil(bits / 8),
                available_source_bytes=source_slack, deadline=deadline, lane_ready=ingress_finish,
                final_stage_profiles={n: ingress_finish + n <= deadline for n in (1, 2, 3)})


def run():
    content = PARENT.read_bytes()
    schedule = json.loads(content)
    recipe, = {tuple(row["accept"]) for result in schedule["results"] for row in result["candidates"]}
    records = archive("attention-common-path-guard")["cases"]
    train_head = records[CASES[0]]["head"]
    assert train_head == records[CASES[1]]["head"]
    train = {i: evaluate(records[i], *load_head(train_head), recipe) for i in CASES}
    positive = train[CASES[0]]["caps_passing"]
    selection = min(positive) if positive else None
    other = next((i, case) for i, case in enumerate(records)
                 if case["head"] != train_head and case["head"][0] == train_head[0]
                 and case["k"] == 128 and all(case["limits"])
                 and all(any(x) for x in case["paths"][recipe[0]][1])
                 and len(case["paths"]) == len(records[CASES[0]]["paths"]))
    check_id, case = other
    holdout = evaluate(case, *load_head(case["head"]), recipe)
    candidate = schedule["results"][0]["candidates"][0]
    checked = [*train.values(), holdout]
    assert selection is not None
    state = price_state(checked, selection, candidate["cutoff"], candidate["timing"]["all"]["64"],
                        4160 - max(value[1] for value in candidate["boundary"][:2]))
    return dict(parent_sha256=sha256(content).hexdigest(), recipe=recipe, train=train,
                cap_selection=selection, state=state, holdout=dict(case=check_id, head=case["head"], **holdout))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
