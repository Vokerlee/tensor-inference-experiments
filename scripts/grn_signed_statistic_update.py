"""Recompute the native GRN statistic on captured activations and bound its effect."""

import argparse
from array import array
from bisect import bisect_right
from fractions import Fraction as F
import gzip
import json
from math import fsum, isqrt, sqrt
from pathlib import Path
from zipfile import ZipFile

from archived_grn_fc2_credit import CAPTURE, GRID, K, SPATIAL, load, npy, operands, units
from learned_column_observer_inputs import bf16
from ltx_lowering_receiver_comparison import load_array
from shared_shift_precision_gate import covering_quantize, groups
from whole_receiver_bounds import power_two


ROOT = Path(__file__).resolve().parents[1]
EPS = F(1, 10**6)
BITS = (8, 4)
POSITIONS = (0, 1, 2, 3, 1024, 1025, 1026, 1027, 3128, 3129, 3130, 3131)
MODES = ("unsigned", "local_sign", "shared_sign", "exact_root")
DIVISORS = (32, 64, 128)
ACTIONS = {"both": (True, True), "head": (True, False), "tail": (False, True)}
REPLACEMENT_DIVISORS = (64, 256, 1024, 4096)


def point(value):
    return value, value


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def sub(a, b):
    return a[0] - b[1], a[1] - b[0]


def mul(a, b):
    products = [x * y for x in a for y in b]
    return min(products), max(products)


def divide(a, b):
    assert 0 < b[0] <= b[1]
    return mul(a, (1 / b[1], 1 / b[0]))


def meet(a, b):
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    assert lo <= hi
    return lo, hi


def magnitude(a):
    return max(abs(a[0]), abs(a[1]))


def sum_bounds(items):
    return sum(a for a, _ in items), sum(b for _, b in items)


def outward(interval):
    grid = 1 << 40
    scaled_l, scaled_u = (x * grid for x in interval)
    return F(scaled_l // 1, grid), F(-(-scaled_u // 1), grid)


def root(value, unit):
    step = 1 << 20
    scaled = step * step * value
    lower = isqrt(scaled)
    upper = lower + (lower * lower < scaled)
    return lower * unit / step, upper * unit / step


def signed_root_change(energy, delta, original):
    """Enclose the signed norm change without a square root on changed energy."""
    assert -energy <= delta
    if not energy:
        assert delta == 0
        return point(F(0))
    t = F(delta, energy)
    ratio = (t / (2 + min(F(0), t)), t / (2 + t / 2))
    return mul(original, (min(ratio), max(ratio)))


def controls():
    checks = strict = 0
    for a in range(1, 65):
        x = root(a, F(1))
        for b in range(0, 65):
            change = signed_root_change(a, b-a, x)
            exact = sqrt(b) - sqrt(a)
            assert float(change[0]) - 1e-12 <= exact <= float(change[1]) + 1e-12
            checks += 1
            strict += magnitude(change) < x[1] + root(b, F(1))[1]
    inverse_checks = 0
    for energy in range(1, 257):
        for bits in (0, 3):
            step = 1 << (energy.bit_length()-1)
            levels = range(1 << bits, (1 << (bits+1)) + 1)
            grid = step << (bits+1)
            finest = min(abs(F(1,energy)-F(code,grid)) for code in levels)
            assert abs(F(1,energy)-shift_reciprocal(energy,bits)) == finest
            inverse_checks += 1
    return dict(root_enclosures=checks, narrower_than_triangle=strict,
                reciprocal_rounding=inverse_checks)


def source_data(block):
    name = f"stages.0.blocks.{block}.mlp.grn"
    archive_path = CAPTURE / (name + ".npz")
    manifest = json.loads(gzip.decompress((CAPTURE / "report.json.gz").read_bytes()))
    record, = (c for c in manifest["calls"] if c["layer"] == name)
    assert record["eps"] == float(EPS)
    with ZipFile(archive_path) as file:
        shape, source = load_array(file, "source", "<f4")
        beta_words = npy(file, "beta", "<f4", (K,))
    assert shape == (1, 56, 56, K)
    wide = array("f", map(bf16, source))
    exponent = -max(value.as_integer_ratio()[1].bit_length() - 1 for value in wide)
    unit = power_two(exponent)
    values = array("q", (a << (-exponent - (b.bit_length() - 1))
                         for a, b in map(float.as_integer_ratio, wide)))
    learned = load(block, POSITIONS)
    weights, _, offsets = operands(learned)
    gamma = [F(units(value), GRID) for value in learned[1]]
    beta = [F(units(value), GRID) for value in beta_words]
    return values, unit, weights, offsets, gamma, beta, learned[-1]


def observe(source, precision, mask):
    """Emit shared diagonal statistics and retain only selected sample rows."""
    original = [0] * K
    changed = [0] * K
    residual = [0] * K
    rows = {}
    for row in range(SPATIAL):
        offset = row * K
        x = source[offset:offset+K]
        q = [v for panel, compact in zip(groups(x, 256), mask, strict=True)
             for v in (covering_quantize(panel, precision) if compact else panel)]
        if row in POSITIONS:
            rows[row] = (x, q)
        for j, (a, b) in enumerate(zip(x, q, strict=True)):
            e = b-a
            original[j] += a*a
            changed[j] += e*(2*a + e)
            residual[j] += e*e
    return original, changed, residual, rows


def coefficients(energy, changed, residual, unit, gamma):
    wide = [root(a, unit) for a in energy]
    total = sum_bounds(wide)
    denominator = add(mul(total, point(F(1, K))), point(EPS))
    normal = [meet(outward(divide(x, denominator)), (F(0), F(K))) for x in wide]
    gain = [add(point(F(1)), mul(point(g), r)) for g, r in zip(gamma, normal, strict=True)]
    signed = [outward(signed_root_change(a, b, x))
              for a, b, x in zip(energy, changed, wide, strict=True)]
    exact_changed = [root(a+b, unit) for a, b in zip(energy, changed, strict=True)]
    exact_delta = [sub(q, x) for q, x in zip(exact_changed, wide, strict=True)]
    radii = [root(value, unit)[1] for value in residual]
    unsigned = [(-r, r) for r in radii]
    controls = {"unsigned": unsigned, "local_sign": signed,
                "shared_sign": signed, "exact_root": exact_delta}
    updates = {}
    relative_change = {}
    for mode, delta in controls.items():
        signed_total = sum_bounds(delta)
        interval = mul(signed_total, point(F(1, K)))
        if mode == "local_sign":
            interval = -magnitude(interval), magnitude(interval)
        lower = add(denominator, interval)
        new_denominator = max(EPS, lower[0]), lower[1]
        if mode == "exact_root":
            new_denominator = meet(new_denominator, add(mul(sum_bounds(exact_changed),
                                                            point(F(1, K))), point(EPS)))
        relative_change[mode] = [float(t) for t in interval]
        differences = []
        for norm, d, g in zip(normal, delta, gamma, strict=True):
            numerator = sub(d, mul(norm, interval))
            if mode in ("shared_sign", "exact_root"):
                others = signed_total[0]-d[0], signed_total[1]-d[1]
                shared = sub(mul(d, sub(point(F(1)), mul(norm, point(F(1, K))))),
                             mul(norm, mul(others, point(F(1, K)))))
                numerator = meet(numerator, shared)
            differences.append(outward(mul(point(g), divide(numerator, new_denominator))))
        updates[mode] = differences
    return gain, updates, relative_change


def projected_norm(weights):
    # Exact absolute row-sum bound for W W^T on the captured W8 bank.
    return F(max(sum(abs(sum(x*y for x, y in zip(a,b,strict=True))) for b in weights) for a in weights),
             GRID**2)


def norm_upper(energy):
    grid = 1 << 24
    scaled = energy * grid**2
    floor = isqrt(scaled // 1)
    return F(floor + (floor * floor < scaled), grid)


def norm_lower(energy):
    grid = 1 << 24
    return F(isqrt((energy * grid**2) // 1), grid)


def float_norm(energy, unit):
    return [sqrt(a) * float(unit) for a in energy]


def max_certified(norm, bound, limits):
    return [int(bound * k*k <= norm) for k in limits]


def gain_prediction(current, gamma):
    denominator = EPS + sum(current)/K
    grid = 1 << 40
    return [F(round((1 + g*a/denominator)*grid), grid)
            for a,g in zip(current,gamma,strict=True)]


def shift_reciprocal(energy, bits):
    """Choose neighboring dyadic reciprocals by unsigned comparison."""
    shift = energy.bit_length() - 1
    low, high = 1 << bits, 1 << (bits+1)
    target = high << (shift+1)
    code = low + bisect_right(range(low, high), target, key=lambda i: (2*i+1)*energy)
    return F(code, high << shift)


def gain_replacements(energy, changed, unit, gamma, beta, gains, deltas, actual_gains):
    """Whole-map quality bound for reusing or predicting the receiver gain."""
    roots = [root(a, unit) for a in energy]
    original = [(lo+hi)/2 for lo,hi in roots]
    predicted = []
    linear = []
    approx = {0: [], 3: []}
    for a,d,g,interval in zip(energy,changed,original,roots,strict=True):
        diff = signed_root_change(a, d, interval)
        planned = g + sum(diff)/2
        simple = g*(1 + F(d, 2*a)) if a else g
        predicted.append(F(round(planned*(1 << 40)), 1 << 40))
        linear.append(F(round(simple*(1 << 40)), 1 << 40))
        for bits, values in approx.items():
            trial = g*(1 + d*shift_reciprocal(a,bits)/2) if a else g
            values.append(F(round(trial*(1 << 40)), 1 << 40))
    changed_energy = [(a+d)*unit**2 for a,d in zip(energy,changed,strict=True)]
    exact_gain = [add(g,d) for g,d in zip(gains,deltas["shared_sign"],strict=True)]
    signal_lower = sum(max(F(0),lo,-hi)**2 * a
                       for (lo,hi),a in zip(exact_gain,changed_energy,strict=True))
    shift_upper = norm_upper(SPATIAL * sum(v*v for v in beta))
    receiver = max(F(0), norm_lower(signal_lower)-shift_upper)**2
    plan = {}
    candidates = {"retain": original, "taylor": linear, "midpoint": predicted,
                  "shift0": approx[0], "shift3": approx[3]}
    for method, proposed in candidates.items():
        live = gain_prediction(proposed, gamma)
        errors = [magnitude(sub(point(g), bound)) for g,bound in zip(live,exact_gain,strict=True)]
        upper = sum(a*e*e for a,e in zip(changed_energy,errors,strict=True))
        actual = fsum(float(a)*(float(g)-true)**2
                      for a,g,true in zip(changed_energy,live,actual_gains,strict=True))
        assert actual <= float(upper) + 1e-10
        plan[method] = dict(realized_squared=actual, upper_squared=float(upper),
                            admissible=max_certified(receiver, upper, REPLACEMENT_DIVISORS))
    return dict(reference_lower=float(receiver), divisors=REPLACEMENT_DIVISORS, modes=plan)


def sample_metrics(observation, unit, weights, offset, gamma, beta, norms, directions):
    energy, changed, residual, rows = observation
    gain, deltas, mean_deltas = coefficients(energy, changed, residual, unit, gamma)
    native = float_norm(energy, unit)
    narrow = float_norm([a+b for a,b in zip(energy, changed, strict=True)], unit)
    scale_w = fsum(native) / K + float(EPS)
    scale_n = fsum(narrow) / K + float(EPS)
    wide_g = [1 + float(g)*a/scale_w for g,a in zip(gamma,native,strict=True)]
    trial_g = [1 + float(g)*a/scale_n for g,a in zip(gamma,narrow,strict=True)]
    for new, old, ranges in zip(trial_g, wide_g, zip(*(deltas[m] for m in MODES), strict=True), strict=True):
        assert all(float(lo)-1e-12 <= new-old <= float(hi)+1e-12 for lo,hi in ranges)
    alternatives = gain_replacements(energy, changed, unit, gamma, beta, gain, deltas, trial_g)
    decoded_weights = [[w / GRID for w in row] for row in weights]
    decoded_offset = [b / GRID**2 for b in offset]
    report = []
    for position, (x, q) in rows.items():
        x = list(map(lambda v: v*unit, x))
        q = list(map(lambda v: v*unit, q))
        wide_value = [float(a)*g for a,g in zip(x,wide_g,strict=True)]
        reduced_value = [float(a)*g for a,g in zip(q,trial_g,strict=True)]
        frozen_value = [float(a)*g for a,g in zip(q,wide_g,strict=True)]
        observed = [a-b for a,b in zip(reduced_value,wide_value,strict=True)]
        observed_frozen = [a-b for a,b in zip(frozen_value,wide_value,strict=True)]
        reference = fsum((y+float(b))**2 for y,b in zip(wide_value,beta,strict=True))
        ref_bounds = [add(mul(point(a), g), point(b)) for a,g,b in zip(x,gain,beta,strict=True)]
        lower = sum(max(F(0),lo,-hi)**2 for lo,hi in ref_bounds)
        assert float(lower) <= reference * (1+1e-13)
        output = [fsum(w*z for w,z in zip(vector,wide_value,strict=True))+b
                  for vector,b in zip(decoded_weights,decoded_offset,strict=True)]
        projected = [fsum(w*e for w,e in zip(vector,observed,strict=True)) for vector in decoded_weights]
        partial_head = [fsum(w*e for w,e in zip(vector[:256], observed[:256], strict=True))
                        for vector in decoded_weights]
        partial_tail = [fsum(w*e for w,e in zip(vector[256:], observed[256:], strict=True))
                        for vector in decoded_weights]
        frozen_projected = [fsum(w*e for w,e in zip(vector,observed_frozen,strict=True))
                            for vector in decoded_weights]
        dot_reference = fsum(v*v for v in output)
        actual = fsum(e*e for e in observed)
        actual_projected = fsum(e*e for e in projected)
        head_power = fsum(e*e for e in partial_head)
        tail_power = fsum(e*e for e in partial_tail)
        cross_power = 2 * fsum(a*b for a,b in zip(partial_head,partial_tail,strict=True))
        assert abs(actual_projected - head_power - tail_power - cross_power) <= max(
            head_power + tail_power, 1e-100
        ) * 1e-12
        bounds = {}
        for mode, shifts in deltas.items():
            ranges = [add(mul(point(b-a), g), mul(point(b), d))
                      for a,b,g,d in zip(x,q,gain,shifts,strict=True)]
            assert all(float(lo)-1e-11 <= e <= float(hi)+1e-11
                       for (lo,hi),e in zip(ranges,observed,strict=True))
            head_upper = sum(magnitude(e)**2 for e in ranges[:256])
            tail_upper = sum(magnitude(e)**2 for e in ranges[256:])
            upper = head_upper + tail_upper
            full_norm, head_norm, tail_norm = norms
            projected_upper = full_norm * upper
            split_upper = (norm_upper(head_upper*head_norm) + norm_upper(tail_upper*tail_norm))**2
            assert actual <= float(upper) + 1e-10
            assert actual_projected <= float(min(projected_upper, split_upper)) + 1e-10
            bounds[mode] = dict(grn=float(upper), fc2=float(projected_upper),
                                fc2_split=float(split_upper),
                                certifies=max_certified(lower, upper, directions))
        report.append(dict(position=position, grn_ref=reference, grn_anchor=float(lower),
                           fc2_ref=dot_reference, actual_grn=actual, actual_fc2=actual_projected,
                           fc2_parts=[head_power, tail_power, cross_power],
                           frozen_grn=fsum(e*e for e in observed_frozen),
                           frozen_fc2=fsum(e*e for e in frozen_projected), bounds=bounds))
    return report, mean_deltas, alternatives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", type=int, choices=range(3), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check = controls()
    source, unit, weights, offsets, gamma, beta, inputs = source_data(args.block)
    norms = (projected_norm(weights), projected_norm([w[:256] for w in weights]),
             projected_norm([w[256:] for w in weights]))
    records = {}
    for bits in BITS:
        modes = {}
        for action, mask in ACTIONS.items():
            bundle = observe(source, bits, mask)
            report, mean, alternatives = sample_metrics(
                bundle, unit, weights, offsets, gamma, beta, norms, DIVISORS
            )
            modes[action] = dict(cases=report, mean_changes=mean, replacement=alternatives)
        records[bits] = modes
        print(f"block {args.block} A{bits} complete", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    payload = dict(block=args.block, controls=check, inputs=inputs, divisors=DIVISORS,
                   records=records)
    (args.output / f"block-{args.block}.json.gz").write_bytes(
        gzip.compress(json.dumps(payload, allow_nan=False).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
