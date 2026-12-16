"""Verify sparse shift/add observations with exact conditioned intervals."""

import argparse
from collections import Counter
import gzip
import io
from itertools import accumulate, product
import json
from math import isqrt
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from block_energy_dual import dual_bounds, frozen_inputs
from learned_column_observer import inner, rounded
from learned_column_observer_inputs import ROOT, checked


PROTOCOL = ROOT / "data/shift-probe-observer-20261216/protocol.json"
GEOMETRY = "reports/statistics/2026-12-16-block-energy-dual/evidence.zip"


def shift_code(weights, support, allow_shifts):
    ranked = sorted(range(len(weights)), key=lambda i: (-abs(weights[i]), i))[:support]
    mass = [0, *accumulate(abs(weights[i]) for i in ranked)]
    best_dot, best_norm, best_heavy, best_count = 0, 1, 0, 0
    for heavy in range(len(ranked)+1 if allow_shifts else 1):
        first = max(1, heavy)
        # A dyadic squared code norm makes the online division a shift.
        norm = 1 << (first+3*heavy-1).bit_length()
        while norm <= len(ranked)+3*heavy:
            count = norm-3*heavy
            dot = mass[count]+mass[heavy]
            superior = dot*dot*best_norm > best_dot*best_dot*norm
            tied = dot*dot*best_norm == best_dot*best_dot*norm
            if superior or (tied and (count, heavy) < (best_count, best_heavy)):
                best_dot, best_norm, best_heavy, best_count = dot, norm, heavy, count
            norm <<= 1
    coefficients = [0]*len(weights)
    if best_count == 0:
        # A zero weight row has no observation value and a harmless unit code.
        coefficients[0] = 1
    for rank, i in enumerate(ranked[:best_count]):
        coefficients[i] = (2 if rank < best_heavy else 1)*(1 if weights[i] >= 0 else -1)
    return coefficients


def profile(weights, coefficients):
    norm = inner(coefficients, coefficients)
    gain = inner(weights, coefficients)
    dispersion = norm*inner(weights, weights)-gain*gain
    assert norm > 0 and norm.bit_count() == 1 and dispersion >= 0
    return coefficients, norm, gain, dispersion


def root_up(x, bits):
    floor = isqrt(x)
    upper = floor+(floor*floor != x)
    quantum = 1 << max(0, upper.bit_length() - bits) if bits else 1
    return -(-upper//quantum)*quantum


def observe(vector, energy, descriptor, radical_bits):
    coefficients, norm, gain, dispersion = descriptor
    measured = inner(vector, coefficients)
    unseen = norm*energy-measured*measured
    assert unseen >= 0
    center = gain*measured
    halfwidth = root_up(dispersion*unseen, radical_bits)
    return (center-halfwidth)//norm, -(-(center+halfwidth)//norm)


def controls():
    cases = 0
    for weights in product((-3, -1, 0, 2), repeat=4):
        for support, allow_shifts in product((1, 2, 4), (False, True)):
            code, norm, gain, _ = profile(weights, shift_code(weights, support, allow_shifts))
            assert sum(bool(a) for a in code) <= support
            alphabet = (-2, -1, 0, 1, 2) if allow_shifts else (-1, 0, 1)
            for other in product(alphabet, repeat=len(weights)):
                if sum(bool(a) for a in other) > support:
                    continue
                d = inner(other, other)
                if d and d.bit_count() == 1:
                    g = inner(other, weights)
                    assert gain*gain*d >= g*g*norm
            cases += 1
    return cases


def descriptors(coordinate, width, limit, shifted):
    return [
        [profile(block, shift_code(block, limit, shifted))
         for start in range(0, len(record["coefficients"]), width)
         for block in (record["coefficients"][start:start+width],)]
        for record in coordinate["records"]
    ]


def measure(vector, weights, measurements, width, radical_bits):
    blocks = [vector[start:start+width] for start in range(0, len(vector), width)]
    energies = [inner(block, block) for block in blocks]
    result = []
    for row_id, checks in enumerate(measurements):
        row_intervals = []
        for j, (block, energy, check) in enumerate(zip(blocks, energies, checks, strict=True)):
            lo, hi = observe(block, energy, check, radical_bits)
            exact = inner(block, weights[row_id][j*width:(j+1)*width])
            assert lo <= exact <= hi
            row_intervals.append((lo, hi))
        result.append(row_intervals)
    return result


def energies(intervals, active, biases):
    lo_energy = hi_energy = 0
    for intervals_by_block, bias in zip(intervals, biases, strict=True):
        lo = bias+sum(intervals_by_block[j][0] for j in active)
        hi = bias+sum(intervals_by_block[j][1] for j in active)
        lo_energy += max(0, lo, -hi)**2
        hi_energy += max(abs(lo), abs(hi))**2
    return lo_energy, hi_energy


def accept(reference_lower, error_upper, epsilon, k):
    return 4*k**4*error_upper <= (4*k*k-1)*(epsilon+reference_lower)


def replay(cfg, probe, prior, spec, captures):
    _, rows, _, eps, info = captures
    coord = probe["profiles"]["coordinate"]
    biases = [q["bias"] for q in coord["records"]]
    width = spec["physical_k"]
    weights = [q["coefficients"] for q in coord["records"]]
    count = len(rows[0])//width
    active = tuple(range(count))
    modes = {f"{'shift' if shift else 'sign'}/{limit}": descriptors(coord, width, limit, shift)
             for shift, limit in product((False, True), cfg["support_limits"])}
    cost = {}
    for name, mode in modes.items():
        codes = [entry[0] for row in mode for entry in row]
        cost[name] = dict(nonzero=sum(bool(a) for code in codes for a in code),
                          shifts=sum(abs(a) == 2 for code in codes for a in code),
                          accumulations=sum(sum(bool(a) for a in code)-1 for code in codes),
                          block_directions=len(codes),
                          non_empty_routing_windows=sum(any(code[i:i+spec["routing_window"]])
                              for code in codes for i in range(0, width, spec["routing_window"])))
    readers = iter(probe["cases"]), iter(prior["cases"])
    geometry = prior["geometry"]
    out, lower_quality = Counter(), {}
    radicals = (0, cfg["radical_mantissa_bits"])
    variants = [(f"{name}/r{r}", observer, r) for name, observer in modes.items() for r in radicals]
    for row_id, x in zip(info["selected"], rows, strict=True):
        reference = {name: energies(measure(x, weights, mode, width, r), active, biases)[0]
                     for name, mode, r in variants}
        for bits in spec["widths"]:
            deltas = rounded(x, bits, width)
            source_energy = [inner(b, b) for b in deltas]
            residual = [x for block in deltas for x in block]
            error = {name: measure(residual, weights, mode, width, r) for name, mode, r in variants}
            for mask in range(1, 1 << count):
                real, old = (next(reader) for reader in readers)
                assert (row_id, bits, mask) == (real["row"], real["bits"], real["mask"]) == (
                    old["row"], old["bits"], old["mask"])
                subset = [j for j in active if mask & (1 << j)]
                e = [source_energy[j] for j in subset]
                assert e == old["energies"]
                _, plain, _ = dual_bounds(geometry["plain"][str(mask)], e, prior["divisor"])
                _, complement, _ = dual_bounds(geometry["projected"][str(mask)], e, prior["divisor"])
                entries = {"int8/control": (old["reference_lower"], old["upper"]["weighted_power"])}
                for name, _, _ in variants:
                    _, upper = energies(error[name], subset, [0]*len(biases))
                    cap = min(plain, complement+upper)
                    entries[name] = reference[name], -(-cap.numerator//cap.denominator)
                for name, (lo, hi) in entries.items():
                    assert 0 <= lo <= real["reference"] and hi >= real["error"]
                    if mask == 1 and bits == spec["widths"][0]:
                        lower_quality.setdefault(name, []).append(lo/real["reference"])
                    for k, truth in zip(spec["tolerance_denominators"], real["exact"], strict=True):
                        prefix = f"{bits}/{k}/{name}"
                        decision = accept(lo, hi, eps, k)
                        assert not decision or truth
                        out[prefix] += decision
                        out[f"{prefix}/mask{mask}"] += decision
                for name, _, r in variants:
                    if r:
                        unrounded = entries[f"{name.rsplit('/',1)[0]}/r0"]
                        assert entries[name][0] <= unrounded[0] and entries[name][1] >= unrounded[1]
                out["cases"] += 1
    assert all(next(reader, None) is None for reader in readers) and out["cases"] == 672
    assert out["8/32/int8/control"] == 273 and out["8/64/int8/control"] == 112
    return dict(counts=out, costs=cost, median_reference_fraction={k: median(v) for k, v in lower_quality.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    cfg = json.loads(PROTOCOL.read_bytes())
    _, probe, spec, captures = frozen_inputs()
    with ZipFile(io.BytesIO(checked(GEOMETRY, cfg["geometry_sha256"]))) as archive:
        prior = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    result = replay(cfg, probe, prior, spec, captures)
    result["optimal_code_controls"] = controls()
    target.mkdir(parents=True, exist_ok=True)
    (target/"summary.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print(json.dumps({k: v for k, v in result["counts"].items() if "/mask" not in k}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
