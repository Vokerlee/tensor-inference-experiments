"""Replay a single early LayerNorm projection with an explicit mean correction."""

import argparse
from bisect import bisect_left
from collections import Counter
from fractions import Fraction as F
import gzip
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from zipfile import ZipFile

from archived_grn_fc2_credit import GRID, K
from audit_grn_joint_projection_state import dot
from balanced_fp8_residuals import fp8_value
from grn_signed_statistic_update import POSITIONS, source_data
from normalized_fp8_sources import binary_value
from partial_gram_contrast import decoded, integer_units, nearest_integer, rounded_word
from whole_receiver_bounds import fixed, power_two
from whole_receiver_data import load


ROOT = Path(__file__).resolve().parents[1]
EPS = power_two(-16)
NORMALIZED = ROOT / "reports/statistics/2026-12-15-normalized-fp8"
POSITIVE_BOOK = tuple(fp8_value(word) for word in range(127))
DIVISORS = (32, 128)
EARLY_ANCHORS = ("unshifted", "first", "mid16")


def rn32(value):
    return decoded(rounded_word(value))


def certified_root(value):
    word = rounded_word(F.from_float(sqrt(float(value))))
    lower = (decoded(word - 1) + decoded(word))/2
    upper = (decoded(word + 1) + decoded(word))/2
    assert lower**2 <= value <= upper**2
    assert lower**2 < value < upper**2 or word % 2 == 0
    return decoded(word)


def normalize(values):
    mean = sum(values) / len(values)
    centered = [value - mean for value in values]
    var = dot(centered, centered) / len(values)
    inverse = rn32(1 / certified_root(var + EPS))
    return mean, centered, inverse


def fp8_packet(values):
    maximum = max(map(abs, values))
    if not maximum:
        return [F(0)] * len(values)
    needed = maximum / 448
    step = power_two(needed.numerator.bit_length() - needed.denominator.bit_length())
    if step < needed:
        step *= 2
    out = []
    for value in values:
        ratio = abs(value)/step
        at = bisect_left(POSITIVE_BOOK, ratio)
        candidates = range(max(0, at-1), min(len(POSITIVE_BOOK), at+1))
        code = min(candidates, key=lambda i: (abs(ratio-POSITIVE_BOOK[i]), i & 1))
        out.append((-1 if value < 0 else 1)*step*POSITIVE_BOOK[code])
    return out


def quantize(values, name):
    if name == "bf16":
        result = []
        for value in values:
            magnitude = abs(value)
            exp = magnitude.numerator.bit_length()-magnitude.denominator.bit_length()
            exp -= magnitude < power_two(exp)
            lattice = power_two(max(-133, exp-7))
            result.append(nearest_integer(value/lattice)*lattice)
        return result
    assert name == "fp8"
    return [value for i in range(0, len(values), 256) for value in fp8_packet(values[i:i+256])]


class Projection:
    def __init__(self, weights, unit):
        self.weights = weights
        self.unit = unit
        self.moment = [sum(row)*unit for row in weights]
        self.rounded_moment = [rn32(x) for x in self.moment]
        self.spectral_sq = max(sum(abs(dot(row, other)) for other in weights)
                               for row in weights)*unit**2

    def exact(self, values):
        integers, exp = integer_units(values)
        factor = self.unit * power_two(exp)
        return [dot(row, integers)*factor for row in self.weights]

    def ordered(self, values, width, n=8):
        scaled = [value*self.unit for value in values]
        out = []
        for row in self.weights[:n]:
            merged = F(0)
            for start in range(0, len(row), width):
                subtotal = F(0)
                for coefficient, value in zip(row[start:start+width], scaled[start:start+width], strict=True):
                    subtotal = rn32(subtotal + coefficient*value)
                merged = rn32(merged + subtotal)
            out.append(merged)
        return out


def round_port(values):
    words = [rounded_word(value) for value in values]
    result = list(map(decoded, words))
    radius = sum(power_two(max(1, (word >> 23) & 255) - 151)**2 for word in words)
    assert sum((a-b)**2 for a, b in zip(values, result, strict=True)) <= radius
    return result, radius


def project_off(vector, side):
    energy = dot(side, side)
    return dot(vector, vector) - F(dot(vector, side)**2, energy) if energy else dot(vector, vector)


def relative_certified(reference_floor_sq, delta_sq, rounding_sq, divisor):
    budget = reference_floor_sq / (divisor+1)**2
    rest = budget-delta_sq-rounding_sq
    return rest >= 0 and rest*rest >= 4*delta_sq*rounding_sq


def squared_distance(a, b):
    return sum((x-y)**2 for x, y in zip(a, b, strict=True))


def stream_moments(residuals):
    """One FP32 sum and one FP32 FMA sum of anchored squares."""
    total = squares = F(0)
    for z in residuals:
        word = rn32(z)
        total = rn32(total + word)
        squares = rn32(squares + word*word)
    mean = rn32(total/len(residuals))
    variance = rn32(rn32(squares/len(residuals)) - mean*mean)
    return mean, variance


def inspect_case(source, projection, ordered):
    mean, centered, inv = normalize(source)
    numerator = [v-mean*c for v, c in zip(projection.exact(source), projection.moment, strict=True)]
    reference = [inv*term for term in numerator]
    reference_sq = dot(reference, reference)
    assert reference_sq > 0
    norm_input = [inv*value for value in centered]
    head = source[:16]
    anchors = {"unshifted": F(0), "first": source[0], "mid16": rn32((min(head)+max(head))/2),
               "late-mean": mean}
    moments = {name: stream_moments([v-anchor for v in source]) for name, anchor in anchors.items()
               if name != "late-mean"}
    streaming = {name: (rn32(1/certified_root(var+EPS)) if var >= 0 else None)
                 for name, (_, var) in moments.items()}
    out = {}
    for precision, width in (("bf16", 128), ("fp8", 256)):
        base_encoding = quantize(norm_input, precision)
        post, _ = round_port(projection.exact(base_encoding))
        stats = {"late": dict(error=float(squared_distance(post, reference)/reference_sq))}
        input_residuals = {}
        input_peaks = {}
        if ordered:
            ordered_ref = reference[:8]
            ordered_energy = dot(ordered_ref, ordered_ref)
            baseline = projection.ordered(base_encoding, width)
            stats["late"]["ordered_error"] = float(squared_distance(baseline, ordered_ref)/ordered_energy)
        for name, anchor in anchors.items():
            residual = [x-anchor for x in source]
            q = quantize(residual, precision)
            exact = projection.exact(q)
            early, port_radius = round_port(exact)
            input_residuals[name] = squared_distance(q, residual)
            input_peaks[name] = max(map(abs, residual))
            delta_sq = projection.spectral_sq * input_residuals[name]
            coefficient = anchor-mean
            corrected = [value + coefficient*c for value, c in zip(early, projection.moment, strict=True)]
            reference_error = squared_distance(corrected, numerator)
            canonical = [inv*value for value in corrected]
            assert squared_distance(canonical, reference) == inv**2*reference_error
            finite = [rn32(inv*rn32(value + rn32(rn32(coefficient)*c)))
                      for value, c in zip(early, projection.rounded_moment, strict=True)]
            oracle_free = project_off(early, projection.moment)
            available_mean = dot(corrected, corrected)
            assert 0 <= oracle_free <= available_mean
            record = {"error": float(squared_distance(canonical, reference)/reference_sq),
                      "finite_error": float(squared_distance(finite, reference)/reference_sq)}
            if name in streaming:
                folded_inverse = streaming[name]
                local_mean, local_variance = moments[name]
                record["streaming_variance"] = float(local_variance)
                if folded_inverse is not None:
                    stream = [rn32(folded_inverse*rn32(value-rn32(local_mean*c)))
                              for value, c in zip(early, projection.rounded_moment, strict=True)]
                    record["streaming_error"] = float(squared_distance(stream, reference)/reference_sq)
            for divisor in DIVISORS:
                blind = relative_certified(oracle_free, delta_sq, port_radius, divisor)
                observed = relative_certified(available_mean, delta_sq, port_radius, divisor)
                exact_pass = reference_error*divisor**2 <= dot(numerator, numerator)
                assert not blind or observed
                assert not observed or exact_pass
                record[f"blind/{divisor}"] = blind
                record[f"mean/{divisor}"] = observed
                record[f"pass/{divisor}"] = exact_pass
            if ordered:
                y = projection.ordered(q, width)
                final = [rn32(inv*rn32(value + rn32(rn32(coefficient)*c)))
                         for value, c in zip(y, projection.rounded_moment[:8], strict=True)]
                record["ordered_error"] = float(squared_distance(final, ordered_ref)/ordered_energy)
            stats[name] = record
        # Both selectors are based only on input data and compiled
        # candidate anchors. No projection of a losing operand is needed.
        for label, key in (("choose-peak", input_peaks), ("choose-source-error", input_residuals)):
            chosen = min(EARLY_ANCHORS, key=key.__getitem__)
            stats[label] = dict(stats[chosen], anchor=chosen)
        out[precision] = stats
    return out


def controls():
    cases = 0
    matrix = Projection(((2, 1, -3), (2, 0, 1)), F(1))
    for raw in ((1, 2, 1), (-2, 1, 8), (9, -1, 4), (7, 5, 6)):
        source = tuple(map(F, raw))
        mean = sum(source) / len(source)
        actual = [dot(row, [v-mean for v in source]) for row in matrix.weights]
        for pivot in map(F, range(-4, 17)):
            early = matrix.exact([v-pivot for v in source])
            assert [x+(pivot-mean)*y for x, y in zip(early, matrix.moment, strict=True)] == actual
            assert project_off(early, matrix.moment) <= dot(actual, actual)
            cases += 1
    assert quantize((F(0), F(448), F(-448), F(1, 512)), "fp8") == [0, 448, -448, F(1, 512)]
    small = (F(-1, 8192), F(1, 8192))
    assert stream_moments(small)[1] == F(1, 8192**2)
    assert stream_moments([128+x for x in small])[1] == 0
    return cases


def captured():
    for block in range(3):
        values, unit, rows, _, _, _, hashes = source_data(block)
        projection = Projection(rows, F(1, GRID))
        for i, position in enumerate(POSITIONS):
            source = [v*unit for v in values[position*K:(position+1)*K]]
            yield "captured", block, position, source, projection, i == 0, hashes
        for seed in range(3):
            noise = [F(((37*i+19*seed) % 31)-15, 8192) for i in range(K)]
            for shift in (0, 1, 128):
                source = [shift+x for x in noise]
                assert all(rn32(x) == x for x in source)
                yield f"constructed-{shift}", block, seed, source, projection, seed == 0, hashes
            fine = [128 + F(((47*i+13*seed) % 161)-80, 65536) for i in range(K)]
            assert all(rn32(x) == x for x in fine)
            yield "constructed-off-grid", block, seed, fine, projection, seed == 0, hashes


def frozen_control():
    manifest = json.loads((NORMALIZED / "index.json").read_bytes())
    source = (NORMALIZED / "evidence.zip").read_bytes()
    digest = sha256(source).hexdigest()
    assert any(row["archive"] == "evidence.zip" and row["sha256"] == digest
               for row in manifest["files"])
    with ZipFile(NORMALIZED / "evidence.zip") as archive:
        report = json.loads(archive.read("report.json"))
    weights, parameters = load(ROOT)
    output, exp = fixed(weights[:128])
    projection = Projection(output, power_two(exp))
    assert parameters["metadata"]["reconstructed_identity"]["sha256"] == report["reconstructed_sha256"]
    for i, row in enumerate(report["sources"]):
        values = [binary_value(word, 8) for word in row["producer"]["input_bf16_words"]]
        yield "frozen-constructed", -1, i, values, projection, True, {str(NORMALIZED.relative_to(ROOT)): digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked = controls()
    counts = Counter()
    records = []
    for cohort, block, position, values, projection, ordered, hashes in (*captured(), *frozen_control()):
        record = inspect_case(values, projection, ordered)
        records.append(dict(cohort=cohort, block=block, position=position, results=record, hashes=hashes,
                            k=len(values), n=len(projection.weights)))
        counts[cohort] += 1
    assert counts == {"captured": 36, "constructed-0": 9, "constructed-1": 9,
                      "constructed-128": 9, "constructed-off-grid": 9, "frozen-constructed": 2}
    fixed = {(row["block"], row["position"], row["cohort"]): row["results"]
             for row in records if row["cohort"] in ("constructed-0", "constructed-1", "constructed-128")}
    shifts = 0
    for (block, position, cohort), stats in fixed.items():
        if cohort == "constructed-0":
            continue
        for dtype in ("bf16", "fp8"):
            for anchor in ("first", "mid16"):
                assert stats[dtype][anchor] == fixed[(block, position, "constructed-0")][dtype][anchor]
                shifts += 1
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_bytes(gzip.compress(json.dumps(dict(controls=checked, shift_controls=shifts,
                                                          cohorts=counts, rows=records),
                                                     allow_nan=False).encode(), mtime=0))
    print(f"Verified {checked} affine controls and {len(records)} LayerNorm projection rows.")


if __name__ == "__main__":
    main()
