"""Exact numerical audit and paid work for output-coordinate pilots."""

import argparse
from collections import Counter
import gzip
import json
from math import isqrt
from pathlib import Path

from learned_column_observer_inputs import PROTOCOL, captured


BITS = (4, 6, 8)
TOLERANCES = (32, 64, 128)
PILOTS = (4, 16, 64, 128)
WIDTH = 256


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def encoded(row, bits):
    maximum_code = (1 << (bits - 1)) - 1
    answer = []
    for start in range(0, len(row), WIDTH):
        block = row[start:start + WIDTH]
        absolute = max(map(abs, block))
        exponent = ((absolute + maximum_code - 1) // maximum_code - 1).bit_length() if absolute else 0
        scale = 1 << exponent
        for value in block:
            quotient, remainder = divmod(abs(value), scale)
            quotient += 2 * remainder > scale or (2 * remainder == scale and quotient % 2 == 1)
            assert quotient <= maximum_code
            answer.append((-1 if value < 0 else 1) * quotient * scale - value)
    return answer


def gram(matrix):
    rows = len(matrix)
    out = [[0] * rows for _ in matrix]
    for i, left in enumerate(matrix):
        for j in range(i + 1):
            value = dot(left, matrix[j])
            out[i][j] = out[j][i] = value
    return out


def ceil_root(value):
    root = isqrt(value)
    return root + (root * root < value)


def spectral(gramian, indices):
    """Integer Rayleigh lower and induced-power upper bounds on a PSD norm."""
    if not indices:
        return 0, 0, 0
    matrix = [[gramian[i][j] for j in indices] for i in indices]
    row_sum = max(sum(map(abs, row)) for row in matrix)
    second = gram(matrix)
    fourth = gram(second)
    upper = min(row_sum, ceil_root(max(sum(map(abs, row)) for row in second)),
                ceil_root(ceil_root(max(sum(map(abs, row)) for row in fourth))))
    witness = second[max(range(len(matrix)), key=lambda index: matrix[index][index])]
    energy = dot(witness, witness)
    lower = dot(witness, [dot(row, witness) for row in matrix]) // energy if energy else 0
    assert 0 <= lower <= upper <= row_sum
    return row_sum, lower, upper


def after_rms(reference, residual, epsilon, divisor):
    candidate = [a + b for a, b in zip(reference, residual, strict=True)]
    original = dot(reference, reference)
    new = dot(candidate, candidate)
    r = original + epsilon
    s = new + epsilon
    lhs = (divisor**2 - 1) * original * s + divisor**2 * new * r
    rhs = 2 * divisor**2 * dot(reference, candidate)
    return rhs >= 0 and lhs**2 <= rhs**2 * r * s


def sufficient(lower_energy, upper_error, divisor):
    return lower_energy > 0 and 4 * divisor**4 * upper_error <= (4 * divisor**2 - 1) * lower_energy


def storage(bits, width):
    return width * bits // 8 + (0 if bits == 16 else width // WIDTH * 2)


def main_result(matrix, source, bias, epsilon):
    kernel = gram(matrix)
    order = sorted(range(len(matrix)), key=lambda index: (-kernel[index][index], index))
    whole_row_sum, whole_lower, whole_upper = spectral(kernel, order)
    tail = {count: spectral(kernel, order[count:]) for count in PILOTS}
    summary = {divisor: dict(reference=Counter(), candidates={}) for divisor in TOLERANCES}
    for target in summary.values():
        for count in PILOTS:
            target["candidates"][count] = dict(cheap=Counter(), directional=Counter(), known_reference=Counter(),
                                                known_residual=Counter(), optimistic_spectral=Counter(),
                                                best_cheap=Counter(), best_directional=Counter())
    rows = []
    for vector in source:
        original = [dot(weight, vector) + offset for weight, offset in zip(matrix, bias, strict=True)]
        energy = dot(original, original)
        assert energy > 0
        outcomes = {}
        for bits in BITS:
            error = encoded(vector, bits)
            error_energy = dot(error, error)
            residual = [dot(weight, error) for weight in matrix]
            actual_error = dot(residual, residual)
            assert actual_error <= whole_upper * error_energy
            pilots = {}
            for count in PILOTS:
                chosen = order[:count]
                observed = sum(residual[index]**2 for index in chosen)
                lower = sum(original[index]**2 for index in chosen)
                row_sum, tail_lower, tail_upper = tail[count]
                upper = min(whole_upper * error_energy, observed + tail_upper * error_energy)
                optimistic = min(whole_lower * error_energy, observed + tail_lower * error_energy)
                initial = min(whole_row_sum * error_energy, observed + row_sum * error_energy)
                assert actual_error <= upper <= initial and lower <= energy
                pilots[count] = (lower, upper, optimistic, initial)
            outcomes[bits] = dict(
                actual_error=actual_error, coarse=whole_upper * error_energy, pilots=pilots,
                exact={divisor: after_rms(original, residual, epsilon, divisor) for divisor in TOLERANCES},
            )
        rows.append(dict(energy=energy, modes=outcomes))
        for divisor, group in summary.items():
            admitted = {bits for bits, mode in outcomes.items() if mode["exact"][divisor]}
            for bits in admitted:
                group["reference"][str(bits)] += 1
            group["reference"]["oracle_bytes"] += storage(min(admitted, default=16), len(vector))
            for count, item in group["candidates"].items():
                best = {"cheap": 16, "directional": 16}
                for bits, mode in outcomes.items():
                    lower, upper, optimistic, _ = mode["pilots"][count]
                    item["optimistic_spectral"][bits] += sufficient(energy, optimistic, divisor)
                    checks = {
                        "cheap": sufficient(lower, mode["coarse"], divisor),
                        "directional": sufficient(lower, upper, divisor),
                        "known_reference": sufficient(energy, upper, divisor),
                        "known_residual": sufficient(lower, mode["actual_error"], divisor),
                    }
                    for label, valid in checks.items():
                        assert not valid or bits in admitted
                        item[label][bits] += valid
                        if valid and label in best:
                            best[label] = min(best[label], bits)
                for label, bits in best.items():
                    item[f"best_{label}"][str(bits)] += 1
                    item[f"best_{label}"]["bytes"] += storage(bits, len(vector))
    return dict(order=order, spectral=(whole_row_sum, whole_lower, whole_upper), residual_spectral=tail, rows=rows, summary=summary)


def controls():
    assert after_rms([3, 4], [0, 0], 1, 128)
    assert not after_rms([3, 4], [-6, -8], 1, 32)
    assert not after_rms([1, 0], [0, 1], 0, 32)
    assert gram([[3, 4], [4, -3]]) == [[25, 0], [0, 25]]
    assert spectral([[4, -2], [-2, 4]], (0, 1)) == (6, 5, 6)
    assert storage(4, 768) == 390
    assert storage(8, 768) == 774


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    controls()
    spec = json.loads(PROTOCOL.read_text())
    matrix, source, bias, epsilon, metadata = captured(spec)
    result = main_result(matrix, source, bias, epsilon)
    result["source"] = metadata
    args.output.parent.mkdir(exist_ok=True, parents=True)
    data = json.dumps(result, separators=(",", ":"), sort_keys=True).encode()
    args.output.write_bytes(gzip.compress(data, mtime=0))
    print("PILOTS", json.dumps(result["summary"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
