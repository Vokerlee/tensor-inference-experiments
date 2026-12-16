"""Evaluate output-aligned linear observations before a learned receiver."""

import argparse
from fractions import Fraction
import gzip
import io
import json
from pathlib import Path
from zipfile import ZipFile

from audit_gemm_rms_periodic import exact_after_rms
from learned_column_observer import inner, nearest, rounded
from learned_column_observer_inputs import PROTOCOL, ROOT, captured, checked


SPEC = ROOT / "data/receiver-probes-20261216/protocol.json"


def inputs():
    protocol = json.loads(SPEC.read_bytes())
    spec = json.loads(PROTOCOL.read_bytes())
    prior = checked(protocol["previous_evidence"], protocol["previous_evidence_sha256"])
    with ZipFile(io.BytesIO(prior)) as archive:
        previous = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    return protocol, spec, previous, captured(spec)


def difference_basis(matrix, groups, prime):
    columns = list(zip(*matrix, strict=True))
    basis = {}
    selected = []
    for anchor, *members in groups:
        for index in members:
            vector = [(a - b) % prime for a, b in zip(columns[index], columns[anchor], strict=True)]
            for pivot in sorted(basis):
                factor = vector[pivot]
                if factor:
                    row = basis[pivot]
                    for i in range(pivot, len(vector)):
                        vector[i] = (vector[i] - factor * row[i]) % prime
            pivot = next((i for i, value in enumerate(vector) if value), None)
            if pivot is None:
                continue
            inverse = pow(vector[pivot], -1, prime)
            basis[pivot] = [value * inverse % prime for value in vector]
            selected.append([anchor, index])
            if len(selected) == len(matrix):
                return selected
    raise ValueError("No full output rank witness for the declared partition")


def output_grams(matrix, width):
    grams = []
    for start in range(0, len(matrix[0]), width):
        rows = [row[start:start + width] for row in matrix]
        lower = [[inner(row, other) for other in rows[:i + 1]] for i, row in enumerate(rows)]
        grams.append([row + [lower[j][i] for j in range(i + 1, len(rows))]
                      for i, row in enumerate(lower)])
    return grams


def probes(gram, group, signed):
    vectors = []
    for start in range(0, len(gram), group):
        indices = list(range(start, start + group))
        if signed:
            candidates = [[(-1 if (code & i).bit_count() % 2 else 1) for i in range(group)]
                          for code in range(group)]
            best = max(candidates, key=lambda signs: sum(
                signs[i] * signs[j] * gram[a][b]
                for i, a in enumerate(indices) for j, b in enumerate(indices)))
            vectors.append(list(zip(indices, best, strict=True)))
        else:
            best = max(indices, key=lambda i: gram[i][i])
            vectors.append([(best, 1)])
    return vectors


def left_project(matrix, directions, denominator):
    """Apply denominator times the orthogonal complement projector."""
    result = [[denominator * a for a in row] for row in matrix]
    for q in directions:
        direction = [sum(sign * matrix[i][j] for i, sign in q)
                     for j in range(len(matrix[0]))]
        weight = denominator // len(q)
        for i, sign in q:
            result[i] = [v - sign * weight * p for v, p in zip(result[i], direction, strict=True)]
    return result


def caps(grams, directions, denominator):
    """Upper bound the projected output Gram on each input block mask."""
    projected = []
    for gram in grams:
        left = left_project(gram, directions, denominator)
        projected.append(left_project(list(zip(*left, strict=True)), directions, denominator))
    result = {}
    for mask in range(1, 1 << len(grams)):
        blocks = [g for i, g in enumerate(projected) if mask & (1 << i)]
        result[str(mask)] = max(sum(abs(sum(column)) for column in zip(*rows, strict=True))
                                for rows in zip(*blocks, strict=True))
    return result


def encode_probe(coefficients, width, bits):
    blocks = []
    cap = (1 << (bits - 1)) - 1
    for start in range(0, len(coefficients), width):
        raw = coefficients[start:start + width]
        peak = max(map(abs, raw))
        shift = ((peak + cap - 1) // cap - 1).bit_length() if peak else 0
        step = 1 << shift
        codes = [nearest(x, step) for x in raw]
        radius = max(abs(x - y * step) for x, y in zip(raw, codes, strict=True))
        blocks.append(dict(shift=shift, codes=codes, radius=radius))
    return blocks


def descriptor(matrix, bias, grams, width, group, bits, signed):
    full = [[sum(elements) for elements in zip(*rows, strict=True)] for rows in zip(*grams, strict=True)]
    directions = probes(full, group, signed)
    denominator = group if signed else 1
    records = []
    for q in directions:
        coefficients = [sum(sign * matrix[i][j] for i, sign in q) for j in range(len(matrix[0]))]
        records.append(dict(direction=q, coefficients=coefficients, bias=sum(sign * bias[i] for i, sign in q),
                            encoded=encode_probe(coefficients, width, bits)))
    return dict(records=records, denominator=denominator, caps=caps(grams, directions, denominator))


def measurements(vector, profile, width, encoded, bias):
    """Per-block projected intervals, assembled later for each mask."""
    blocks = [vector[start:start + width] for start in range(0, len(vector), width)]
    masses = [sum(map(abs, block)) for block in blocks] if encoded else None
    result = []
    for record in profile["records"]:
        center = record["bias"] if bias else 0
        if encoded:
            observations = [
                (inner(block, packed["codes"]) << packed["shift"], mass * packed["radius"])
                for block, packed, mass in zip(blocks, record["encoded"], masses, strict=True)
            ]
        else:
            coeff = record["coefficients"]
            observations = [(inner(block, coeff[j * width:(j + 1) * width]), 0)
                            for j, block in enumerate(blocks)]
        result.append((center, observations))
    return result


def energies(observation, mask):
    lower = upper = 0
    for bias, blocks in observation:
        chosen = [block for j, block in enumerate(blocks) if mask & (1 << j)]
        center = abs(bias + sum(projected for projected, _ in chosen))
        radius = sum(radius for _, radius in chosen)
        lower += max(0, center - radius)**2
        upper += (center + radius)**2
    return lower, upper


def finite_rows(spec, previous, matrix, inputs_, bias, eps, info, profiles, unprojected):
    width = spec["physical_k"]
    modes = [(f"{name}/{mode}", profile, mode == "int8") for name, profile in profiles.items()
             for mode in ("exact", "int8")]
    cases = []
    archived = iter(previous["cases"])
    for pos, x in zip(info["selected"], inputs_, strict=True):
        reference = [inner(row, x) + b for row, b in zip(matrix, bias, strict=True)]
        r = inner(reference, reference)
        full = (1 << (len(x) // width)) - 1
        lower = {name: energies(measurements(x, pf, width, encoded, True), full)[0]
                 for name, pf, encoded in modes}
        for bits in spec["widths"]:
            residuals = rounded(x, bits, width)
            energy = [inner(block, block) for block in residuals]
            pooled = [value for block in residuals for value in block]
            observed = {name: measurements(pooled, pf, width, encoded, False)
                        for name, pf, encoded in modes}
            block_outputs = [[inner(row[j * width:(j + 1) * width], block) for row in matrix]
                             for j, block in enumerate(residuals)]
            for mask in range(1, full + 1):
                indices = [j for j in range(len(energy)) if mask & (1 << j)]
                error = [sum(values) for values in zip(*(block_outputs[j] for j in indices), strict=True)]
                e = inner(error, error)
                after = [a + b for a, b in zip(reference, error, strict=True)]
                exact = [exact_after_rms(reference, after, eps, k) for k in spec["tolerance_denominators"]]
                old = next(archived)
                assert [old[key] for key in ("row", "bits", "mask", "reference", "error", "exact")] == [
                    pos, bits, mask, r, e, exact
                ]
                source_energy = sum(energy[j] for j in indices)
                cap = unprojected[str(mask)] * source_energy
                bounds = {}
                for name, profile, _ in modes:
                    scale = profile["denominator"]
                    _, projected = energies(observed[name], mask)
                    upper = Fraction(projected, scale) + Fraction(
                        profile["caps"][str(mask)] * source_energy, scale**2
                    )
                    bounds[name] = [lower[name] // scale, min(cap, -(-upper.numerator // upper.denominator))]
                cases.append(dict(row=pos, bits=bits, mask=mask, reference=r, error=e, source_cap=cap,
                                  exact=exact, bounds=bounds))
    assert next(archived, None) is None
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol, spec, previous, (matrix, rows, bias, eps, info) = inputs()
    assert info == previous["matched"] and eps == previous["epsilon"]
    rank_witnesses = {name: difference_basis(matrix, layout["groups"], protocol["rank_prime"])
                      for name, layout in previous["layouts"].items()}
    grams = output_grams(matrix, spec["physical_k"])
    unprojected = caps(grams, [], 1)
    profiles = {name: descriptor(matrix, bias, grams, spec["physical_k"], protocol["output_group"],
                                 protocol["coefficient_bits"], signed)
                for name, signed in (("coordinate", False), ("signed", True))}
    cases = finite_rows(spec, previous, matrix, rows, bias, eps, info, profiles, unprojected)
    result = dict(matched=info, rank_witnesses=rank_witnesses, unprojected=unprojected,
                  profiles=profiles, cases=cases)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"rank_witnesses": len(rank_witnesses), "cases": len(cases)}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
