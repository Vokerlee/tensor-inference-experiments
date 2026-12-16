"""Check class ambiguity and receiver projections independently."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
import json
from math import ceil, floor, isqrt
from pathlib import Path
from statistics import median

from audit_learned_column_observer import dot, quantizer
from audit_streamed_rms_receiver import exact_pairs
from receiver_probes import inputs


def determinant_mod(matrix, prime):
    product = 1
    for i, row in enumerate(matrix):
        pivot = next((j for j in range(i, len(matrix)) if matrix[j][i] % prime), None)
        if pivot is None:
            return 0
        if pivot != i:
            matrix[i], matrix[pivot] = matrix[pivot], row
            product = -product
        divisor = matrix[i][i] % prime
        product = product * divisor % prime
        inverse = pow(divisor, -1, prime)
        for below in matrix[i + 1:]:
            factor = below[i] * inverse % prime
            if factor:
                for k in range(i + 1, len(matrix)):
                    below[k] = (below[k] - factor * matrix[i][k]) % prime
    return product % prime


def verify_witnesses(previous, matrix, rank_witnesses, prime):
    assert prime > 2 and all(prime % i for i in range(2, isqrt(prime) + 1))
    assert rank_witnesses.keys() == previous["layouts"].keys()
    determinants = {}
    for name, pairs in rank_witnesses.items():
        groups = previous["layouts"][name]["groups"]
        assert sorted(j for group in groups for j in group) == list(range(len(matrix[0])))
        allowed = {(group[0], j) for group in groups for j in group[1:]}
        assert len(pairs) == len(matrix)
        assert all(tuple(pair) in allowed for pair in pairs)
        witness = [[(row[j] - row[a]) % prime for a, j in pairs] for row in matrix]
        residue = determinant_mod(witness, prime)
        assert residue != 0
        determinants[name] = residue
    return determinants


def verify_caps(weight, width, caps):
    # Form the already projected weight rows before constructing their Gram.
    addresses = [range(i, i + width) for i in range(0, len(weight[0]), width)]
    grams = [[[sum(a[k] * b[k] for k in block) for b in weight] for a in weight] for block in addresses]
    for mask in range(1, 1 << len(addresses)):
        blocks = [g for j, g in enumerate(grams) if mask & (1 << j)]
        cap = max(sum(abs(sum(g[i][j] for g in blocks)) for j in range(len(weight)))
                  for i in range(len(weight)))
        assert cap == caps[str(mask)]


def verify_profile(matrix, bias, profile, protocol, spec, label):
    width, group = spec["physical_k"], protocol["output_group"]
    scale = profile["denominator"]
    expected = group if label == "signed" else 1
    assert scale == expected and len(profile["records"]) * group == len(matrix)
    remainder = [[scale * x for x in row] for row in matrix]
    dense = []
    for block, record in enumerate(profile["records"]):
        q = dict(record["direction"])
        assert len(q) == expected
        assert all(block * group <= i < (block + 1) * group and s in (-1, 1) for i, s in q.items())
        direction = [q.get(i, 0) for i in range(len(matrix))]
        assert all(dot(direction, other) == 0 for other in dense)
        dense.append(direction)
        exact = [dot(direction, column) for column in zip(*matrix, strict=True)]
        assert exact == record["coefficients"] and dot(direction, bias) == record["bias"]
        for i, sign in q.items():
            remainder[i] = [v - sign * projection for v, projection in zip(remainder[i], exact, strict=True)]
        decoded = []
        limit = 2 ** (protocol["coefficient_bits"] - 1) - 1
        for start, packed in zip(range(0, len(exact), width), record["encoded"], strict=True):
            block_values = exact[start:start + width]
            step = 1 << packed["shift"]
            assert max(map(abs, block_values)) <= limit * step
            assert step == 1 or max(map(abs, block_values)) > limit * (step // 2)
            reconstructed = []
            for value, code in zip(block_values, packed["codes"], strict=True):
                assert abs(code) <= limit and code == round(Fraction(value, step))
                reconstructed.append(code * step)
            assert packed["radius"] == max(abs(a - b) for a, b in zip(block_values, reconstructed, strict=True))
            decoded.extend(reconstructed)
        record["decoded"] = decoded
    verify_caps(remainder, width, profile["caps"])
    return dense


def projection_interval(vector, output, records, directions, scale, width, exact, bias):
    lower = upper = 0
    for record, direction in zip(records, directions, strict=True):
        true_value = dot(output, direction)
        if exact:
            midpoint = dot(vector, record["coefficients"]) + (record["bias"] if bias else 0)
            assert true_value == midpoint
            radius = 0
        else:
            midpoint = dot(vector, record["decoded"]) + (record["bias"] if bias else 0)
            radius = sum(packed["radius"] * sum(map(abs, vector[start:start + width]))
                         for start, packed in zip(range(0, len(vector), width), record["encoded"], strict=True))
            assert abs(true_value - midpoint) <= radius
        lower += max(0, abs(midpoint) - radius)**2
        upper += (abs(midpoint) + radius)**2
    return Fraction(lower, scale), Fraction(upper, scale)


def check_cases(result, matrix, rows, bias, eps, info, spec, directions):
    width = spec["physical_k"]
    counts = Counter()
    ratios = {}
    iter_cases = iter(result["cases"])
    for row_index, x in zip(info["selected"], rows, strict=True):
        ref = [dot(w, x) + b for w, b in zip(matrix, bias, strict=True)]
        r = dot(ref, ref)
        reference = {}
        for name, profile in result["profiles"].items():
            for mode in ("exact", "int8"):
                lo, _ = projection_interval(x, ref, profile["records"], directions[name],
                                            profile["denominator"], width, mode == "exact", True)
                key = f"{name}/{mode}"
                reference[key] = floor(lo)
                assert 0 <= reference[key] <= r
                ratios.setdefault(key, []).append(float(lo / r))
        for bits in spec["widths"]:
            residuals = quantizer(x, bits, width)
            for mask in range(1, 1 << len(residuals)):
                case = next(iter_cases)
                assert (case["row"], case["bits"], case["mask"]) == (row_index, bits, mask)
                delta = [v if mask & (1 << j) else 0 for j, block in enumerate(residuals) for v in block]
                error = [dot(w, delta) for w in matrix]
                after = [y + d for y, d in zip(ref, error, strict=True)]
                scalar = dot(delta, delta)
                e = dot(error, error)
                cap = result["unprojected"][str(mask)] * scalar
                assert (case["reference"], case["error"], case["source_cap"]) == (r, e, cap)
                assert e <= cap
                truth = [exact_pairs(ref, after, eps, k) for k in spec["tolerance_denominators"]]
                assert case["exact"] == truth
                checks = {}
                assert set(case["bounds"]) == set(reference)
                for key, (rlo, ehi) in case["bounds"].items():
                    name, mode = key.split("/")
                    profile = result["profiles"][name]
                    scale = profile["denominator"]
                    _, projection = projection_interval(delta, error, profile["records"], directions[name],
                                                        scale, width, mode == "exact", False)
                    remainder_cap = Fraction(profile["caps"][str(mask)] * scalar, scale * scale)
                    true_projection = sum(Fraction(dot(direction, error)**2, scale)
                                          for direction in directions[name])
                    assert 0 <= e - true_projection <= remainder_cap
                    assert e <= ehi == min(cap, ceil(projection + remainder_cap))
                    assert rlo == reference[key]
                    checks[key] = (rlo, ehi)
                for k, visible in zip(spec["tolerance_denominators"], truth, strict=True):
                    prefix = f"{bits}/{k}"
                    counts[f"{prefix}/cases"] += 1
                    counts[f"{prefix}/exact_visible"] += visible
                    lhs = 4 * k**4
                    rhs = 4 * k * k - 1
                    counts[f"{prefix}/exact_tangent"] += lhs * e <= rhs * (eps + r)
                    counts[f"{prefix}/unprojected_with_exact_R"] += lhs * cap <= rhs * (eps + r)
                    for key, (rlo, ehi) in checks.items():
                        certified = lhs * ehi <= rhs * (eps + rlo)
                        assert not certified or visible
                        counts[f"{prefix}/{key}"] += certified
                        counts[f"{prefix}/{key}/exact_R"] += lhs * ehi <= rhs * (eps + r)
                        counts[f"{prefix}/{key}/exact_E"] += lhs * e <= rhs * (eps + rlo)
    assert next(iter_cases, None) is None
    return counts, {key: dict(min=min(values), median=median(values), max=max(values))
                    for key, values in ratios.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    arg = parser.parse_args()
    protocol, spec, previous, (matrix, rows, bias, eps, info) = inputs()
    result = json.loads(gzip.decompress((arg.directory / "summary.json.gz").read_bytes()))
    assert result["matched"] == info == previous["matched"]
    determinants = verify_witnesses(previous, matrix, result["rank_witnesses"], protocol["rank_prime"])
    verify_caps(matrix, spec["physical_k"], result["unprojected"])
    assert set(result["profiles"]) == {"coordinate", "signed"}
    directions = {name: verify_profile(matrix, bias, profile, protocol, spec, name)
                  for name, profile in result["profiles"].items()}
    counts, ratios = check_cases(result, matrix, rows, bias, eps, info, spec, directions)
    summary = dict(rank_determinants=determinants, counts=counts, reference_ratios=ratios,
                   compared_masks_per_geometry=len(result["unprojected"]))
    (arg.directory / "audit.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
