"""Track exact block-energy support across convolution lowerings and receivers."""

import argparse
import gzip
from hashlib import sha256
import io
from itertools import product
import json
from math import isqrt
from pathlib import Path
from zipfile import ZipFile

from bf16_common_lattice import grouped
from conv_budgeted_issues import biases, blocks, round_group, weights


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-receiver-energy-20261216/protocol.json"
PIXELS = tuple(4 * (y + i) + x + j
               for y, x, i, j in product(range(2), range(2), range(3), range(3)))


def pinned(path, digest):
    data = (ROOT / path).read_bytes()
    assert sha256(data).hexdigest() == digest
    return data


def inputs():
    spec = json.loads(PROTOCOL.read_bytes())
    source = json.loads(pinned(spec["source_protocol"], spec["source_sha256"]))
    with ZipFile(io.BytesIO(pinned(spec["previous_evidence"], spec["previous_sha256"]))) as archive:
        prior = json.loads(gzip.decompress(archive.read("cases.json.gz")))
    assert prior["protocol_sha256"] == spec["source_sha256"]
    captures = {key: [(a >> 16, b >> 16) for a, b in words]
                for archive in source["archives"] for key, words in grouped(archive, source)}
    return spec, source, prior["cases"], captures


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def contrast(values):
    return [values[i] - values[i + 1] for i in range(0, len(values), 2)]


def contrast_gram(matrix):
    difference_rows = [[a - b for a, b in zip(left, right, strict=True)]
                       for left, right in zip(matrix[::2], matrix[1::2], strict=True)]
    return gram(difference_rows)


def gram(rows):
    return [[dot(a, b) for b in rows] for a in rows]


def ceil_root(value):
    root = isqrt(value)
    return root + (root * root < value)


def spectral(gramian):
    floor1 = max(sum(map(abs, row)) for row in gramian)
    square = [[dot(a, b) for b in gramian] for a in gramian]
    floor2 = ceil_root(max(sum(map(abs, row)) for row in square))
    return min(floor1, floor2)


def matrix_rows(kernel, gain):
    return [[2 * s * coefficient for coefficient in row] for row in kernel for s in gain]


def prepare(pairs, family, outputs, bits, path):
    filters = weights(len(pairs) // 8, outputs, family)
    matrices, values, deltas = [], [], []
    for row, kernel, gain in blocks(pairs, filters, outputs, path):
        matrices.append(matrix_rows(kernel, gain))
        values.append(row)
        deltas.append(round_group(row, bits)[1])
    return matrices, values, deltas


def source_packets(prepared):
    matrices, values, deltas = prepared
    shared = []
    for p in range(16):
        copies = [j for j, index in enumerate(PIXELS) if index == p]
        assert all(values[j] == values[copies[0]] and deltas[j] == deltas[copies[0]] for j in copies)
        spatial = [[sum(col) for col in zip(*rows, strict=True)]
                   for rows in zip(*(matrices[j] for j in copies), strict=True)]
        shared.append((spatial, values[copies[0]], deltas[copies[0]]))
    return list(zip(*shared, strict=True))


def structure(index, path):
    if path == "winograd":
        a, b = divmod(index, 4)
        return (a in (1, 2), b in (1, 2))
    if path == "im2col":
        return index // 9
    return 0


def relu_endpoint(value, radius):
    return max(0, value + radius) - max(0, value)


def root_limits(value):
    lower = isqrt(value)
    return lower, lower + (lower * lower < value)


def row_limits(grams, energy, active):
    lower = [0] * len(grams[0])
    upper = [0] * len(lower)
    for j in active:
        for i, row in enumerate(grams[j]):
            lo, hi = root_limits(row[i] * energy[j])
            lower[i] += lo
            upper[i] += hi
    return lower, upper


def bound(records, order, path, reference, expected=None, copies=None):
    matrices, operands, errors = records
    precomputed = list(map(gram, matrices))
    contrasts = [contrast_gram(matrix) for matrix in matrices]
    energy = [dot(error, error) for error in errors]
    contributions = [[dot(row, e) for row in matrix] for matrix, e in zip(matrices, errors, strict=True)]
    nominal = [sum(x) for x in zip(*([dot(row, x) for row in m]
                                    for m, x in zip(matrices, operands, strict=True)), strict=True)]
    assert nominal == reference
    bias_profiles = biases(reference)
    pooled = [[0] * len(reference) for _ in reference]
    site_grams = {group: [[0] * len(reference) for _ in reference]
                  for group in {structure(j, path) for j in order}}
    site_energy = dict.fromkeys(site_grams, 0)
    standalone = list(map(spectral, precomputed))
    sums = dict.fromkeys(site_grams, 0)
    active = []
    total_e = 0
    delta = [0] * len(reference)
    output = []
    for index in [None, *order]:
        if index is not None:
            active.append(index)
            total_e += energy[index]
            delta = [a + b for a, b in zip(delta, contributions[index], strict=True)]
            group = structure(index, path)
            site_energy[group] += energy[index]
            sums[group] += standalone[index] * energy[index]
            for i, row in enumerate(precomputed[index]):
                for k, item in enumerate(row):
                    pooled[i][k] += item
                    site_grams[group][i][k] += item
        lo, hi = row_limits(precomputed, energy, active)
        clo, chi = row_limits(contrasts, energy, active)
        plain = spectral(pooled) * total_e
        if path == "im2col":
            separated = sum(spectral(g) * site_energy[k] for k, g in site_grams.items())
        elif path == "winograd":
            separated = sum(ceil_root(value) for value in sums.values())**2
        else:
            separated = plain
        result = {
            "pre": [max(lo), max(hi), max(map(abs, delta)), min(plain, separated, dot(hi, hi)), dot(delta, delta)],
            "contrast": [max(clo), max(chi), max(map(abs, contrast(delta))), dot(chi, chi),
                         dot(contrast(delta), contrast(delta))],
            "pooled": plain,
            "structured": separated,
        }
        for receiver, offsets in bias_profiles.items():
            z = [a + b for a, b in zip(reference, offsets, strict=True)]
            lower = [relu_endpoint(x, r) for x, r in zip(z, lo, strict=True)]
            upper = [relu_endpoint(x, r) for x, r in zip(z, hi, strict=True)]
            observed = [max(0, x + d) - max(0, x) for x, d in zip(z, delta, strict=True)]
            result[receiver] = [max(lower), max(upper), max(map(abs, observed)),
                                min(plain, separated, dot(upper, upper)), dot(observed, observed)]
            if expected is not None:
                assert result[receiver][2] == expected[len(active), receiver]
        if copies is not None:
            copy_indices = [j for j, p in enumerate(PIXELS) if p in active]
            cgrams = copies[0]
            cenergies = copies[1]
            assert row_limits(cgrams, cenergies, copy_indices) == (lo, hi)
            _, copy_upper = row_limits(copies[2], cenergies, copy_indices)
            result["independent_copy_contrast"] = max(copy_upper)
        for receiver in ("pre", "contrast", "relu", "threshold"):
            lower, upper, realized, l2, exact_l2 = result[receiver]
            assert lower <= upper and realized <= upper and exact_l2 <= l2
        output.append(result)
    return dict(order=order, energies=energy, stages=output)


def evaluate(named, source, captures):
    by_key = {(tuple(row["key"]), row["family"], row["bits"], row["path"]): row for row in named}
    result = []
    for identity, prior in by_key.items():
        key, family, bits, path = identity
        if path != "im2col":
            continue
        counterpart = by_key[key, family, bits, "winograd"]
        common = prior["reference"]
        assert common == counterpart["reference"] and prior["amplitude"] == counterpart["amplitude"]
        prepared = {name: prepare(captures[key], family, source["active_outputs"], bits, name)
                    for name in ("im2col", "winograd")}
        native = {}
        for case in (prior, counterpart):
            name = case["path"]
            expected = {(row["prefix"], row["receiver"]): row["bounds"][-1] for row in case["stats"]}
            native[name] = bound(prepared[name], case["order"], name, common, expected)
        source_order = list(dict.fromkeys(PIXELS[j] for j in prior["order"]))
        im2col_matrices, _, im2col_errors = prepared["im2col"]
        copy_grams = list(map(gram, im2col_matrices))
        copy_energy = [dot(e, e) for e in im2col_errors]
        copy_contrast = [contrast_gram(m) for m in im2col_matrices]
        common_source = bound(source_packets(prepared["im2col"]), source_order, "shared", common,
                              copies=(copy_grams, copy_energy, copy_contrast))
        for receiver in ("pre", "contrast", "relu", "threshold"):
            assert common_source["stages"][-1][receiver][2::2] == native["im2col"]["stages"][-1][receiver][2::2]
        result.append(dict(key=key, family=family, bits=bits, amplitude=prior["amplitude"],
                           shared=common_source, **native))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arg = parser.parse_args()
    _, source, named, captures = inputs()
    result = dict(cases=evaluate(named, source, captures))
    arg.output.mkdir(parents=True, exist_ok=False)
    (arg.output / "summary.json.gz").write_bytes(gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"paired_cases": len(result["cases"])}), flush=True)


if __name__ == "__main__":
    main()
