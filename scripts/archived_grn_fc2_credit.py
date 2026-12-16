"""Check relative-error credit at an archived ConvNeXt V2 GRN/FC2 boundary."""

import argparse
import ast
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct
from zipfile import ZipFile

from partial_gram_contrast import decoded, rounded_word


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/archived-grn-fc2-credit-20261216/protocol.json"
ARCHIVES = ROOT / "reports/statistics"
CAPTURE = ARCHIVES / "2026-12-04-spatial-grn-transport/spatial-grn-native224-20261204"
PREPARED = ARCHIVES / "2026-12-04-grn-gain-placement/grn-gain-placement-20261204"
K, N, SPATIAL = 384, 96, 56 * 56
GRID = 2**149


def npy(archive, name, dtype, shape, selections=None):
    code = {"<f4": "I", "|i1": "b"}[dtype]
    width = struct.calcsize(code)
    count = 1
    for axis in shape:
        count *= axis
    with archive.open(name + ".npy") as stream:
        assert stream.read(6) == b"\x93NUMPY"
        version = stream.read(2)
        assert version in (b"\x01\x00", b"\x02\x00")
        header_bytes = int.from_bytes(stream.read(2 if version[0] == 1 else 4), "little")
        assert 0 < header_bytes <= 65536
        header = ast.literal_eval(stream.read(header_bytes).decode("latin1"))
        assert header == {"descr": dtype, "shape": shape, "fortran_order": False}
        origin = stream.tell()
        assert archive.getinfo(name + ".npy").file_size == origin + count * width
        values = []
        for start, amount in selections or [(0, count)]:
            assert 0 <= start < start + amount <= count
            stream.seek(origin + start * width)
            payload = stream.read(amount * width)
            assert len(payload) == amount * width
            values.extend(value for (value,) in struct.iter_unpack("<" + code, payload))
    return values


def load(block, positions):
    layer = f"stages.0.blocks.{block}.mlp.grn"
    name = layer + ".npz"
    captured, prepared = CAPTURE / name, PREPARED / name
    with ZipFile(captured) as archive:
        original = npy(archive, "source", "<f4", (1, 56, 56, K),
                       [(position * K, K) for position in positions])
        gamma = npy(archive, "gamma", "<f4", (K,))
        normalized = npy(archive, "original_n", "<f4", (1, 1, 1, K))
    with ZipFile(prepared) as archive:
        gain = npy(archive, "gain", "<f4", (K,))
        codes = npy(archive, "fixed_codes", "|i1", (N, 2, 256))
        steps = npy(archive, "fixed_steps", "<f4", (N, 2))
        offset = npy(archive, "offset", "<f4", (N,))
    paths = (captured, prepared, CAPTURE / "report.json.gz", PREPARED / "report.json.gz")
    hashes = {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in paths}
    capture_raw, prepared_raw = (gzip.decompress(path.read_bytes()) for path in paths[2:])
    capture_report, prepared_report = json.loads(capture_raw), json.loads(prepared_raw)
    assert capture_report["status"] == prepared_report["status"] == "complete"
    assert prepared_report["parents"][0]["sha256"] == sha256(capture_raw).hexdigest()
    for path, report in zip(paths[:2], (capture_report, prepared_report), strict=True):
        call, = (call for call in report["calls"] if call["layer"] == layer)
        assert call["arrays_sha256"] == hashes[str(path.relative_to(ROOT))]
    return original, gamma, normalized, gain, codes, steps, offset, hashes


def units(word):
    value = decoded(word) * GRID
    assert value.denominator == 1
    return value.numerator


def operands(archive):
    original, gamma, normalized, gain, codes, steps, offset, _ = archive
    assert gain == [rounded_word(1 + decoded(rounded_word(decoded(g) * decoded(n))))
                    for g, n in zip(gamma, normalized, strict=True)]
    assert all(0x00800000 <= word < 0x7F800000 for word in steps)
    assert not any(codes[512 * j + i] for j in range(N) for i in range(K, 512))
    weights = [[units(rounded_word(codes[j * 512 + i] * decoded(steps[j * 2 + i // 256])))
                for i in range(K)] for j in range(N)]
    gains = tuple(map(decoded, gain))
    rows = [[units(rounded_word(decoded(word) * g)) for word, g in
             zip(original[i:i + K], gains, strict=True)] for i in range(0, len(original), K)]
    return weights, rows, [units(word) * GRID for word in offset]


def quantize(row):
    rounded = []
    for panel in (row[:256], row[256:]):
        maximum = max(map(abs, panel))
        required = (maximum + 126) // 127
        step = 1 << (required - 1).bit_length() if required else 1
        for value in panel:
            whole, remainder = divmod(value, step)
            code = whole + (2 * remainder > step or (2 * remainder == step and whole % 2 != 0))
            assert -127 <= code <= 127
            rounded.append(step * code)
    return rounded


def slices(width):
    assert 256 % width == 0 and 128 % width == 0
    return [slice(start, start + width) for start in range(0, K, width)]


def signed_mass(values):
    positive = sum(value for value in values if value > 0)
    return positive, sum(values) - positive


def descriptors(weights, width):
    chunks = slices(width)
    return [[(min(row[chunk]), max(row[chunk])) for chunk in chunks] for row in weights]


def box(ranges, row, residual, offset, width):
    chunks = slices(width)
    references = [signed_mass(row[chunk]) for chunk in chunks]
    errors = [signed_mass(residual[chunk]) for chunk in chunks]
    lower_reference = 0
    upper_signed, upper_separate = [0] * 4, [0] * 4
    for ranges_row, constant in zip(ranges, offset, strict=True):
        lo = hi = constant
        panel_bounds = [[0, 0], [0, 0]]
        for index, chunk in enumerate(chunks):
            minimum, maximum = ranges_row[index]
            ap, an = references[index]
            ep, en = errors[index]
            lo += minimum * ap + maximum * an
            hi += maximum * ap + minimum * an
            panel = panel_bounds[chunk.start // 256]
            panel[0] += minimum * ep + maximum * en
            panel[1] += maximum * ep + minimum * en
        lower_reference += max(0, lo, -hi) ** 2
        for mask in (1, 2, 3):
            selected = [interval for i, interval in enumerate(panel_bounds) if mask & (1 << i)]
            upper_signed[mask] += max(abs(sum(a for a, _ in selected)), abs(sum(b for _, b in selected))) ** 2
            upper_separate[mask] += sum(max(abs(a), abs(b)) for a, b in selected) ** 2
    return lower_reference, upper_signed, upper_separate


def metrics(weights, row, offset, ranges):
    residual = [q - x for x, q in zip(row, quantize(row), strict=True)]
    reference = 0
    first = tail = both = separate = 0
    negative_products = 0
    for vector, intercept in zip(weights, offset, strict=True):
        reference += (intercept + sum(a * b for a, b in zip(vector, row, strict=True))) ** 2
        p = sum(vector[i] * residual[i] for i in range(256))
        q = sum(vector[i] * residual[i] for i in range(256, K))
        first += p * p
        tail += q * q
        both += (p + q) ** 2
        separate += (abs(p) + abs(q)) ** 2
        negative_products += p * q < 0
    result = {"reference": reference, "exact": [0, first, tail, both],
              "unsigned_exact": [0, first, tail, separate], "opposite_output_pairs": negative_products}
    for width, prepared in ranges.items():
        r, upper, unsigned = box(prepared, row, residual, offset, width)
        assert r <= reference
        assert all(e <= u <= v for e, u, v in zip(result["exact"], upper, unsigned, strict=True))
        result[f"box{width}"] = {"reference": r, "signed": upper, "unsigned": unsigned}
    return result


def contracts(rows, widths):
    yield "exact", [(row["reference"], row["exact"]) for row in rows]
    yield "unsigned_exact", [(row["reference"], row["unsigned_exact"]) for row in rows]
    for width in widths:
        key = f"box{width}"
        yield key + "_oracle_scale", [(row["reference"], row[key]["signed"]) for row in rows]
        yield key + "_self", [(row[key]["reference"], row[key]["signed"]) for row in rows]
        yield key + "_self_unsigned", [(row[key]["reference"], row[key]["unsigned"]) for row in rows]


def choice(rows, k, issues):
    budget = sum(reference for reference, _ in rows)
    cost = k * k
    per_row = sum(min(issues[mask] for mask, error in enumerate(errors) if error * cost <= reference)
                  for reference, errors in rows)
    pooled = min((sum(issues[mask] for mask in masks), error, masks)
                 for masks in product(range(4), repeat=len(rows))
                 if (error := sum(errors[mask] for mask, (_, errors) in zip(masks, rows, strict=True))) * cost <= budget)
    return {"pointwise": per_row, "pooled": pooled[0], "masks": list(pooled[2])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    assert protocol["block_widths"] == [256, 128]
    cohorts = protocol["spatial_cohorts"]
    positions = [position for cohort in cohorts for position in cohort]
    assert len(set(positions)) == len(positions) and all(0 <= p < SPATIAL for p in positions)
    widths = protocol["descriptor_widths"]
    hashes = {}
    layers = []
    for block in protocol["blocks"]:
        archive = load(block, positions)
        weights, rows, offset = operands(archive)
        hashes.update(archive[-1])
        ranges = {width: descriptors(weights, width) for width in widths}
        evidence = [metrics(weights, row, offset, ranges) for row in rows]
        selections = []
        first = 0
        for cohort in cohorts:
            selected = evidence[first:first + len(cohort)]
            first += len(cohort)
            policies = {name: {str(k): choice(entries, k, protocol["issue_counts"])
                               for k in protocol["tolerance_divisors"]}
                        for name, entries in contracts(selected, widths)}
            selections.append({"positions": cohort, "policies": policies})
        layers.append({"block": block, "rows": evidence, "selections": selections})
    target.mkdir(parents=True, exist_ok=False)
    summary = {"protocol_sha256": sha256(raw).hexdigest(), "inputs": hashes, "layers": layers}
    (target / "summary.json.gz").write_bytes(gzip.compress(json.dumps(summary, sort_keys=True).encode(), mtime=0))
    print(f"Computed {len(layers)} archived layers and {len(layers) * len(positions)} spatial rows", flush=True)


if __name__ == "__main__":
    main()
