"""Replay a partial Winograd receiver with interval-gated common planes."""

import argparse
import gzip
from hashlib import file_digest
import itertools
import json
from math import fsum, isfinite
from pathlib import Path
from zipfile import ZipFile

from ltx_lowering_receiver_comparison import ARCHIVE, CAPTURE, ROOT, load_array


NATIVE = ROOT / "reports/statistics/2026-12-02-ltx-native-convolution-captures"
NATIVE_CAPTURE = "ltx-bitchecked-native128-20261202"
AXIS = ((1, 1, 1, 0), (0, 1, -1, -1))
COMMON = (1, 5, 9, 13)
INVERSE = tuple(
    tuple((i * 4 + j, AXIS[y][i] * AXIS[x][j])
          for i in range(4) for j in range(4) if AXIS[y][i] * AXIS[x][j])
    for y, x in itertools.product(range(2), repeat=2)
)
PANEL = 128


def diff(left, right, common):
    return max(0.0, right + common) - max(0.0, left + common)


def bound(left, right, center, extra_lo, extra_hi):
    result = diff(left, right, center)
    return max(abs(diff(left, right, center + extra_lo) - result),
               abs(diff(left, right, center + extra_hi) - result))


def audit_controls():
    grid = range(-3, 4)
    checks = 0
    for left, right, lo, hi in itertools.product(grid, repeat=4):
        if lo > hi:
            continue
        expected = max(abs(diff(left, right, c) - diff(left, right, 0.0))
                       for c in range(lo, hi + 1))
        assert expected == bound(left, right, 0.0, lo, hi)
        checks += 1
    assert diff(-3, -2, 0) == 0 and diff(-3, -2, 4) == 1
    assert diff(3, 2, 0) == -1 and diff(3, 2, 4) == -1
    return checks


def read_files(root):
    return {entry["archive"]: entry for entry in json.loads(
        (root / "evidence.json").read_bytes()
    )["files"]}


def checked_file(root, relative, rows):
    item = rows[relative]
    path = root / relative
    assert path.stat().st_size == item["bytes"]
    with path.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == item["sha256"]
    return path


def forward_offsets(channels, region, row):
    tile, time = divmod(row, 2)
    tile_y, tile_x = divmod(tile, 2)
    return (region * channels * 32 + time * 16 + tile_y * 8 + tile_x * 2)


def panel_cases(products, left, right, source_row, plane_step, channels,
                first, last, bias, ref, direct, archived):
    """Assess one tile and output panel. Bounds are supplied by hindsight."""
    starts = [i * plane_step + source_row * channels for i in range(16)]
    common_values = [products[starts[i] + first:starts[i] + last] for i in COMMON]
    minima = list(map(min, common_values))
    maxima = list(map(max, common_values))
    prefix_bounds = []
    for y in range(2):
        terms = [(min(a * lo, a * hi), max(a * lo, a * hi))
                 for a, lo, hi in zip(AXIS[y], minima, maxima, strict=True)]
        prefix_bounds.append([(fsum(x[0] for x in terms[k:]),
                               fsum(x[1] for x in terms[k:])) for k in range(4)])
    ref_peak = full_error = direct_error = max_reconstruction = 0.0
    maxima_by_depth = [[0.0] * 4 for _ in range(3)]
    exact_quality = [0.0] * 5
    for c in range(first, last):
        plane = [products[p + c] for p in starts]
        base = [fsum([bias[c], *(plane[i] * sign for i, sign in weights if i not in COMMON)])
                for weights in INVERSE]
        center = [plane[i] for i in COMMON]
        for y in range(2):
            i = left + c * 32 + y * 4
            j = right + c * 32 + y * 4
            a, b = base[2 * y:2 * y + 2]
            row = tuple(s * t for s, t in zip(AXIS[y], center, strict=True))
            c_all = fsum(row)
            truth = diff(ref[i], ref[j], 0.0)
            full = diff(a, b, c_all)
            before = diff(archived[i], archived[j], 0.0)
            direct_error = max(direct_error, abs(diff(direct[i], direct[j], 0.0) - truth))
            full_error = max(full_error, abs(full - truth))
            ref_peak = max(ref_peak, abs(truth))
            pair_envelope = 0.0
            for position, base_value in ((i, a), (j, b)):
                error = abs(base_value + c_all - archived[position])
                coordinates = INVERSE[2 * y + int(position == j)]
                magnitude = fsum([abs(bias[c]), *(abs(plane[k]) for k, _ in coordinates)])
                envelope = 128 * 2.0 ** -24 * magnitude + 128 * 2.0 ** -149
                assert error <= envelope
                max_reconstruction = max(max_reconstruction, error)
                pair_envelope += envelope
            assert abs(before - full) <= pair_envelope
            exact_quality[4] = max(exact_quality[4], abs(full - truth))
            prefix = 0.0
            for k, next_value in enumerate(row):
                current = diff(a, b, prefix)
                exact_quality[k] = max(exact_quality[k], abs(current - truth))
                deletion = abs(current - full)
                radius = fsum(abs(x) for x in row[k:])
                lo, hi = prefix_bounds[y][k]
                scalar = bound(a, b, prefix, -radius, radius)
                panel = bound(a, b, prefix, lo, hi)
                slack = (abs(a) + abs(b) + fsum(abs(x) for x in row)) * 2.0 ** -44
                assert deletion <= min(scalar, panel) + slack
                maxima_by_depth[0][k] = max(maxima_by_depth[0][k], deletion)
                maxima_by_depth[1][k] = max(maxima_by_depth[1][k], scalar)
                maxima_by_depth[2][k] = max(maxima_by_depth[2][k], panel)
                prefix = fsum(row[:k + 1])
    assert all(isfinite(x) for x in (ref_peak, full_error, direct_error))
    return dict(peak=ref_peak, bounds=maxima_by_depth, quality=exact_quality,
                direct=direct_error, full=full_error, reconstruction=max_reconstruction)


def inspect_operator(number, encoded_index, native_index):
    template = f"{CAPTURE}/operator{number:03d}"
    with ZipFile(checked_file(ARCHIVE, template + "-spatial-f2-operands.npz", encoded_index)) as source:
        (planes, rows, channels), products = load_array(source, "plane_products", "<f4")
        dims, axis = load_array(source, "inverse_axis", "<f4")
        assert dims == (2, 4) and tuple(axis) == AXIS[0] + AXIS[1]
    with ZipFile(checked_file(NATIVE, f"{NATIVE_CAPTURE}/call{number:03d}.npz", native_index)) as source:
        dims, bias = load_array(source, "bias", "<f4")
        assert dims == (channels,)
    with ZipFile(checked_file(ARCHIVE, template + "-outputs.npz", encoded_index)) as source:
        shape, ref = load_array(source, "reference_fp64", "<f8")
        direct_shape, direct = load_array(source, "direct-im2col__output", "<f4")
        winograd_shape, winograd = load_array(source, "spatial-f2__output", "<f4")
    regions = shape[0]
    assert shape == direct_shape == winograd_shape == (regions, channels, 2, 4, 4)
    assert planes == 16 and rows == regions * 8
    result = []
    for region, row in itertools.product(range(regions), range(8)):
        base = forward_offsets(channels, region, row)
        product_row = row * regions + region
        for first in range(0, channels, PANEL):
            end = min(first + PANEL, channels)
            values = panel_cases(products, base, base + 1, product_row,
                                 rows * channels, channels, first, end, bias, ref, direct, winograd)
            result.append(dict(operator=number, region=region, row=row, panel=first // PANEL,
                               lanes=end - first, **values))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, choices=range(3), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    encoded_index, native_index = read_files(ARCHIVE), read_files(NATIVE)
    checks = audit_controls()
    selected = list(range(args.phase, 45, 3))
    records = []
    for number in selected:
        records.extend(inspect_operator(number, encoded_index, native_index))
        print(f"operator {number} complete", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    payload = dict(checks=checks, operators=selected, records=records)
    (args.output / f"phase-{args.phase}.json.gz").write_bytes(
        gzip.compress(json.dumps(payload, allow_nan=False).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
