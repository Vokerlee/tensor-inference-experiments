"""Compare paired producer coordinates and finite fallback on archived LTX products."""

import argparse
from collections import Counter
import gzip
from hashlib import file_digest, sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from audit_ltx_paired_format_commit import DIVISORS, E4_POSITIVE, FORMATS
from ltx_lowering_receiver_comparison import ARCHIVE, CAPTURE, ROOT
from ltx_norm2_lowering_comparison import EPSILON, norm_sources


NATIVE = ROOT / "reports/statistics/2026-12-02-ltx-native-convolution-captures"
NATIVE_CAPTURE = "ltx-bitchecked-native128-20261202"
U = 2.**-24
GAMMA = 3*U/(1-3*U)
TINY = 64*2.**-149
HALF = np.float32(.5)
TWO = np.float32(2.)
E4_CODES = np.asarray(E4_POSITIVE)


def load_bound(directory, path, identities):
    filename = directory / path
    with filename.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == identities[path]
    return np.load(filename, allow_pickle=False)


def sites(rows, regions):
    """Restore the explicit plane-row order to [region, pair, output]."""
    return rows.reshape(2, 2, 2, 2, regions, rows.shape[-1]).transpose(4, 3, 1, 0, 2, 5).reshape(regions, 16, -1)


def horizontal(p0, p1, p2, p3, bias):
    left = ((p0+p1)+p2)+bias
    right = ((p1-p2)-p3)+bias
    mean = (((p0+TWO*p1)-p3)*HALF)+bias
    delta = (((-p0-TWO*p2)-p3)*HALF)
    a0, a1, a2, a3, b = [np.abs(x.astype(np.float64)) for x in (p0, p1, p2, p3, bias)]
    transformed = (a0+2*a1+a3)/2+b + (a0+2*a2+a3)/2
    base = (a0+a1+a2+b, a1+a2+a3+b)
    return left, right, mean, delta, base, transformed


def winograd(products, bias, regions):
    planes = products.reshape(4, 4, 8*regions, len(bias))
    # Keep one explicit vertical FP32 tree for both horizontal realizations.
    rows = np.stack(((planes[0]+planes[1])+planes[2], (planes[1]-planes[2])-planes[3]))
    left, right, mean, delta, base, transformed = horizontal(*(rows[:, i] for i in range(4)), bias)
    return tuple(sites(x, regions) for x in (left, right, mean, delta, *base, transformed))


def im2col(products, bias, regions):
    direct = products[0].reshape(regions, 16, 2, len(bias))
    p0, p1 = direct[:, :, 0], direct[:, :, 1]
    left, right = p0+bias, p1+bias
    mean, delta = (p0*HALF+p1*HALF)+bias, p1*HALF-p0*HALF
    a0, a1, b = [np.abs(x.astype(np.float64)) for x in (p0, p1, bias)]
    return left, right, mean, delta, a0+b, a1+b, a0+a1+b


def encode_rows(values, name):
    values = values.astype(np.float64)
    floating = name == "E4M3FN"
    limit = E4_CODES[-1] if floating else (1 << (FORMATS[name]-1))-1
    maximum = np.max(np.abs(values), axis=-1, keepdims=True)
    mantissa, exponent = np.frexp(maximum/limit)
    scale = np.ldexp(1., exponent-(mantissa == .5))
    normalized = values/scale
    if floating:
        magnitude = np.abs(normalized)
        high = np.clip(np.searchsorted(E4_CODES, magnitude), 1, len(E4_CODES)-1)
        low_value, high_value = E4_CODES[high-1], E4_CODES[high]
        down, up = magnitude-low_value, high_value-magnitude
        quantized = np.copysign(np.where((down < up) | ((down == up) & (high % 2 == 1)), low_value, high_value), normalized)
    else:
        quantized = np.clip(np.rint(normalized), -limit, limit)
    return quantized*scale


def energy(values):
    return np.sum(values*values, axis=-1)


def normal(values):
    values = values.astype(np.float64)
    return values/np.sqrt(energy(values)/values.shape[-1] + EPSILON)[..., None]


def masked_width(codes, scales, regions):
    """Exact shared-scale availability and parity work for each direct K256 block."""
    _, _, groups, width = codes.shape
    assert width == 256
    packed = codes.reshape(regions, 16, 2, groups, width).astype(np.int16)
    factor = scales.reshape(regions, 16, 2, groups)
    a, b = packed[:, :, 0], packed[:, :, 1]
    paired = factor[:, :, 0] == factor[:, :, 1]
    odd = (a+b)&1
    mean, delta = (a+b)//2, (b-a)//2
    assert np.array_equal(mean-delta, a) and np.array_equal(mean+delta+odd, b)
    assert max(np.max(np.abs(mean)), np.max(np.abs(delta))) <= 127
    counts = odd.sum(axis=-1)
    nonzero = np.any(packed != 0, axis=-1)
    active = np.any(nonzero, axis=2)
    compatible = paired | ~np.all(nonzero, axis=2)
    # A shared scale can be imposed by rounding both stored operand rows
    # onto the larger scale. Assess this change at the input boundary only.
    source = packed.astype(np.float64)*factor[..., None]
    common = np.max(np.where(nonzero, factor, 0.), axis=2, keepdims=True)[..., None]
    common = np.where(common > 0., common, 1.)
    assert (common > 0).all()
    reencoded = np.clip(np.rint(source/common), -127, 127).astype(np.int16)
    after = reencoded.astype(np.float64)*common
    forced_odd = ((reencoded[:, :, 0]+reencoded[:, :, 1])&1).sum(axis=-1)
    changes = np.any(after != source, axis=(2, 4))
    return dict(blocks=int(counts.size), shared_scale=int(paired.sum()),
                shared_even=int((paired & (counts == 0)).sum()),
                shared_mixed=int((paired & (counts > 0) & (counts < width)).sum()),
                shared_all_odd=int((paired & (counts == width)).sum()),
                all_codes_even=int((counts == 0).sum()), all_codes_odd=int(odd.sum()), lanes=int(odd.size),
                active=int(active.sum()), shared_active=int((active & paired).sum()),
                shared_active_even=int((active & paired & (counts == 0)).sum()),
                compatible_active=int((active & compatible).sum()),
                requantized_active_changed=int((active & changes).sum()),
                requantized_active_mixed=int((active & (forced_odd > 0) & (forced_odd < width)).sum()),
                maximum_source_change=float(np.max(np.abs(after-source))))


def bit_equal(left, right):
    return left.view(np.uint32) == right.view(np.uint32)


def ordered_words(bits):
    sign = np.uint32(1 << 31)
    return np.where(bits & sign, ~bits, bits ^ sign)


def unpack_words(order):
    sign = np.uint32(1 << 31)
    return np.where(order & sign, order ^ sign, ~order)


def correction_codec(original, predicted):
    """Two-bit tags for a local FP32 correction, with full-word escapes."""
    desired = original.view(np.uint32)
    previous = ordered_words(predicted.view(np.uint32)).astype(np.int64)
    offset = ordered_words(desired).astype(np.int64)-previous
    unit = np.abs(offset) <= 1
    tags = np.where(unit, offset+1, 3).astype(np.uint8)
    escape = desired[tags == 3]
    padded = np.pad(tags.ravel(), (0, (-tags.size) % 4))
    # One flat packet in this ledger, with no bus alignment or packet headers.
    packed = (padded[0::4] | (padded[1::4] << 2) | (padded[2::4] << 4) | (padded[3::4] << 6))
    decoded_tags = ((packed[:, None] >> np.asarray([0, 2, 4, 6], dtype=np.uint8))&3).ravel()[:tags.size].reshape(tags.shape)
    assert np.array_equal(decoded_tags, tags)
    restored = unpack_words((previous+np.where(decoded_tags == 3, 0, decoded_tags.astype(np.int64)-1)).astype(np.uint32))
    restored[decoded_tags == 3] = escape
    assert np.array_equal(restored, desired)
    return dict(tag_bytes=int(packed.nbytes), escape_bytes=int(escape.nbytes), escapes=int(escape.size),
                maximum_offset=int(np.max(np.abs(offset))))


def replay(planes, archived, *, trace=False):
    left, right, mean, delta, bound0, bound1, transform_bound = planes
    assert left.dtype == right.dtype == mean.dtype == delta.dtype == np.float32
    before = np.stack((left, right), axis=-2)
    reconstructed = np.stack((mean-delta, mean+delta), axis=-2)
    ordinary = normal(right)-normal(left)
    candidate = normal(reconstructed[..., 1, :])-normal(reconstructed[..., 0, :])
    archive_contrast = normal(archived[..., 1, :])-normal(archived[..., 0, :])
    magnitude = np.abs(mean.astype(np.float64))+np.abs(delta.astype(np.float64))
    lane0, lane1 = (GAMMA*(base+transform_bound)+U*magnitude+TINY for base in (bound0, bound1))
    assert (np.abs(reconstructed[..., 0, :].astype(np.float64)-left) <= lane0).all()
    assert (np.abs(reconstructed[..., 1, :].astype(np.float64)-right) <= lane1).all()
    drift = np.sqrt(energy(candidate-ordinary))
    floor_drift = 0.
    for pos, lane in enumerate((lane0, lane1)):
        radius = np.sqrt(energy(lane))
        norm_floor = np.maximum(0., np.linalg.norm(reconstructed[..., pos, :].astype(np.float64), axis=-1)-radius)
        floor_drift += radius/np.sqrt(norm_floor**2/left.shape[-1]+EPSILON)
    assert (drift <= floor_drift+1e-12).all()
    seams = bit_equal(reconstructed, before)
    source = bit_equal(before, archived)
    stats = dict(pairs=int(drift.size), lanes=int(seams.size),
                 inverse_equal_lanes=int(source.sum()), inverse_equal_pairs=int(source.all(axis=(-1, -2)).sum()),
                 reconstruct_equal_lanes=int(seams.sum()), reconstruct_equal_pairs=int(seams.all(axis=(-1, -2)).sum()),
                 maximum_archive_visible_drift=float(np.max(np.sqrt(energy(archive_contrast-ordinary)))),
                 maximum_fused_visible_drift=float(np.max(drift)), maximum_visible_drift_cap=float(np.max(floor_drift)))
    budget = np.linalg.norm(ordinary, axis=-1)
    fused_budget = np.linalg.norm(candidate, axis=-1)
    archive_budget = np.linalg.norm(archive_contrast, axis=-1)
    data = {}
    certified_trace = {}
    for name in FORMATS:
        qm, qd = encode_rows(mean, name), encode_rows(delta, name)
        next_contrast = normal(qm+qd)-normal(qm-qd)
        converted = np.sqrt(energy(next_contrast-ordinary))
        relative_to_ideal = np.sqrt(energy(next_contrast-candidate))
        compare_archive = np.sqrt(energy(next_contrast-archive_contrast))
        # Materialized spatial pair with the preceding replay's binary64
        # half-sum/half-difference before encoding.
        x0, x1 = archived[..., 0, :].astype(np.float64), archived[..., 1, :].astype(np.float64)
        a = encode_rows((x0+x1)/2, name)
        d = encode_rows((x1-x0)/2, name)
        archived_producer = np.sqrt(energy(normal(a+d)-normal(a-d)-archive_contrast))
        entries = {}
        for divisor in DIVISORS:
            certified = (relative_to_ideal+floor_drift)*divisor <= fused_budget-floor_drift
            actual = converted*divisor <= budget
            against_archive = compare_archive*divisor <= archive_budget
            materialized = archived_producer*divisor <= archive_budget
            assert (converted[certified]*divisor <= budget[certified]+1e-12).all()
            entries[str(divisor)] = dict(certified=int(certified.sum()), modeled_actual=int(actual.sum()),
                                        against_archive=int(against_archive.sum()), materialized=int(materialized.sum()),
                                        archive_changed=int(np.count_nonzero(materialized != against_archive)))
            if trace and (name, divisor) in (("INT6", 16), ("INT8", 64)):
                certified_trace[f"{name}/{divisor}"] = certified.tolist()
        data[name] = entries
    if trace:
        order0 = ordered_words(before.view(np.uint32)).astype(np.int64)
        order1 = ordered_words(reconstructed.view(np.uint32)).astype(np.int64)
        escape_mask = np.abs(order0-order1) > 1
        stats["pair_trace"] = dict(escapes=np.sum(escape_mask, axis=(-1, -2)).tolist(), certified=certified_trace)
        if trace == "panels":
            stats["pair_trace"]["panel_escapes"] = [escape_mask[..., start:start+128].sum(axis=(-1, -2)).tolist()
                                                     for start in range(0, left.shape[-1], 128)]
    return stats | {"formats": data, "fallback_codec": correction_codec(before, reconstructed)}


def controls():
    # Exact small values isolate the algebra from finite accumulation.
    count = 0
    for row in product((-2., -1., 0., 1., 2.), repeat=4):
        out = horizontal(*(np.asarray([x], dtype=np.float32) for x in row), np.zeros(1, dtype=np.float32))
        left, right, mean, delta = out[:4]
        assert (mean-delta == left).all() and (mean+delta == right).all()
        count += 1
    # The same operation order must be restored on a rejected lane. A rounded
    # change of coordinates cannot promise the original wide word.
    def collision_row(row):
        return horizontal(*(np.asarray([x], dtype=np.float32) for x in row), np.zeros(1, dtype=np.float32))

    first = collision_row((2**24, 1., -1., 0.))
    second = collision_row((2**24, 2., -2., 2.))
    assert bit_equal(first[2], second[2]).all() and bit_equal(first[3], second[3]).all()
    assert not bit_equal(first[0], second[0]).all()
    # Signed zero, ordinary neighbours, infinities and wide escapes are bits.
    signed = np.asarray([0, 0x80000000, 0x3f800000, 0x7f800000, 0xbf800000], dtype=np.uint32).view(np.float32)
    near = np.asarray([0x80000000, 0, 0x3f800001, 0xff800000, 0xbf7fffff], dtype=np.uint32).view(np.float32)
    codec = correction_codec(signed, near)
    assert codec["tag_bytes"] == 2 and codec["escapes"] == 1
    key = np.arange(2*8*3).reshape(2, 8*3, 1)
    placed = sites(key, 3)
    for r, t, y, tile_x in product(range(3), range(2), range(4), range(2)):
        row = (2*(y//2)+tile_x)*6+t*3+r
        assert placed[r, t*8+y*2+tile_x, 0] == key[y % 2, row, 0]
        count += 1
    for a, b in product(range(-127, 128), repeat=2):
        mean, delta = (a+b)//2, (b-a)//2
        assert -127 <= mean <= 127 and -127 <= delta <= 127
        assert mean-delta == a and mean+delta+((a+b)&1) == b
        count += 1
    return count+2


def study(*, trace=False):
    packed = (ARCHIVE / CAPTURE / "report.json.gz").read_bytes()
    index = json.loads((ARCHIVE / "index.json").read_bytes())
    identity, = [r for r in index["files"] if r["archive"] == f"{CAPTURE}/report.json.gz"]
    assert sha256(packed).hexdigest() == identity["archive_sha256"]
    report = json.loads(gzip.decompress(packed))
    identities, provenance = norm_sources(report)
    manifest = json.loads((NATIVE / "evidence.json").read_bytes())
    native_ids = {row["archive"]: row["sha256"] for row in manifest["files"]}
    records = []
    for operator in report["operators"]:
        if not operator["layer"].endswith(".conv1.conv"):
            continue
        number, regions = operator["operator"], operator["samples"]
        native_path = f"{NATIVE_CAPTURE}/call{number:03d}.npz"
        assert native_ids[native_path] == operator["native_arrays_sha256"]
        with load_bound(NATIVE, native_path, native_ids) as source:
            bias = source["bias"]
        outputs = f"{CAPTURE}/operator{number:03d}-outputs.npz"
        details = {}
        with load_bound(ARCHIVE, outputs, identities) as stored:
            for mode, build in (("direct-im2col", im2col), ("spatial-f2", winograd)):
                params, = [item for item in operator["schemes"] if item["scheme"] == mode]
                path = f"{CAPTURE}/{params['arrays']}"
                assert identities[path] == params["arrays_sha256"]
                with load_bound(ARCHIVE, path, identities) as operands:
                    if mode == "spatial-f2":
                        assert np.array_equal(operands["inverse_axis"], [[1, 1, 1, 0], [0, 1, -1, -1]])
                    planes = build(operands["plane_products"], bias, regions)
                    archived = stored[mode+"__output"].transpose(0, 2, 3, 4, 1).reshape(regions, 16, 2, len(bias))
                    details[mode] = replay(planes, archived, trace=trace)
                    if mode == "direct-im2col":
                        assert details[mode]["lanes"] == details[mode]["inverse_equal_lanes"]
                        details[mode]["source_blocks"] = masked_width(operands["codes"], operands["scales"], regions)
                    else:
                        assert details[mode]["maximum_archive_visible_drift"] < 1e-3
        records.append(dict(operator=number, regions=regions, channels=len(bias), modes=details))
    assert len(records) == 20 and sum(row["regions"] for row in records) == 105
    return dict(records=records, provenance=provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(Path.cwd()/"results")
    result = study() | {"controls": controls()}
    packed = gzip.compress(json.dumps(result, sort_keys=True, allow_nan=False).encode(), mtime=0)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"report.json.gz").write_bytes(packed)
    print(f"Checked {result['controls']} controls and {len(result['records'])} paired producer records.")


if __name__ == "__main__":
    main()
