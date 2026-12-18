"""Audit plane-native error support and equal-code convolution witnesses."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_convolution_overlap_error import (
    BITS, CONTRAST, DIRECT, FILTER, INVERSE, TILES, TRANSFORM, direct_output,
    fixed_padding, forward, get_weights, linear_readout, normed, project,
    quantize, unrestricted_singular_value, winograd_output,
)
from learned_wan_receiver_admission import PROTOCOL, SOURCE_UNIT, files, wan_sources


def step_for(planes, bits):
    cap = (1 << (bits - 1)) - 1
    _, exponent = np.frexp(np.max(np.abs(planes), axis=-1, keepdims=True) / (cap + 0.5))
    return np.ldexp(1.0, exponent)


def signed_mass(residual):
    positive = np.maximum(residual, 0).sum(axis=-1)
    negative = np.maximum(-residual, 0).sum(axis=-1)
    return positive, negative


def mass_support(order, positive, negative, radius):
    """Maximize a row with one upper magnitude and known signed masses."""
    count = order.shape[-1]
    # At magnitude radius per lane, assign the most favorable lanes first.
    indices = np.arange(count)
    up = np.clip(positive[..., None] - indices*radius[..., None], 0, radius[..., None])
    down = np.clip(negative[..., None] - indices*radius[..., None], 0, radius[..., None])
    np.testing.assert_allclose(up.sum(axis=-1), positive, atol=1e-14)
    np.testing.assert_allclose(down.sum(axis=-1), negative, atol=1e-14)
    assert not np.any((up > 0) & (down[..., ::-1] > 0))
    return np.einsum("bpknc,bpkc->n", order[..., ::-1], up, optimize=True) - np.einsum(
        "bpknc,bpkc->n", order, down, optimize=True
    )


def receiver_bounds(native, ordered, spatial, energy_gain, residual, step):
    effect = np.einsum("bpknc,bpkc->n", native, residual, optimize=True)
    truth = float(np.linalg.norm(effect))
    radius = step[..., 0] / 2
    assert np.all(np.abs(residual) <= step/2)
    positive, negative = signed_mass(residual)
    high = mass_support(ordered, positive, negative, radius)
    low = -mass_support(-ordered[..., ::-1], positive, negative, radius)
    np.testing.assert_allclose(np.clip(effect, low, high), effect, atol=1e-11)
    assert np.all(low <= high + 1e-11)
    group_box = np.linalg.norm(np.maximum(np.abs(low), np.abs(high)))
    full_box = np.linalg.norm(np.einsum("bpknc,bpk->n", np.abs(native), radius, optimize=True))
    assert truth <= group_box + 1e-11 <= full_box + 2e-11
    spectral = np.linalg.norm(spatial) * energy_gain
    assert truth <= spectral + 1e-11
    center = (high + low)/2
    return dict(observed=truth, spectral=float(spectral), box=float(full_box),
                signed_mass=float(group_box), centered_radius=float(np.linalg.norm((high-low)/2)),
                centered_point=float(np.linalg.norm(center)), observed_channels=effect.tolist())


def code_classes(quantized):
    by_channel = quantized.transpose(2, 3, 0, 1)
    for tap, codes in enumerate(by_channel):
        groups = {}
        for lane, code in enumerate(codes):
            groups.setdefault(tuple(float(v) for v in code.flat), []).append(lane)
        yield tap, groups.values()


def finite_witnesses(raw, native, full, weights, quantized, residual, step, bits, channel):
    """Swap disjoint equal-code lanes across the whole physical source stencil."""
    lanes = raw.shape[-1]
    identity = np.broadcast_to(np.arange(lanes), (raw.shape[1], lanes))
    plus, minus = identity.copy(), identity.copy()
    distinct_pairs, pairs = 0, 0
    values = residual.transpose(2, 3, 0, 1)
    receiver = full[..., channel, :].transpose(2, 3, 0, 1)
    expected = [0., 0.]
    for tap, groups in code_classes(quantized):
        for group in groups:
            # Adjacent index pairs are fixed by the code classes alone.
            for left, right in zip(group[::2], group[1::2]):
                if np.array_equal(values[tap, left], values[tap, right]):
                    pairs += 1
                    continue
                pairs += 1
                distinct_pairs += 1
                delta = np.sum((receiver[tap, left] - receiver[tap, right])
                               * (values[tap, right] - values[tap, left]))
                if delta > 0:
                    plus[tap, left], plus[tap, right] = right, left
                    expected[0] += delta
                elif delta < 0:
                    minus[tap, left], minus[tap, right] = right, left
                    expected[1] += delta
    effect = np.einsum("bpknc,bpkc->n", native, residual, optimize=True)
    full_error = np.einsum("bpknc,bpkc->n", full, residual, optimize=True)
    baseline = full_error[channel]
    tiled_w8 = np.einsum("pd,dknc->pknc", FILTER, weights, optimize=True)
    candidate = normed(winograd_output(quantized, tiled_w8))
    def relative(source):
        reference = normed(direct_output(source[DIRECT], weights))
        return float(np.linalg.norm(CONTRAST @ (candidate-reference))
                     / np.linalg.norm(CONTRAST @ reference))
    options = []
    for permutation, delta in zip((plus, minus), expected, strict=True):
        modified = np.take_along_axis(raw, permutation[None], axis=-1)
        transformed = forward(modified[TILES], TRANSFORM)
        np.testing.assert_array_equal(step_for(transformed, bits), step)
        np.testing.assert_array_equal(quantize(transformed, bits), quantized)
        new_residual = quantized-transformed
        # The complete unordered residual vectors and observed moments stay fixed.
        np.testing.assert_array_equal(
            new_residual, np.take_along_axis(residual, permutation[None, None], axis=-1)
        )
        np.testing.assert_allclose(signed_mass(new_residual), signed_mass(residual), atol=1e-13)
        new_effect = np.einsum("bpknc,bpkc->n", native, new_residual, optimize=True)
        np.testing.assert_allclose(new_effect, effect, rtol=2e-10, atol=1e-12)
        new_full = np.einsum("bpknc,bpkc->n", full, new_residual, optimize=True)
        np.testing.assert_allclose(new_full[channel], baseline+delta, rtol=2e-10, atol=1e-12)
        options.append(dict(full_error=float(new_full[channel]), full_norm=float(np.linalg.norm(new_full)),
                            mismatch_norm=float(np.linalg.norm(new_effect)),
                            contrast_relative=relative(modified),
                            swaps=int(np.count_nonzero(permutation != identity)//2)))
    return dict(channel=channel, pairs=pairs, distinct_pairs=distinct_pairs, full_error=float(baseline),
                mismatch=float(effect[channel]), contrast_relative=relative(raw), options=options)


# Twice each overlap discrepancy. Terms are (tile, plane, coefficient).
CHECKS = (
    ((0, 1, 1), (0, 2, 1), (1, 0, -2), (1, 1, -1), (1, 2, -1)),
    ((0, 1, 1), (0, 2, -1), (0, 3, -2), (1, 1, -1), (1, 2, 1)),
)


def integer_overlap_checks(quantized, step, bits):
    """Check two shared spatial samples using only the ordered plane codes."""
    integers = np.rint(quantized / step).astype(np.int64)
    exponents = np.frexp(step[..., 0])[1]-1
    decoded = forward(quantized, INVERSE)
    difference = 2 * (decoded[0, 2:] - decoded[1, :2])
    profiles = []
    for terms, reference in zip(CHECKS, difference, strict=True):
        packets = np.stack([integers[tile, plane] for tile, plane, _ in terms])
        powers = np.stack([exponents[tile, plane] for tile, plane, _ in terms])
        active = np.any(packets != 0, axis=-1)
        smallest = np.min(np.where(active, powers, np.iinfo(powers.dtype).max), axis=0)
        smallest = np.where(np.any(active, axis=0), smallest, 0)
        displacement = np.where(active, powers-smallest, 0)
        assert np.all((0 <= displacement) & (displacement <= 48))
        coefficients = np.asarray([factor for _, _, factor in terms], dtype=np.int64)
        total = np.sum(coefficients[:, None, None] * (packets << displacement[..., None]), axis=0)
        np.testing.assert_allclose(np.ldexp(total.astype(float), smallest[:, None]),
                                   reference, rtol=2e-10, atol=1e-12)
        peak_bound = ((1 << (bits-1))-1) * np.sum(
            (np.abs(coefficients[:, None]) * active) << displacement, axis=0
        )
        assert np.all(np.abs(total) <= peak_bound[:, None])
        profiles.append(dict(nonzero=int(np.count_nonzero(total)), lanes=total.size,
                             nonzero_packets=int(np.count_nonzero(np.any(total != 0, axis=-1))),
                             packets=len(total), exponent_span=int(displacement.max()),
                             signed_bits=max(int(value).bit_length()+1 for value in peak_bound)))
    return profiles


def compare(raw, valid, weights):
    occurrence = linear_readout(weights, "winograd")
    _, centered = project(occurrence, TILES, valid)
    native = np.einsum("bsknc,sp->bpknc", centered, INVERSE, optimize=True)
    full = np.einsum("bsknc,sp->bpknc", occurrence, INVERSE, optimize=True)
    ordered = np.sort(native, axis=-1)
    spatial_gain = unrestricted_singular_value(centered)
    source = forward(raw[TILES], TRANSFORM)
    result = {}
    for bits in BITS:
        step = step_for(source, bits)
        quantized = quantize(source, bits)
        residual = quantized-source
        _, spatial = project(forward(residual, INVERSE), TILES, valid)
        _, code_mismatch = project(forward(quantized, INVERSE), TILES, valid)
        np.testing.assert_allclose(spatial, code_mismatch, rtol=2e-10, atol=1e-12)
        figures = receiver_bounds(native, ordered, spatial, spatial_gain, residual, step)
        ground = np.einsum("bsknc,bskc->n", occurrence, code_mismatch, optimize=True)
        np.testing.assert_allclose(figures.pop("observed_channels"), ground, rtol=2e-10, atol=1e-12)
        full_error = np.einsum("bpknc,bpkc->n", full, residual, optimize=True)
        channel = int(np.argmax(np.abs(full_error)))
        witness = finite_witnesses(raw, native, full, weights, quantized, residual, step, bits, channel)
        result[str(bits)] = dict(bounds=figures, witness=witness,
                                 integer_overlap=integer_overlap_checks(quantized, step, bits))
    return result


def controls():
    tested = 0
    from itertools import product
    rows = np.array(((-4., 1., 2., 3.), (-3., -2., 1., 5.))).reshape(1, 1, 1, 2, 4)
    for radius in (1, 2):
        mesh = np.array(tuple(product(range(-radius, radius+1), repeat=4)))
        pos, neg = signed_mass(mesh)
        totals = tuple(sorted(set(zip(pos, neg))))
        for positive, negative in totals:
            feasible = mesh[(pos == positive) & (neg == negative)]
            seen = np.max(feasible @ rows.reshape(2, 4).T, axis=0)
            p, n, cap = (np.full((1, 1, 1), value, dtype=float)
                         for value in (positive, negative, radius))
            np.testing.assert_array_equal(mass_support(rows, p, n, cap), seen)
            tested += 1
    grid = np.arange(6).reshape(6, 1, 1)
    first, second = grid[TILES].astype(float), np.zeros((2, 4, 1, 1))
    first[0, 2, 0, 0] += 1
    _, mismatch = project(first, TILES, np.ones((6, 1), dtype=bool))
    _, perturbed = project(first + (grid+2)[TILES], TILES, np.ones((6, 1), dtype=bool))
    np.testing.assert_array_equal(mismatch, perturbed)
    assert not np.array_equal(first + second, first + (grid+2)[TILES])
    known = np.zeros((2, 4, 1, 1))
    known[0, 1, 0, 0] = 2
    step = np.ones_like(known)
    checks = integer_overlap_checks(known, step, 4)
    assert [row["nonzero"] for row in checks] == [1, 1]
    still = step.copy()
    still[1, 0, 0, 0] = 2
    assert integer_overlap_checks(known, still, 4) == checks
    return tested + 4


def study():
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    frozen = files(spec)
    capture_bytes = gzip.decompress(frozen[spec["capture"] + "/report.json.gz"])
    capture = json.loads(capture_bytes)["calls"]
    bank = json.loads(gzip.decompress(frozen[spec["weights"] + "/report.json.gz"]))
    assert bank["capture_sha256"] == sha256(capture_bytes).hexdigest()
    result = []
    cached = {}
    for layer, call_number in spec["pairs"]:
        call = capture[call_number]
        weight_record = bank["layers"][layer]
        assert call["layer"] == weight_record["layer"]
        if layer not in cached:
            data = frozen[spec["weights"] + "/" + weight_record["file"]]
            assert sha256(data).hexdigest() == weight_record["sha256"]
            cached[layer] = get_weights(data, spec["outputs"])
        weights = cached[layer]
        arrays = frozen[spec["capture"] + "/" + call["arrays"]]
        assert sha256(arrays).hexdigest() == call["arrays_sha256"]
        first, second = {}, {}
        for pair, location, frames in wan_sources(arrays, spec["positions"]):
            (first if pair == 0 else second)[location] = frames
        assert first.keys() == second.keys()
        for location, frame in first.items():
            sequel = second[location]
            assert frame[2:] == sequel[:2]
            raw = np.ldexp(np.asarray(frame+sequel[2:], dtype=float), SOURCE_UNIT)
            valid = fixed_padding(call, location)
            assert not np.any(raw[~valid])
            result.append(dict(call=call_number, layer=layer, position=location,
                               widths=compare(raw, valid, weights)))
    assert len(result) == 12
    return dict(protocol=sha256(protocol).hexdigest(), controls=controls(), records=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = study()
    args.output.mkdir(parents=True, exist_ok=True)
    data = json.dumps(result, indent=2, allow_nan=False).encode() + b"\n"
    (args.output / "report.json.gz").write_bytes(gzip.compress(data, mtime=0))
    print("verified controls", result["controls"], "matched adjacent-tile regions", len(result["records"]))


if __name__ == "__main__":
    main()
