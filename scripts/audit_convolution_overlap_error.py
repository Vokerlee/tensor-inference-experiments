"""Measure the part of rounded convolution operands with no common spatial source."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from learned_wan_receiver_admission import PROTOCOL, SOURCE_UNIT, files, wan_sources, wan_weights
from paired_convolution_lowering import INPUT, KERNEL_X2, OUTPUT


DIRECT = np.arange(4)[:, None] + np.arange(3)
TILES = np.array(((0, 1, 2, 3), (2, 3, 4, 5)))
TRANSFORM = np.asarray(INPUT, dtype=float)
INVERSE = np.linalg.inv(TRANSFORM)
FILTER = np.asarray(KERNEL_X2, dtype=float) / 2
RETURN = np.asarray(OUTPUT, dtype=float)
CONTRAST = np.array((-0.5, 0.5, -0.5, 0.5))
BITS = (4, 6, 8)


def quantize(rows, bits):
    cap = (1 << (bits - 1)) - 1
    peak = np.max(np.abs(rows), axis=-1, keepdims=True)
    _, exponent = np.frexp(peak / (cap + 0.5))
    step = np.ldexp(1.0, exponent)
    codes = np.rint(rows / step)
    assert np.max(np.abs(codes)) <= cap
    return codes * step


def project(occurrences, coordinates, valid):
    """Average repeated source coordinates, forcing fixed padding to zero."""
    flat = occurrences.reshape((coordinates.size,) + occurrences.shape[2:])
    totals = np.zeros((len(valid),) + flat.shape[1:], dtype=occurrences.dtype)
    np.add.at(totals, coordinates.ravel(), flat)
    counts = np.bincount(coordinates.ravel(), minlength=len(valid))
    expanded_counts = counts.reshape((len(valid),) + (1,) * (totals.ndim - 1))
    mean = totals / expanded_counts
    mean[~valid] = 0
    return mean, occurrences - mean[coordinates]


def direct_output(operands, weights):
    return np.einsum("tdkc,dknc->tn", operands, weights, optimize=True)


def forward(tiles, transform):
    return np.einsum("ij,bjkc->bikc", transform, tiles, optimize=True)


def winograd_output(planes, weights):
    products = np.einsum("bpkc,pknc->bpn", planes, weights, optimize=True)
    return np.einsum("jp,bpn->bjn", RETURN, products, optimize=True).reshape(4, -1)


def winograd_spatial_output(tiles, weights):
    windows = tiles[:, np.arange(2)[:, None] + np.arange(3)]
    return direct_output(windows.reshape((4, 3) + tiles.shape[2:]), weights)


def normed(output):
    return output / np.sqrt(np.mean(output**2, axis=-1, keepdims=True) + 1e-8)


def linear_readout(weights, route):
    """Adjoint rows of the fixed temporal contrast in spatial operand coordinates."""
    if route == "im2col":
        return CONTRAST[:, None, None, None, None] * weights[None]
    coeff = np.zeros((2, 4) + weights.shape[1:])
    for position in range(2):
        contrast = CONTRAST.reshape(2, 2)[:, position]
        coeff[:, position:position + 3] += contrast[:, None, None, None, None] * weights[None]
    return coeff


def unrestricted_singular_value(coefficients):
    mapping = coefficients.transpose(3, 0, 1, 2, 4).reshape(coefficients.shape[3], -1)
    return float(np.sqrt(max(np.linalg.eigvalsh(mapping @ mapping.T)[-1], 0)))


def metrics(candidate, target, normalized):
    delta = normed(candidate) - normalized
    return dict(
        spatial_relative=float(np.linalg.norm(candidate - target) / np.linalg.norm(target)),
        rms_relative=float(np.linalg.norm(delta) / np.linalg.norm(normalized)),
        contrast_rms_relative=float(
            np.linalg.norm(CONTRAST @ delta) / np.linalg.norm(CONTRAST @ normalized)
        ),
    )


def projected_measurements(base, raw, target, weights, route, valid, caps, readout, operator):
    coordinates = DIRECT if route == "im2col" else TILES
    residual = base - raw[coordinates]
    shared, disagreement = project(residual, coordinates, valid)
    shared_repeated = shared[coordinates]
    shared_output = direct_output(shared[DIRECT], weights)
    fixed = np.where(valid[coordinates][..., None], 0, disagreement)
    overlap = disagreement - fixed
    fixed_output = operator(fixed, weights)
    overlap_output = operator(overlap, weights)
    extra = fixed_output + overlap_output
    full = operator(base, weights)
    np.testing.assert_allclose(full, target + shared_output + extra, rtol=2e-10, atol=2e-10)
    norm = np.linalg.norm
    domain_energy = np.sum(residual**2)
    disagreement_energy = np.sum(disagreement**2)
    fixed_energy = np.sum(fixed**2)
    overlap_energy = np.sum(overlap**2)
    np.testing.assert_allclose(disagreement_energy, fixed_energy + overlap_energy, atol=1e-20)
    np.testing.assert_allclose(domain_energy, np.sum(shared_repeated**2) + disagreement_energy,
                               rtol=2e-10, atol=1e-20)
    linear = CONTRAST @ extra
    measured = np.einsum("bsknc,bskc->n", readout, disagreement, optimize=True)
    np.testing.assert_allclose(linear, measured, rtol=2e-10, atol=2e-10)
    upper = np.sqrt(disagreement_energy) * caps["joint"]
    split_upper = np.sqrt(fixed_energy)*caps["padding"] + np.sqrt(overlap_energy)*caps["overlap"]
    assert norm(linear) <= min(upper, split_upper) * (1 + 1e-10) + 1e-12
    value = normed(target)
    projected = metrics(target + shared_output, target, value)
    fixed_only = metrics(full - fixed_output, target, value)
    overlap_only = metrics(full - overlap_output, target, value)
    return dict(
        domain_energy=float(domain_energy),
        disagreement_energy=float(disagreement_energy),
        padding_energy=float(fixed_energy),
        overlap_energy=float(overlap_energy),
        effect=float(norm(extra)),
        contrast_effect=float(norm(linear)),
        contrast_upper=float(upper),
        contrast_split_upper=float(split_upper),
        contrast_cross_term=float(2 * ((CONTRAST @ fixed_output) @ (CONTRAST @ overlap_output))),
        without_padding_error=fixed_only,
        without_overlap_error=overlap_only,
        **metrics(full, target, value),
        **{f"projected_{name}": val for name, val in projected.items()},
    )


def fixed_padding(call, location):
    _, _, time, height, width = call["output_shape"]
    assert call["padded_shape"][2:] == [time + 2, height + 2, width + 2]
    cache = call["cache_shape"]
    left = 2 - (0 if cache is None else cache[2])
    assert 0 <= left <= 2 and time == 4
    top, column = divmod(location % (height * width), width)
    y = top + np.repeat(np.arange(3), 3)
    x = column + np.tile(np.arange(3), 3)
    spatial = (1 <= y) & (y <= height) & (1 <= x) & (x <= width)
    return (np.arange(6)[:, None] >= left) & spatial


def get_weights(blob, outputs):
    integers, unit = wan_weights(blob, outputs)
    weights = np.ldexp(np.asarray(integers, dtype=float), unit - SOURCE_UNIT)
    return weights.reshape(3, 9, outputs, 256)


def compare(raw, valid, weights):
    assert not np.any(raw[~valid])
    target = direct_output(raw[DIRECT], weights)
    w_win = np.einsum("pd,dknc->pknc", FILTER, weights, optimize=True)
    planes = forward(raw[TILES], TRANSFORM)
    np.testing.assert_allclose(winograd_output(planes, w_win), target, rtol=2e-10, atol=2e-10)
    results = {}
    for route, coordinates, operand, operator in (
        ("im2col", DIRECT, raw[DIRECT], direct_output),
        ("winograd", TILES, planes, winograd_spatial_output),
    ):
        readout = linear_readout(weights, route)
        # Repeated raw occurrences have equal coefficients in the projection.
        # The remaining adjoint rows see only disagreement, including padding.
        _, orthogonal_readout = project(readout, coordinates, valid)
        mask = valid[coordinates][..., None, None]
        caps = dict(
            joint=unrestricted_singular_value(orthogonal_readout),
            padding=unrestricted_singular_value(np.where(mask, 0, orthogonal_readout)),
            overlap=unrestricted_singular_value(np.where(mask, orthogonal_readout, 0)),
        )
        profiles = {}
        for width in BITS:
            common = quantize(raw, width)
            portable = direct_output(common[DIRECT], weights)
            np.testing.assert_allclose(
                winograd_output(forward(common[TILES], TRANSFORM), w_win),
                portable, rtol=2e-10, atol=2e-10
            )
            rounded = quantize(operand, width)
            base = rounded if route == "im2col" else forward(rounded, INVERSE)
            if route == "winograd":
                np.testing.assert_allclose(
                    operator(base, weights), winograd_output(rounded, w_win), rtol=2e-10, atol=2e-10
                )
            profile = projected_measurements(base, raw, target, weights, route, valid, caps,
                                             orthogonal_readout, operator)
            profile["common_source_rms_relative"] = float(
                np.linalg.norm(normed(portable) - normed(target)) / np.linalg.norm(normed(target))
            )
            profiles[str(width)] = profile
        results[route] = dict(cap=caps["joint"], component_caps=caps, profiles=profiles)
    return results


def controls():
    raw = np.array((0, 3/8, 3/8, 0, 0, 0), dtype=float).reshape(6, 1, 1)
    rounded = np.rint(forward(raw[TILES], TRANSFORM))
    base = forward(rounded, INVERSE)
    np.testing.assert_array_equal(base[:, :, 0, 0], [[0.5]*4, [0.]*4])
    valid = np.ones((6, 1), dtype=bool)
    common, dissent = project(base, TILES, valid)
    np.testing.assert_array_equal(common[:, 0, 0], [0.5, 0.5, 0.25, 0.25, 0., 0.])
    np.testing.assert_array_equal(project(dissent, TILES, valid)[0], np.zeros_like(common))
    valid[3] = False
    assert project(base, TILES, valid)[0][3, 0, 0] == 0
    # Reconciliation can worsen the output: two errors cancel before projection.
    coordinate = np.array(((0, 1), (0, 1)))
    errors = np.array(((1., -1.), (3., -1.))).reshape(2, 2, 1)
    same, _ = project(errors, coordinate, np.ones(2, dtype=bool))
    assert np.sum(errors[0]) == 0 and np.sum(same) == 1
    # A balanced readout sees the worst-case direction in the disagreement space.
    pullback = np.array(((1., 0.), (-1., 0.))).reshape(2, 2, 1)
    _, orthogonal = project(pullback, coordinate, np.ones(2, dtype=bool))
    np.testing.assert_array_equal(pullback, orthogonal)
    np.testing.assert_allclose(np.sum(dissent**2) + np.sum(common[TILES]**2), np.sum(base**2))
    # Pooling a fixed total energy is looser when one component is absent.
    joint = unrestricted_singular_value(np.array([1., 1.]).reshape(1, 1, 2, 1, 1))
    np.testing.assert_allclose(joint, np.sqrt(2))
    left = unrestricted_singular_value(np.array([1., 0.]).reshape(1, 1, 2, 1, 1))
    np.testing.assert_allclose(left, 1.)
    return 9


def study():
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    frozen = files(spec)
    capture_bytes = gzip.decompress(frozen[spec["capture"] + "/report.json.gz"])
    capture = json.loads(capture_bytes)["calls"]
    weight_manifest = json.loads(gzip.decompress(frozen[spec["weights"] + "/report.json.gz"]))
    assert weight_manifest["capture_sha256"] == sha256(capture_bytes).hexdigest()
    result = []
    banks = {}
    for layer, call_number in spec["pairs"]:
        call = capture[call_number]
        weight_record = weight_manifest["layers"][layer]
        assert call["layer"] == weight_record["layer"]
        if layer not in banks:
            weight_bytes = frozen[spec["weights"] + "/" + weight_record["file"]]
            assert sha256(weight_bytes).hexdigest() == weight_record["sha256"]
            banks[layer] = get_weights(weight_bytes, spec["outputs"])
        weights = banks[layer]
        arrays = frozen[spec["capture"] + "/" + call["arrays"]]
        assert sha256(arrays).hexdigest() == call["arrays_sha256"]
        regions = tuple(wan_sources(arrays, spec["positions"]))
        count = len(spec["positions"])
        first, second = regions[:count], regions[count:]
        for (pair_a, pos, a), (pair_b, pos_b, b) in zip(first, second, strict=True):
            assert (pair_a, pair_b) == (0, 1) and pos == pos_b and a[2:] == b[:2]
            raw = np.ldexp(np.asarray(a + b[2:], dtype=float), SOURCE_UNIT)
            valid = fixed_padding(call, pos)
            result.append(dict(call=call_number, layer=layer, position=pos,
                               fixed_padding=int(np.count_nonzero(~valid)),
                               routes=compare(raw, valid, weights)))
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
