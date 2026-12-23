"""Replay the two temporal projections on archived LTX SiLU activations."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from audit_ltx_capture import reference_check
from ltx_native_silu_order import CAPTURE, checkpoint_slices
from ltx_silu_conv_precision_transfer import (
    OUTPUT_START, assemble, capture, tiles_from_field, windows,
)
from temporal_projection_service import compare


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-20-ltx-silu-conv-precision-transfer/result.json"
WIDTH = 128
CHANNELS = 1024


def steps(maximum):
    """Minimum dyadic step containing the nonzero magnitude at code 126."""
    safe = np.where(maximum > 0, maximum, 126.0)
    return np.exp2(np.ceil(np.log2(safe / 126.0)))


def codes(x, step):
    return np.rint(x / step[:, None]).astype(np.int32)


def project(x, weight):
    # Every product and partial sum is integral and smaller than 2**53.
    return (x.astype(np.float64) @ weight.astype(np.float64)).astype(np.int64)


def panels(x, weight):
    return np.stack([
        project(x[:, start:start + WIDTH], weight[start:start + WIDTH])
        for start in range(0, weight.shape[0], WIDTH)
    ])


def verify_prefix(x, kernel, early, final):
    """Verify every panel independently, hence every prefix, including replay."""
    fine = codes(x, early)
    coarse = codes(x, 2 * early)
    delta = 2 * coarse - fine
    assert np.abs(delta).max() <= 1
    target = codes(x, final)
    expected = panels(target, kernel)
    low = panels(coarse, kernel)
    change = panels(delta, kernel)
    high = panels(fine, kernel)
    assert np.array_equal(high, 2 * low - change)
    exact = np.zeros(len(x), bool)
    for candidate, valid in (
        (low, final == 2 * early),
        (high, final == early),
        (2 * low - change, final == early),
    ):
        assert np.array_equal(candidate[:, valid], expected[:, valid])
        exact |= valid
    # Rebuild from source at a third step. Do not repair by rounding a code.
    if (~exact).any():
        rebuilt = panels(codes(x[~exact], final[~exact]), kernel)
        assert np.array_equal(rebuilt, expected[:, ~exact])
    return expected.sum(axis=0)


def spatial_frames(field):
    halo = np.pad(field, ((0, 0), (1, 1), (1, 1), (0, 0)))
    view = np.lib.stride_tricks.sliding_window_view(halo, (3, 3), axis=(1, 2))
    # Spatial point first, then channels within the K128 issue.
    return view.transpose(0, 1, 2, 4, 5, 3).reshape(2, -1, 9 * CHANNELS).astype(np.float64)


def trial(field, weight, bias, native):
    x, y = spatial_frames(field)
    first, last = (np.abs(z).max(axis=1) for z in (x, y))
    early = steps(first)
    final = steps(np.maximum(first, last))
    assert np.all(np.maximum(first, last) <= 126 * final)
    assert np.all((first == 0) | (first > 63 * early))
    scales = np.abs(weight).max(axis=(1, 2, 3, 4)).astype(np.float64) / 127
    scales[scales == 0] = 1.0
    q = np.rint(weight / scales[:, None, None, None, None]).astype(np.int32)
    assert np.abs(q).max() <= 127
    minus, center, plus = q.transpose(2, 3, 4, 1, 0).reshape(3, -1, WIDTH)
    left = verify_prefix(x, minus, early, final)
    middle = verify_prefix(x, center, early, final)
    late = codes(y, final)
    shared = left + project(late, plus)
    answers = np.stack((shared + middle, shared + project(late, center)))

    # Full 3-D pad and flatten in original channel/time/space order.
    explicit = codes(windows(field), np.tile(final, 2))
    assert np.abs(explicit).max() <= 126
    reference = project(explicit, q.reshape(WIDTH, -1).T).reshape(answers.shape)
    np.testing.assert_array_equal(answers, reference)
    physical = answers * final[None, :, None] * scales + bias
    wide = native.reshape(physical.shape).astype(np.float64)
    norm = np.linalg.norm(wide)
    assert norm > 0
    flags = np.where(first == 0, "zero", np.where(
        final == early, "fine", np.where(final == 2 * early, "coarse", "fallback")))
    return {
        "rows": len(x),
        "first_max": first.tolist(),
        "second_max": last.tolist(),
        "early_step": early.tolist(),
        "final_step": final.tolist(),
        "flags": flags.tolist(),
        "counts": {name: int((flags == name).sum()) for name in
                   ("fine", "coarse", "fallback", "zero")},
        "delta_nonzeros": int(np.count_nonzero(2 * codes(x, 2 * early) - codes(x, early))),
        "weight_column_l1_max": [int(np.abs(w).sum(axis=0).max()) for w in (minus, center, plus)],
        "output_values": int(answers.size),
        "maximum_integer_difference": int(np.abs(reference - answers).max()),
        "native_relative_l2": float(np.linalg.norm(physical - wide) / norm),
        "output_sha256": sha256(answers.astype("<i8").tobytes()).hexdigest(),
    }


def replay(resolution, index, weights, bias, parent):
    directory = CAPTURE / f"ltx-bitchecked-native{resolution}-20261202"
    report = json.loads(gzip.decompress((directory / "report.json.gz").read_bytes()))
    assert report["capture_matches_native_bytes"]
    for key in ("revision", "weight_sha256"):
        assert report["checkpoint"][key] == parent["checkpoint"][key]
    meta, data = capture(directory, report, index)
    assert meta["layer"] == parent["calls"][index]["layer"]
    # The recorded convolution input already contains the two repeated edge frames.
    shape = tuple(meta["output_shape"][1:])
    assert tuple(meta["input_shape"][1:]) == (CHANNELS, 4, *shape[2:])
    assert shape == (CHANNELS, 2, resolution // 32, resolution // 32)
    source = assemble(data["patches"][:, :, 1:-1, 1:-1, 1:-1], data["positions"], shape)
    np.testing.assert_array_equal(tiles_from_field(source, data["positions"], meta["tile"]),
                                  data["patches"])
    start = OUTPUT_START[(index - 1) // 2]
    selected = slice(start, start + WIDTH)
    np.testing.assert_array_equal(bias, data["bias"][selected])
    regions = data["native_regions"][:, selected]
    reference_check(meta, dict(patches=data["patches"], weight=weights,
                               bias=bias, native_regions=regions))
    native = assemble(regions, data["positions"], (WIDTH, *shape[1:]))
    result = trial(source, weights, bias, native)
    return dict(result, resolution=resolution, receiver=index, first_output=start,
                capture_sha256=meta["arrays_sha256"], service=compare(result["counts"]))


def run():
    parent = json.loads((CAPTURE / "owned-parent/report.json").read_bytes())
    original = json.loads(PARENT.read_bytes())["checkpoint"]
    load, manifest = checkpoint_slices(parent["checkpoint"], 16 * 1024**2)
    assert manifest["header_sha256"] == original["header_sha256"]
    cases = []
    for block, index in enumerate((1, 3)):
        name = "decoder." + parent["calls"][index]["layer"]
        start = OUTPUT_START[block]
        kernel = load(name + ".weight", (CHANNELS, CHANNELS, 3, 3, 3),
                      rows=WIDTH, first_row=start)
        bias = load(name + ".bias", (CHANNELS,), rows=WIDTH, first_row=start)
        assert manifest["ranges"][-2:] == original["ranges"][-4 + 2 * block:][:2]
        for resolution in (256, 128):
            cases.append(replay(resolution, index, kernel, bias, parent))
    return dict(checkpoint=manifest, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
