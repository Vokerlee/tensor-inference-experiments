"""Check which rounding and source bindings survive saved normalization state."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import round_bf16
from ltx_native_silu_order import (
    CAPTURE, CHANNELS, PROTOCOL as LTX_PROTOCOL, bf16_receiver, load_calls, load_modulation, silu,
)
from sdxl_groupnorm_shared_source import graph_contract
from sdxl_shortcut_retention_frontier import ARCHIVE as SDXL_ARCHIVE, ROOT


CALIBRATION = ROOT / "reports/statistics/2026-12-20-ltx-native-silu-order/result.json"
SEED = 12020


def words(values):
    return np.asarray(values, dtype=np.float32).view(np.uint32)


def compare(values, reference):
    got, want = np.asarray(values, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    assert got.shape == want.shape and np.isfinite(got).all() and np.isfinite(want).all()
    difference = got - want
    changed = words(values) != words(reference)
    difference_norm = np.linalg.norm(difference)
    reference_norm = np.linalg.norm(want)
    if reference_norm == 0:
        assert difference_norm == 0
    return dict(words=int(changed.size), changed=int(changed.sum()),
                rows_changed=int(np.any(changed.reshape(-1, changed.shape[-1]), axis=1).sum()),
                relative=float(difference_norm / reference_norm) if reference_norm else 0.0,
                max_absolute=float(np.max(np.abs(difference))))


def store32(values):
    return np.frombuffer(np.asarray(values, dtype="<f4").tobytes(), dtype="<f4").reshape(values.shape)


def group_stats(x, groups, eps):
    arranged = x.reshape(x.shape[0], groups, -1).astype(np.float64)
    mean = arranged.mean(axis=-1).astype(np.float32)
    offset = arranged - mean[..., None]
    variance = (offset ** 2).mean(axis=-1).astype(np.float32)
    inverse = (1 / np.sqrt((variance + np.float32(eps)).astype(np.float64))).astype(np.float32)
    return np.stack((mean, inverse), axis=-1)


def group_operand(x, stats, gain, bias, mode):
    mean, inv = stats[..., 0], stats[..., 1]
    core = ((x - mean).astype(np.float32) * inv).astype(np.float32)
    if mode == "affine_fma":
        affine = (core.astype(np.float64) * gain + bias).astype(np.float32)
    elif mode == "expand_centering":
        slope = (inv * gain).astype(np.float32)
        intercept = (bias - (mean * slope).astype(np.float32)).astype(np.float32)
        affine = ((x * slope).astype(np.float32) + intercept).astype(np.float32)
    else:
        affine = ((core * gain).astype(np.float32) + bias).astype(np.float32)
    if mode != "omit_norm_bf16":
        affine = round_bf16(affine)
    return round_bf16(silu(affine))


def sdxl():
    import gzip

    raw = SDXL_ARCHIVE.read_bytes()
    contract = graph_contract(json.loads(gzip.decompress(raw)))[0]
    groups = contract["options"]["num_groups"]
    channels = contract["shape"][1]
    width = channels // groups
    assert (channels, groups, width) == (512, 32, 16)
    rng = np.random.default_rng(SEED)
    shape = 4, channels, 8, 8
    location = np.arange(shape[0], dtype=np.float32)[:, None, None, None]
    source = round_bf16(rng.integers(-96, 97, size=shape) / 32 * (1 + location / 2) + location / 4)
    gains = round_bf16(rng.integers(16, 97, size=channels) / 64)
    biases = round_bf16(rng.integers(-64, 65, size=channels) / 32)
    stats = group_stats(source, groups, contract["options"]["eps"])
    mean_per_channel = np.repeat(stats, width, axis=1)
    reference = group_operand(source, mean_per_channel[:, :, None, None, :],
                              gains[None, :, None, None], biases[None, :, None, None], "separate")
    # Duplicate activation coordinates are intentional. Each halo is
    # consumed by multiple output points in a channel-outer traversal.
    sites = np.array([(y, x) for y in range(1, 7) for x in range(1, 7)])
    taps = np.array([(y, x) for y in (-1, 0, 1) for x in (-1, 0, 1)])
    pixels = sites[:, None, :] + taps[None, :, :]
    lane = np.broadcast_to(np.arange(channels)[:, None], (channels, 9)).ravel()
    y = np.tile(pixels[..., 0], (1, channels))
    x = np.tile(pixels[..., 1], (1, channels))
    selected = source[:, lane[None, :], y, x]
    expected = reference[:, lane[None, :], y, x]
    assert selected.shape == (shape[0], len(sites), channels * 9) and selected.shape[-1] % 128 == 0
    weights = rng.integers(-31, 32, size=(channels * 9, 12)).astype(np.float64) / 128
    reference_y = expected.astype(np.float64) @ weights
    cases = {}
    saved = store32(stats)
    variants = dict(saved_fp32=("separate", saved),
                    saved_bf16=("separate", round_bf16(saved)),
                    omit_norm_bf16=("omit_norm_bf16", saved),
                    affine_fma=("affine_fma", saved),
                    expand_centering=("expand_centering", saved),
                    other_tile=("separate", np.roll(saved, shift=1, axis=0)))
    for label, (mode, parameters) in variants.items():
        state = parameters[:, lane // width, :][:, None, :, :]
        actual = group_operand(selected, state, gains[lane], biases[lane], mode)
        out = actual.astype(np.float64) @ weights
        cases[label] = dict(operand=compare(actual, expected),
                            receiver_error=float(np.linalg.norm(out - reference_y) / np.linalg.norm(reference_y)),
                            receiver_bf16=compare(round_bf16(out), round_bf16(reference_y)))
    assert cases["saved_fp32"]["operand"]["changed"] == 0
    assert cases["saved_fp32"]["receiver_bf16"]["changed"] == 0
    assert cases["omit_norm_bf16"]["operand"]["changed"] > 0
    return dict(source_trace_sha256=sha256(raw).hexdigest(), seed=SEED, shape=shape,
                group_count=groups, output_rows=len(sites), contraction=weights.shape, cases=cases)


def reconstruct_ltx(row, inverse, gain, shift, mode):
    normed = row.astype(np.float64) * inverse
    if mode != "omit_rms_bf16":
        normed = round_bf16(normed)
    if mode == "fuse_affine":
        argument = round_bf16(normed.astype(np.float64) * gain + shift)
    else:
        argument = round_bf16(round_bf16(normed * gain) + shift)
    return round_bf16(silu(argument))


def ltx():
    prior_bytes = CALIBRATION.read_bytes()
    prior = json.loads(prior_bytes)
    protocol_bytes = LTX_PROTOCOL.read_bytes()
    assert sha256(protocol_bytes).hexdigest() == prior["protocol"]
    config = json.loads(protocol_bytes)
    parent = json.loads((CAPTURE / "owned-parent/report.json").read_bytes())
    grouped = config["calls"]
    bound = sum(item["bytes"] for item in prior["source"]["ranges"])
    mod, manifest = load_modulation(parent["checkpoint"], [cut["block"] for cut in grouped], bound)
    assert manifest == prior["source"] and bound == 18_894_848
    records = []
    for resolution in (128, 256):
        calls = sorted({i for cut in grouped for i in (*cut["sources"], cut["receiver"])})
        stored, digests = load_calls(resolution, calls)
        assert digests == prior["archives"][str(resolution)]
        for cut in grouped:
            positions, _, after = stored[cut["receiver"]]
            assert all(np.array_equal(positions, stored[i][0]) for i in cut["sources"])
            first, *rest = [stored[i][1] for i in cut["sources"]]
            source = first if not rest else round_bf16(first + rest[0])
            rows = source.reshape(-1, CHANNELS)
            target = after.reshape(-1, CHANNELS)
            gain, shift = mod[cut["block"]]
            inverse = 1 / np.sqrt(np.mean(rows.astype(np.float64)**2, axis=1) + 1e-8)
            # Retain exactly the existing independently validated arithmetic
            # as the native comparison rather than substituting a new norm.
            existing = np.stack([bf16_receiver(row, inv, gain, shift)
                                 for row, inv in zip(rows, inverse, strict=True)])
            for_capture = compare(existing, target)
            previous = next(x for x in prior["results"] if x["resolution"] == resolution and x["cut"] == cut["name"])
            assert int(np.count_nonzero(existing == target)) == sum(row["exact_words"] for row in previous["rows"])
            saved = store32(inverse)[:, None]
            variants = {
                "existing_replay": existing,
                "saved_fp32": reconstruct_ltx(rows, saved, gain, shift, "separate"),
                "saved_bf16": reconstruct_ltx(rows, round_bf16(saved), gain, shift, "separate"),
                "omit_rms_bf16": reconstruct_ltx(rows, saved, gain, shift, "omit_rms_bf16"),
                "fuse_affine": reconstruct_ltx(rows, saved, gain, shift, "fuse_affine"),
                "other_position": reconstruct_ltx(rows, np.roll(saved, shift=1, axis=0), gain, shift, "separate"),
            }
            records.append(dict(resolution=resolution, cut=cut["name"], native_control=for_capture,
                                cases={k: compare(v, target) for k, v in variants.items()}))
    return dict(prior_sha256=sha256(prior_bytes).hexdigest(), source=manifest, slices_bytes=bound, records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=("sdxl", "ltx"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = sdxl() if args.case == "sdxl" else ltx()
    args.output.write_text(json.dumps(dict(status="complete", **evidence), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
