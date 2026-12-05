"""Independent prefix-byte, source-query and backing-read replay.

No producer codec, interval selector or address-map implementation is imported.
Rebuild a point graph from the retained prefix plus saved fetched source words,
and compare its codes/scales/E7 against original-input point quantization.
This verifies artifacts on captured inputs, not every possible interval policy.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]
MODES = ("header", "tail_max", "tail_interval")
B = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.float32)


def point_ids(raw):
    r, _, _, c = raw.shape
    planes = np.stack(
        [
            (B @ raw[:, y : y + 4, x : x + 4].transpose(0, 3, 1, 2) @ B.T)
            .reshape(r, c, 16)
            .transpose(0, 2, 1)
            for y in (0, 2)
            for x in (0, 2)
        ],
        axis=1,
    )
    grouped = np.pad(planes, ((0, 0), (0, 0), (0, 0), (0, (-c) % 256))).reshape(
        r, 4, 16, -1, 256
    )
    maximum = np.max(np.abs(grouped), axis=-1).astype(np.float64)
    fraction, exponent = np.frexp(maximum / 127)
    exponent = np.where(maximum > 0, exponent - (fraction == 0.5), 0).astype(np.int16)
    normalized = np.ldexp(grouped, -exponent[..., None])
    code = np.rint(normalized).astype(np.int8)
    assert np.abs(code.astype(np.int16)).max() <= 127
    fractional = np.rint(
        (code.astype(np.float32) - normalized) * np.float32(128)
    ).astype(np.int16)
    return dict(
        code_identity=array_identity(code),
        exponent_identity=array_identity(exponent),
        fractional_identity=array_identity(fractional),
    )


def source_maps(operator, selected):
    batch, c, height, width = operator["input_shape"]
    rows, columns = (height + 3) // 4, (width + 3) // 4
    shape = (len(selected), 6, 6, c)
    maps = {name: np.full(shape, -1, np.int64) for name in ("nhwc", "nchw")}
    pixels = set()
    for r, index in enumerate(selected):
        b, tile = divmod(int(index), rows * columns)
        y, x = divmod(tile, columns)
        assert 0 <= b < batch
        for dy in range(6):
            for dx in range(6):
                yy, xx = 4 * y - 1 + dy, 4 * x - 1 + dx
                if 0 <= yy < height and 0 <= xx < width:
                    pixel = (b * height + yy) * width + xx
                    pixels.add(pixel)
                    maps["nhwc"][r, dy, dx] = pixel * c + np.arange(c)
                    maps["nchw"][r, dy, dx] = (
                        (b * c + np.arange(c)) * height + yy
                    ) * width + xx
    return maps, len(pixels) * (c // 32)


def check_operator(record, arrays, patches, selected, operator):
    raw = patches.transpose(0, 2, 3, 1).copy()
    words = (
        (raw.view(np.uint32) >> 16)
        .astype(np.uint16)
        .reshape(-1, raw.shape[-1] // 32, 32)
    )
    assert not np.any(raw.view(np.uint32) & 65535)
    magnitude = words & 32767
    maxima = magnitude.max(-1)
    base = np.maximum(maxima.astype(np.int32) - 1023, 0)
    rank = np.maximum(magnitude.astype(np.int32) - base[..., None], 0)
    escaped = (rank == 0) & (words != 0)
    expected = np.where(
        rank > 0, rank | ((words >> 15) << 10), np.where(escaped, 1024, 0)
    )
    payload = arrays["payload"]
    packed_bits = np.unpackbits(payload, axis=-1, bitorder="little").reshape(
        *maxima.shape, 32, 11
    )
    decoded = (packed_bits.astype(np.int32) * (2 ** np.arange(11))).sum(-1)
    np.testing.assert_array_equal(decoded, expected)
    np.testing.assert_array_equal(arrays["maxima"], maxima)
    center_words = np.where(escaped, 0, words).reshape(raw.shape)
    center = (center_words.astype(np.uint32) << 16).view(np.float32)
    tails = np.where(escaped, raw.reshape(words.shape), np.float32(0))
    endpoints = np.stack((tails.min(-1), tails.max(-1)), axis=-1)
    actual_bounds = {
        "header": np.empty((*maxima.shape, 0), np.uint16),
        "tail_max": np.where(escaped, magnitude, 0).max(-1)[..., None],
        "tail_interval": (endpoints.view(np.uint32) >> 16).astype(np.uint16),
    }
    for mode in MODES:
        np.testing.assert_array_equal(
            arrays[mode + "-tail_bounds"], actual_bounds[mode]
        )
    assert record["raw_captured_bf16_bytes"] == raw.size * 2
    assert record["full_lossless_tail_bytes"] == int(escaped.sum()) * 2
    assert record["negative_zero_tail_values"] == int((words[escaped] == 32768).sum())
    assert (
        record["full_lossless_source_bytes"]
        == payload.nbytes
        + maxima.nbytes
        + 4 * (maxima.size + 1)
        + int(escaped.sum()) * 2
    )
    original_ids = point_ids(raw)
    maps, cell_count = source_maps(operator, selected)
    checked, cache = 0, {}
    expected_cases = {
        (mode, fraction, layout, transaction)
        for mode in MODES
        for fraction in (False, True)
        for layout in maps
        for transaction in (2, 32, 64)
    }
    assert len(record["rows"]) == len(expected_cases)
    for row in record["rows"]:
        case = (
            row["mode"],
            row["fractional_observer"],
            row["layout"],
            row["transaction_bytes"],
        )
        assert case in expected_cases
        expected_cases.remove(case)
        mode, fraction, layout, transaction = case
        tag = (
            mode
            + ("-q8-e7" if fraction else "-q8")
            + "-"
            + layout
            + "-"
            + str(transaction)
        )
        needed = (
            np.unpackbits(arrays[tag + "-needed"], bitorder="little", count=raw.size)
            .reshape(raw.shape)
            .astype(bool)
        )
        fetched = np.unpackbits(
            arrays[tag + "-fetched"], bitorder="little", count=raw.size
        ).astype(bool)
        assert np.all(~needed | escaped.reshape(raw.shape))
        mapping = maps[layout]
        assert np.all(mapping[needed] >= 0)
        blocks = np.unique(mapping[needed] // (transaction // 2))
        wanted = (
            (mapping >= 0) & np.isin(mapping // (transaction // 2), blocks)
        ).ravel()
        np.testing.assert_array_equal(fetched, wanted)
        key = fetched.tobytes()
        if key not in cache:
            surrogate = center.copy()
            surrogate.ravel()[fetched] = raw.ravel()[fetched]
            cache[key] = point_ids(surrogate)
        identities = cache[key]
        for name in (
            "code_identity",
            "exponent_identity",
            *(["fractional_identity"] if fraction else []),
        ):
            assert identities[name] == original_ids[name] == row[name], name
        size = payload.nbytes + maxima.nbytes + actual_bounds[mode].nbytes + 1
        unique_prefix = cell_count * (46 + 2 * MODES.index(mode)) + 1
        unique_raw = cell_count * 64
        repair = len(blocks) * transaction
        saving = 2 * (unique_raw - unique_prefix)
        replay = bool(fetched.any())
        expected_counts = dict(
            source_values=raw.size,
            packed_prefix_local_bytes=size,
            hypothetical_unique_prefix_local_bytes_without_tags=unique_prefix,
            unique_valid_bf16_bytes=unique_raw,
            required_source_values=int(needed.sum()),
            unique_required_backing_values=len(np.unique(mapping[needed])),
            backing_transactions=len(blocks),
            backing_refinement_bytes=repair,
            post_refinement_replay=replay,
            optimistic_local_read_write_byte_saving=saving,
            independent_endpoint_scalar_additions=2
            * 128
            * len(raw)
            * raw.shape[-1]
            * (1 + int(replay)),
            strong_shared_raw_f2_scalar_additions=112 * len(raw) * raw.shape[-1],
        )
        for name, value in expected_counts.items():
            assert row[name] == value, name
        assert row["backing_to_local_energy_per_byte_break_even_ignoring_logic"] == (
            saving / repair if repair else None
        )
        checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    report = json.loads(args.candidate.read_text())
    assert report["status"] == "complete"
    captures = []
    for entry in report["captures"]:
        path = ROOT / entry["report"]
        assert digest(path) == entry["sha256"]
        captures.append((path.parent, json.loads(path.read_text())))
    assert [(r["capture"], r["layer"]) for r in report["operators"]] == [
        (i, o["layer"]) for i, (_, c) in enumerate(captures) for o in c["operators"]
    ]
    offsets = [0] * len(captures)
    checked = []
    for row in report["operators"]:
        i = row["capture"]
        directory, capture = captures[i]
        op = capture["operators"][offsets[i]]
        offsets[i] += 1
        source = directory / op["arrays"]
        assert digest(source) == op["arrays_sha256"] == row["source_sha256"]
        path = ROOT / row["arrays"]
        assert digest(path) == row["arrays_sha256"]
        with np.load(source, allow_pickle=False) as data, np.load(
            path, allow_pickle=False
        ) as arrays:
            count = check_operator(
                row, arrays, data["patches"], data["selected_indices"], op
            )
        checked.append(dict(capture=i, layer=row["layer"], cases=count))
        print(
            i,
            row["layer"],
            "independent prefix and backing replay complete",
            flush=True,
        )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            candidate=dict(
                report=str(args.candidate.resolve().relative_to(ROOT)),
                sha256=digest(args.candidate),
            ),
            checked=checked,
            cases=sum(row["cases"] for row in checked),
            maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        ),
    )


if __name__ == "__main__":
    main()
