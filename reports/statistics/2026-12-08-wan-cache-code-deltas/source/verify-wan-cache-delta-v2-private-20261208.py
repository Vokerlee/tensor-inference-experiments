"""Independent coordinate, signed-container and geometry audit on old samples."""

from collections import Counter, defaultdict
import gzip
import hashlib
import json
from math import gcd
from pathlib import Path
import sys

import numpy as np
import torch

from array_evidence_audit import digest
from continuation_codec import encode as encode_cells, quantize
from experiment_evidence import source_provenance
from integer_bitstream import pack
from range_class_headers import classes
from screen_producer_width import sampled_pixels


def widths(values):
    result = []
    for group in values.reshape(-1, 16):
        high, low = max(int(v) for v in group), min(int(v) for v in group)
        bits = max(1, high.bit_length() + 1 if high > 0 else 1,
                   (-low - 1).bit_length() + 1 if low < 0 else 1)
        result.append(0 if low == high == 0 else bits)
    return result


def scalar_size(values, sparse):
    bits = len(values) // 16 * (20 if sparse else 4)
    for group, width in zip(values.reshape(-1, 16), widths(values), strict=True):
        bits += width * (sum(int(v) != 0 for v in group) if sparse else 16)
    return (bits + 255) // 256 * 32


def roundtrip(values, sparse):
    groups = values.reshape(-1, 16)
    w = widths(values)
    pieces = []

    def field(values, bits):
        if not len(values):
            return
        encoded = pack(np.asarray(values, np.int32), bits)
        pieces.append(np.unpackbits(np.frombuffer(encoded, np.uint8), bitorder="little")[:len(values) * bits])

    field(w, 4)
    if sparse:
        field([sum(1 << i for i, v in enumerate(group) if v) for group in groups], 16)
    for group, width in zip(groups, w, strict=True):
        if width:
            selected = group[group != 0] if sparse else group
            field([int(v) & ((1 << width) - 1) for v in selected], width)
    bits = np.concatenate(pieces)
    payload = np.packbits(np.pad(bits, (0, (-len(bits)) % 256)), bitorder="little").tobytes()
    assert len(payload) == scalar_size(values, sparse)
    raw = int.from_bytes(payload, "little")
    offset = 0

    def read(width):
        nonlocal offset
        result = raw >> offset & ((1 << width) - 1)
        offset += width
        return result

    declared = [read(4) for _ in groups]
    masks = [read(16) for _ in groups] if sparse else [65535] * len(groups)
    recovered = []
    for width, mask in zip(declared, masks, strict=True):
        for i in range(16):
            code = read(width) if mask & (1 << i) else 0
            if width and code & (1 << (width - 1)):
                code -= 1 << width
            recovered.append(code)
    assert raw >> offset == 0
    np.testing.assert_array_equal(np.array(recovered, np.int16), values)


def source_codes(operator, root):
    parent = json.loads((root / "results" / operator["capture"] / "report.json").read_text())
    call = parent["calls"][operator["call"]]
    path = root / operator["source_arrays"]
    assert digest(path) == operator["source_arrays_sha256"]
    with np.load(path, allow_pickle=False) as data:
        source, positions = data["source"], data["positions"]
        expected = sampled_pixels(call, data, maximum_frame=4)["interior"]
    channels = call["input_shape"][1]
    h, w = call["input_shape"][-2:]
    values = []
    history = call["cache_shape"]
    first = 2 - (0 if history is None else history[2])
    for time, y, x in operator["pixel_coordinates"]:
        assert first <= time < 4 and 0 <= y < h and 0 <= x < w
        anchors = [i for i, p in enumerate(positions) if
                   int(p) // w <= y + 1 < int(p) // w + 3 and
                   int(p) % w <= x + 1 < int(p) % w + 3]
        assert anchors
        anchor = anchors[0]
        top, left = divmod(int(positions[anchor]), w)
        value = source[0, time, anchor].reshape(channels, 3, 3)[:, y + 1 - top, x + 1 - left]
        values.append(value)
    values = torch.from_numpy(np.stack(values)).bfloat16()
    assert len(values) == len(expected)
    assert Counter(row.tobytes() for row in values.float().numpy()) == Counter(row.tobytes() for row in expected.float().numpy())
    group = gcd(128, channels)
    # Exact BF16 maxima, independently of the campaign's class12 source headers.
    encoded = encode_cells(values.reshape(1, -1), group=group, header_format="bf16")
    q, exponent = quantize(encoded, 6, block=group)
    q = q.reshape(-1, group)
    maximum = torch.ldexp(q.abs().amax(-1).float(), exponent.flatten()).bfloat16()
    headers = classes(maximum).numpy()
    assert hashlib.sha256(headers.tobytes()).hexdigest() == operator["cached_headers_sha256"]
    return q.numpy().astype(np.int16), headers


torch.set_num_threads(2)
root = Path.cwd()
ops = root.parents[1] / ".research-local/autonomous-20261205"
parent_path = root / "results/wan-cache-code-delta-all-layers-private-20261208/report.json"
parent = json.loads(parent_path.read_text())
assert parent["status"] == "complete" and not parent["experiments"]["dirty"]
log = root / parent["operator_records"]["path"]
assert digest(log) == parent["operator_records"]["sha256"]
checks = Counter()
totals = defaultdict(Counter)
by_layer = defaultdict(lambda: defaultdict(Counter))
with log.open() as stream:
    for line in stream:
        operator = json.loads(line)
        q, headers = source_codes(operator, root)
        channel_cells = operator["input_shape"][1] // 128
        coordinates = operator["pixel_coordinates"]
        for axis in operator["axes"]:
            c = Counter()
            seen = set()
            for family in axis["families"]:
                assert 1 <= len(family["rows"]) <= 16
                c["a_mode_bytes"] += (3 * len(family["rows"]) + 7) // 8
                c["b_mode_bytes"] += (2 * len(family["rows"]) + 7) // 8
                c["candidate_mode_bytes"] += (3 * len(family["rows"]) + 7) // 8
                previous = None
                last_position = None
                for row in family["rows"]:
                    index = row["cell_index"]
                    assert index not in seen
                    seen.add(index)
                    code = q[index]
                    time, y, x = coordinates[index // channel_cells]
                    cell = index % channel_cells
                    expected_key = [time, y, cell] if axis["axis"] == "horizontal" else [y, x, cell]
                    assert family["key"] == expected_key and row["position"] == (x if axis["axis"] == "horizontal" else time)
                    if last_position is not None:
                        assert row["position"] == last_position + 1
                    last_position = row["position"]
                    assert row["code_sha256"] == hashlib.sha256(code.tobytes()).hexdigest()
                    assert row["cached_header"] == int(headers[index])
                    raw = dict(RAW6=96, PACKED=scalar_size(code, False), SPARSE=scalar_size(code, True))
                    assert row["raw_sizes"] == raw
                    a = b = min(raw.values())
                    if not np.any(code):
                        a = 0
                    elif previous is not None and np.array_equal(code, previous):
                        a = b = 0
                    elif previous is not None and np.array_equal(code, -previous):
                        a = 0
                    final = a
                    if row["delta_sizes"] is not None:
                        delta = code - previous
                        sizes = dict(DELTA_PACKED=scalar_size(delta, False), DELTA_SPARSE=scalar_size(delta, True))
                        assert sizes == row["delta_sizes"]
                        final = min(a, *sizes.values())
                    assert (a, b, final) == (row["a_body_bytes"], row["b_body_bytes"], row["candidate_body_bytes"])
                    c.update(source_cells=1, plain_code_bytes=96, a_body_bytes=a, b_body_bytes=b, candidate_body_bytes=final)
                    checks["row_body_recounts"] += 1
                    if row["mode"].startswith("DELTA"):
                        for sparse in (False, True):
                            roundtrip(code - previous, sparse)
                            checks["actual_delta_container_roundtrips"] += 1
                    previous = code
            assert seen == set(range(len(q)))
            c["class12_header_bytes"] = ((len(q) + 1) // 2) * 3
            for mode in ("a", "b", "candidate"):
                c[mode + "_total_bytes"] = c[mode + "_body_bytes"] + c[mode + "_mode_bytes"] + c["class12_header_bytes"]
            c["plain_total_bytes"] = c["plain_code_bytes"] + c["class12_header_bytes"]
            c["strong_baseline_total_bytes"] = min(c[mode + "_total_bytes"] for mode in ("a", "b", "plain"))
            c["incremental_bytes_saved"] = c["strong_baseline_total_bytes"] - c["candidate_total_bytes"]
            for key, value in c.items():
                assert axis["totals"][key] == value, (key, value, axis["totals"][key])
            totals[axis["axis"]].update(c)
            by_layer[(operator["capture"], operator["layer"])][axis["axis"]].update(c)
        checks["operator_coordinate_and_header_checks"] += 1
for axis, counts in totals.items():
    for key, value in counts.items():
        assert parent["totals"][axis][key] == value

capsule = root / "reports/statistics/2026-12-01-wan-bear-packed-cache"
old_path = capsule / "wan-bear-packed-cache6-two-tap-20261201/report.json.gz"
old = json.loads(gzip.decompress(old_path.read_bytes()))
case = old["cases"][0]
layers = case["encoded_history_state"]["layers"]
native = json.loads((root / "results/wan-real-video-capture-20261201/report.json").read_text())
geometry = {}
for layer in layers:
    calls = [call for call in native["calls"] if call["layer"] == layer]
    shapes = {tuple(call["input_shape"][1:2] + call["input_shape"][-2:]) for call in calls}
    assert len(shapes) == 1
    channels, height, width = shapes.pop()
    values = channels * height * width
    size = 2 * (values * 6 // 8 + ((values // gcd(128, channels) + 1) // 2) * 3)
    geometry[layer] = dict(channels=channels, height=height, width=width, p6_two_frame_bytes=size)
assert sum(row["p6_two_frame_bytes"] for row in geometry.values()) == 80670720
projections = []
for capture in ("wan-real-video-capture-20261201", "wan-heldout-vtest-capture-20261201", "wan-long-vtest-capture-20261201"):
    for axis in ("horizontal", "temporal"):
        projected = 0
        covered = 0
        per_layer = []
        for layer, g in geometry.items():
            counts = by_layer.get((capture, layer), {}).get(axis)
            ratio = counts["candidate_total_bytes"] / counts["plain_total_bytes"] if counts else 1
            size = g["p6_two_frame_bytes"]
            projected += size * ratio
            covered += size if counts else 0
            per_layer.append(dict(layer=layer, p6_two_frame_bytes=size, sampled=counts is not None,
                                  candidate_to_plain_sample_ratio=ratio))
        projections.append(dict(capture=capture, axis=axis, covered_plain_cache_bytes=covered,
                                hypothetical_weighted_cache_bytes=projected,
                                hypothetical_with_other_raw_cache_bytes=projected + 22069248,
                                layers=per_layer))
modules = sorted({Path(m.__file__).name for m in tuple(sys.modules.values()) if getattr(m, "__file__", None) and Path(m.__file__).resolve().parent == root / "scripts"})
report = dict(status="complete", **source_provenance(root, modules), prototype_sha256=digest(Path(__file__)),
              parent_report_sha256=digest(parent_path), operator_records_sha256=digest(log),
              checks=dict(checks), totals={key: dict(value) for key, value in totals.items()},
              geometry=geometry, projections=projections, limitations=[
                  "Allrowbodies/modes,exactcurrentP6codes,cachedheaders andtruecontiguouscoordinate runs independentlychecked. Actualdelta-containersroundtripped, no runtimeproducts.",
                  "Geometry reproducesoldP6cache80670720B,28slots. Weightedratio projection assumes samplesrepresententirelayer/capture andunmeasuredlayersunchanged; it is NOTwholecachemeasurement,fitproof,qualityorenergy. DifferentP6trajectoryinputsandpointer/alignment/servicecostremainunmeasured.",
                  "Oldpublishedotherrawcache22069248B is a separate observed cache component. No model/capture/outputarchive or target-memory-fit claim."])
out = root / "results/wan-cache-code-delta-audit-v2-private-20261208"
out.mkdir(exist_ok=False)
(out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(dict(status="complete", checks=dict(checks), projections=[{key: value for key, value in row.items() if key != "layers"} for row in projections]), indent=2))
