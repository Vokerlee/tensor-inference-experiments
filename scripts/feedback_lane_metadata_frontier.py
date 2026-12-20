"""Measure the finite oracle gap for mixed feedback formats and inline tags."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from grn_fc2_feedback_precision import (
    BLOCKS, FORMATS, K, N, POSITIONS, convert, dot_segment, load, operands, restore_units,
    round_bf16,
)


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/statistics"
GRN = REPORTS / "2026-12-20-grn-fc2-feedback-precision/result.json.gz"
WAN = GRN.with_name("wan.json")
LTX = REPORTS / "2026-12-20-ltx-native-silu-order/result.json"
SEQUENCES = tuple(product(FORMATS, repeat=2))
CUTS = (128, 256)
BEAT = 256
PROBE_TICKS = (1, 2, 4)
NATIVE_SHAPES = {"padded": 128, "active": N}


def error(values, references):
    refs = references.astype(np.float64)
    return np.linalg.norm(values.astype(np.float64) - refs, axis=-1) / np.linalg.norm(refs, axis=-1)


def pack_row(row, mode):
    """Round-trip the payload, leaving unused channels outside the record."""
    decoded = convert(row, mode)
    if mode == "fp32":
        payload = row.astype("<f4").tobytes()
        restored = np.frombuffer(payload, dtype="<f4")
    elif mode == "bf16":
        payload = (decoded.view(np.uint32) >> 16).astype("<u2").tobytes()
        restored = (np.frombuffer(payload, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    elif mode == "fp16":
        if decoded is None:
            return None, None
        payload = row.astype("<f2").tobytes()
        restored = np.frombuffer(payload, dtype="<f2").astype(np.float32)
    else:
        # Keep the original fixed power-of-two scale in the two-byte field.
        upper = max(float(np.max(abs(row))), 2.0**-120)
        shift = int(np.ceil(np.log2(upper / 127)))
        scale = np.ldexp(1.0, shift)
        values = np.rint(row.astype(np.float64) / scale).clip(-127, 127).astype(np.int8)
        payload = shift.to_bytes(2, "little", signed=True) + values.tobytes()
        stored_shift = int.from_bytes(payload[:2], "little", signed=True)
        restored = np.ldexp(np.frombuffer(payload[2:], dtype=np.int8).astype(np.float64), stored_shift).astype(np.float32)
    assert np.array_equal(restored.view(np.uint32), decoded.view(np.uint32))
    return restored, payload


def converted(rows, code):
    results = [pack_row(row, code) for row in rows]
    valid = np.array([payload is not None for _, payload in results])
    restored = np.stack([row if decoded is None else decoded for row, (decoded, _) in zip(rows, results, strict=True)])
    return restored, valid


def mixed_grn():
    for block in BLOCKS:
        archive = load(block, POSITIONS)
        weights, x, intercept = operands(archive)
        w, lhs = restore_units(weights, -149).astype(np.float64), restore_units(x, -149)
        bias = np.ldexp(np.asarray(intercept, dtype=np.float64), -298)
        initial = np.zeros((len(lhs), N), dtype=np.float32)
        reference = (dot_segment(lhs, w, 0, K, initial).astype(np.float64) + bias).astype(np.float32)
        finite_reference = round_bf16(reference)
        first = dot_segment(lhs, w, 0, CUTS[0], initial)
        outcomes = {}
        for first_mode in FORMATS:
            ready, first_valid = converted(first, first_mode)
            second = dot_segment(lhs, w, *CUTS, ready)
            for second_mode in FORMATS:
                resumed, second_valid = converted(second, second_mode)
                values = (dot_segment(lhs, w, CUTS[1], K, resumed).astype(np.float64) + bias).astype(np.float32)
                outcomes[first_mode, second_mode] = (
                    error(values, reference), error(round_bf16(values), finite_reference),
                    first_valid & second_valid,
                )
        yield block, archive[-1], outcomes


def beats(mode, lanes, adaptive, boundary):
    if mode == "int8":
        payload = lanes + 2
    else:
        payload = lanes * (4 if mode == "fp32" else 2)
    if adaptive:
        payload += 1
        if adaptive == "guard" and mode != "fp32" and boundary == 0:
            payload += 4
    return (payload + BEAT - 1) // BEAT


def record_cost(sequence, lanes, adaptive):
    transfers = tuple(beats(mode, lanes, adaptive, i) for i, mode in enumerate(sequence))
    return dict(peak_bytes=max(transfers) * BEAT, service_ticks=2 * sum(transfers))


def best_oracle(choices, lanes, adaptive):
    if not choices:
        return None
    return min((record_cost(sequence, lanes, adaptive) for sequence in choices),
               key=lambda cost: (cost["service_ticks"], cost["peak_bytes"]))


def evaluate_group(block, valid, archive, divisor):
    records = {}
    feasible = [tuple(sequence for sequence, mask in valid.items() if mask[row])
                for row in range(len(POSITIONS))]
    fixed = [sequence for sequence, mask in valid.items() if np.all(mask)]
    assert ("fp32", "fp32") in fixed
    for name, lanes in NATIVE_SHAPES.items():
        static = min(fixed, key=lambda mode: (*record_cost(mode, lanes, False).values(), mode))
        cost = record_cost(static, lanes, False)
        peak_bound = cost["peak_bytes"]
        base_ticks = cost["service_ticks"]
        oracle = [
            best_oracle([seq for seq in choices if record_cost(seq, lanes, True)["peak_bytes"] <= peak_bound],
                        lanes, True) for choices in feasible
        ]
        free = [best_oracle(choices, lanes, False) for choices in feasible]
        guard = [record_cost(tuple(x["mode"] for x in r["modes"]["guard_bf16"]["feedback"]), lanes, "guard")
                 for r in archive]
        assert all(r["modes"]["guard_bf16"]["bf16_error"] <= 1 / divisor for r in archive)
        deltas = [None if entry is None else base_ticks - entry["service_ticks"] for entry in oracle]
        n = len(deltas)
        records[name] = dict(
            format=static, static=cost, valid_fixed=fixed,
            free_service_hist=dict(Counter(base_ticks - row["service_ticks"] for row in free)),
            tagged_delta_hist=dict(Counter(deltas)),
            tagged_minimum_peak_hist=dict(Counter(
                min(record_cost(seq, lanes, True)["peak_bytes"] for seq in choices) for choices in feasible
            )),
            pay_for_probe={ticks: dict(faster=sum(delta is not None and delta > ticks for delta in deltas),
                                       safe_at_static_peak=sum(delta is not None for delta in deltas))
                           for ticks in PROBE_TICKS},
            static_beats_total=base_ticks * n,
            guarded_beats_total=sum(row["service_ticks"] for row in guard),
            guard_peak=max(row["peak_bytes"] for row in guard),
        )
    return dict(block=block, divisor=divisor, rows=len(POSITIONS), placements=records,
                pass_counts={"+".join(seq): int(np.count_nonzero(mask)) for seq, mask in valid.items()})


def ltx_control(source):
    cohorts = []
    for row in source["results"]:
        fixed = row["fixed_oracle"]
        assert fixed["rows"] == len(row["rows"])
        if row["resolution"] == 256:
            assert row["fixed_from_128"]["rows"] == fixed["rows"]
        cohorts.append(dict(cut=row["cut"], resolution=row["resolution"], mask=fixed["mask"],
                            rows=fixed["rows"], ticks=fixed["mean_ticks"]))
    return cohorts


def wan_control(source):
    cuts = ("twice_8_16", "twice_24_32")
    conditions = ("rms_pass", "contrast_pass")
    controls = []
    for cut in cuts:
        rows = [next(case for case in region["results"] if case["pattern"] == cut and case["mode"] == "fp16")
                for region in source["results"]]
        assert all(all(row[key] for key in conditions) for row in rows)
        assert all(code == "fp16" for row in rows for boundary in row["saved"] for code in boundary)
        controls.append(dict(cut=cut, regions=len(rows),
                             tagged_fp16=record_cost(("fp16", "fp16"), 128, True),
                             static_fp16=record_cost(("fp16", "fp16"), 128, False)))
    return controls


def run():
    data = {str(path.relative_to(REPORTS)): path.read_bytes() for path in (GRN, WAN, LTX)}
    old = json.loads(gzip.decompress(data[str(GRN.relative_to(REPORTS))]))
    rows = []
    for block, hashes, outcomes in mixed_grn():
        case = old["results"][block]
        assert case["block"] == block and case["hashes"] == hashes
        for divisor in (128, 256):
            reference = [row for row in case["rows"] if row["cuts"] == list(CUTS) and row["divisor"] == divisor]
            assert [row["position"] for row in reference] == list(POSITIONS)
            for code in FORMATS:
                fp32, bf16, native = outcomes[code, code]
                assert np.all(native)
                for key, errors in (("fp32_error", fp32), ("bf16_error", bf16)):
                    assert np.allclose(errors, [row["modes"][code][key] for row in reference],
                                       atol=1e-14, rtol=0)
            valid = {seq: exact & (wide <= 1 / divisor) & (finite <= 1 / divisor)
                     for seq, (wide, finite, exact) in outcomes.items()}
            row = evaluate_group(block, valid, reference, divisor)
            print(block, divisor, {k: (v["format"], v["tagged_delta_hist"], v["pay_for_probe"])
                                    for k, v in row["placements"].items()}, flush=True)
            rows.append(row)
    return dict(inputs={path: sha256(blob).hexdigest() for path, blob in data.items()}, grn=rows,
                ltx=ltx_control(json.loads(data[str(LTX.relative_to(REPORTS))])),
                wan=wan_control(json.loads(data[str(WAN.relative_to(REPORTS))])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")


if __name__ == "__main__":
    main()
