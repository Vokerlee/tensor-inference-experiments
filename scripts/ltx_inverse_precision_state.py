"""Measure compact Winograd inverse state on archived learned products."""

import argparse
from array import array
import gzip
from hashlib import sha256
from itertools import product
import json
from math import fsum, isfinite
from pathlib import Path
from struct import Struct
from zipfile import ZipFile

from inverse_state_schedule import AXIS, FLOAT, expression, evaluate, f32, identity, study
from inverse_state_precision_plan import HORIZONTAL, plan as mixed_plan
from ltx_banked_lowering_schedule import load
from ltx_common_mode_gate import NATIVE, NATIVE_CAPTURE, checked_file, forward_offsets, read_files
from ltx_inverse_capacity_replay import replay as replay_capacity
from ltx_lowering_receiver_comparison import ARCHIVE, CAPTURE, contrast, load_array
from ltx_norm2_lowering_comparison import CONFIG, normal
from ltx_sparse_result_frontier import archive_row


U32 = Struct("<I")
SCHEMES = ("vertical32", "horizontal32", "spatial32", "vertical_bf16_state",
           "spatial_mixed_state", "contrast_mixed_state")


def bf16(value):
    """Round a finite binary32 value to nearest-even BF16 and expand it."""
    bits = U32.unpack(FLOAT.pack(value))[0]
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return FLOAT.unpack(U32.pack(rounded))[0]


def rounded_state(planes, nodes, sinks, compressed=None):
    if compressed is None:
        compressed = set(range(16 + len(nodes))) - set(sinks)
    values = [bf16(value) if index in compressed else value for index, value in enumerate(planes)]
    for index, (left, right) in enumerate(nodes, 16):
        a = values[left] if left >= 0 else -values[~left]
        b = values[right] if right >= 0 else -values[~right]
        added = f32(a + b)
        values.append(bf16(added) if index in compressed else added)
    return tuple(values[index] for index in sinks)


def precision_controls():
    assert bf16(1.0 + 2.0**-8) == 1.0
    assert bf16(1.0 + 3 * 2.0**-8) == 1.0 + 2.0**-6
    assert FLOAT.pack(bf16(-0.0)) == FLOAT.pack(-0.0)
    for leaf in range(16):
        value = [float(index == leaf) for index in range(16)]
        expected = tuple(AXIS[y][leaf // 4] * AXIS[x][leaf % 4] for y, x in product(range(2), repeat=2))
        for kind in ("vertical", "horizontal", "spatial"):
            assert evaluate(value, *expression(kind)) == expected
        assert rounded_state(value, *expression("vertical")) == expected


def stream_order(planes, nodes, sinks, schedule):
    context = {}
    uses = [0] * (len(nodes) + 16)
    for parents in nodes:
        for parent in parents:
            uses[identity(parent)] += 1
    for sink in sinks:
        uses[sink] += 1
    observed_peak = 0
    for event in schedule["steps"]:
        if event < 16:
            context[event] = planes[event]
        else:
            left, right = nodes[event - 16]
            a = context[left] if left >= 0 else -context[~left]
            b = context[right] if right >= 0 else -context[~right]
            for parent in map(identity, (left, right)):
                uses[parent] -= 1
                if uses[parent] == 0:
                    del context[parent]
            context[event] = f32(a + b)
        observed_peak = max(observed_peak, len(context))
    assert observed_peak == schedule["peak"] and context.keys() == set(sinks)
    return tuple(context[key] for key in sinks)


def norm_view(values, channels):
    pixels = 32
    return [entry for x in range(pixels)
            for entry in normal(values[x:channels*pixels:pixels])[0]]


def squared_error(candidate, reference):
    return fsum((a - b)**2 for a, b in zip(candidate, reference, strict=True))


def squared(values):
    return fsum(value**2 for value in values)


def read_operator(row, encoded_index, native_index):
    operator = row["operator"]
    relative = f"{CAPTURE}/operator{operator:03d}"
    with ZipFile(checked_file(ARCHIVE, relative + "-spatial-f2-operands.npz", encoded_index)) as archive:
        shape, products = load_array(archive, "plane_products", "<f4")
        axis_shape, axis = load_array(archive, "inverse_axis", "<f4")
        assert axis_shape == (2, 4) and tuple(axis) == (1, 1, 1, 0, 0, 1, -1, -1)
    native = f"{NATIVE_CAPTURE}/call{operator:03d}.npz"
    assert native_index[native]["sha256"] == row["native_arrays_sha256"]
    with ZipFile(checked_file(NATIVE, native, native_index)) as archive:
        bias_shape, bias = load_array(archive, "bias", "<f4")
    with ZipFile(checked_file(ARCHIVE, relative + "-outputs.npz", encoded_index)) as archive:
        dims, reference = load_array(archive, "reference_fp64", "<f8")
        direct_shape, direct = load_array(archive, "direct-im2col__output", "<f4")
        winograd_shape, winograd = load_array(archive, "spatial-f2__output", "<f4")
    regions, channels = row["samples"], row["outputs"]
    assert dims == direct_shape == winograd_shape == (regions, channels, 2, 4, 4)
    assert shape == (16, regions * 8, channels) and bias_shape == (channels,)
    return products, bias, reference, direct, winograd


def replay(row, schedules, encoded_index, native_index, mixed, contrast_plan):
    planes, bias, reference, direct, archived = read_operator(row, encoded_index, native_index)
    regions, channels = row["samples"], row["outputs"]
    expressions = {name: expression(name) for name in ("vertical", "horizontal", "spatial")}
    programs = (*expressions.values(), expressions["vertical"], expression("spatial", mixed["order"]),
                expression("spatial", contrast_plan["order"]))
    compressed = {"spatial_mixed_state": frozenset(mixed["compressed"]),
                  "contrast_mixed_state": frozenset(contrast_plan["compressed"])}
    width = 32 * channels
    plane_step = regions * 8 * channels
    result = []
    peak_seen = 0.0
    for region in range(regions):
        start = region * width
        outputs = {mode: array("f", [0.0]) * width for mode in SCHEMES}
        for tile in range(8):
            source = archive_row("spatial-f2", region, regions, tile, 0)
            # Archive order is (spatial tile, time, region).
            yx_time = (tile % 4) * 2 + tile // 4
            base = forward_offsets(channels, 0, yx_time)
            addresses = [plane * plane_step + source * channels for plane in range(16)]
            for lane, offset in enumerate(range(base, base + width, 32)):
                values = [planes[address + lane] for address in addresses]
                for mode, program in zip(SCHEMES, programs, strict=True):
                    if mode == "vertical_bf16_state":
                        raw = rounded_state(values, *program)
                    elif mode in compressed:
                        raw = rounded_state(values, *program, compressed[mode])
                    else:
                        raw = evaluate(values, *program)
                    final = tuple(f32(value + bias[lane]) for value in raw)
                    assert all(isfinite(value) for value in final)
                    for position, value in zip((offset, offset + 1, offset + 4, offset + 5), final, strict=True):
                        outputs[mode][position] = value
                    if mode == "vertical32":
                        envelope = 2.0**-18 * (sum(map(abs, values)) + abs(bias[lane])) + 2.0**-126
                        differences = [abs(value - archived[start + position]) for position, value in
                                       zip((offset, offset+1, offset+4, offset+5), final, strict=True)]
                        assert max(differences) <= envelope
                        peak_seen = max(peak_seen, max(differences))
                    if lane == 0 and mode.endswith("32"):
                        kind = mode.removesuffix("32")
                        for program_name in ("raster", "optimal"):
                            actual = stream_order(values, *program, schedules[kind]["hold"][program_name])
                            assert all(FLOAT.pack(a) == FLOAT.pack(b) for a, b in zip(raw, actual, strict=True))
        ref = reference[start:start + width]
        outputs.update(archived=archived[start:start + width], direct=direct[start:start + width])
        references = dict(spatial=ref, contrast=contrast(ref, 1))
        if row["layer"].endswith(".conv1.conv"):
            references["norm2"] = norm_view(ref, channels)
        values = {mode: dict(spatial=vector, contrast=contrast(vector, 1)) for mode, vector in outputs.items()}
        if "norm2" in references:
            for mode in values:
                values[mode]["norm2"] = norm_view(outputs[mode], channels)
        result.append(dict(
            operator=row["operator"], region=region, channels=channels,
            reference={cut: squared(vector) for cut, vector in references.items()},
            errors={mode: {cut: squared_error(vector, references[cut]) for cut, vector in views.items()}
                    for mode, views in values.items()},
            from_vertical={mode: {cut: squared_error(vector, values["vertical32"][cut])
                                  for cut, vector in views.items()} for mode, views in values.items()},
        ))
    return result, peak_seen


def study_precision(schedules, mixed, contrast_plan):
    precision_controls()
    ledger, _, parent = load()
    config_bytes = CONFIG.read_bytes()
    assert sha256(config_bytes).hexdigest() == ledger["checkpoint"]["config_sha256"]
    config = json.loads(config_bytes)
    assert not any(config["decoder_inject_noise"]) and config["timestep_conditioning"]
    enc = read_files(ARCHIVE)
    nat = read_files(NATIVE)
    cases = []
    maximum = 0.0
    for row in ledger["operators"]:
        records, difference = replay(row, schedules, enc, nat, mixed, contrast_plan)
        cases.extend(records)
        maximum = max(maximum, difference)
    assert len(cases) == 232 and sum("norm2" in record["reference"] for record in cases) == 105
    return dict(records=cases, maximum_archived_delta=maximum, learned_parent=parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    schedule = study()
    mixed = mixed_plan()
    contrast_plan = mixed_plan(HORIZONTAL)
    precision = study_precision(schedule["programs"], mixed, contrast_plan)
    ledger, _, _ = load()
    capacity = replay_capacity(ledger, schedule["programs"], precision, mixed, contrast_plan)
    result = dict(schedule=schedule, precision=precision, capacity=capacity, mixed=mixed, contrast_plan=contrast_plan)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "schedule.json.gz").write_bytes(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    print("Verified 232 matched output regions and streamed DAG equivalence", flush=True)


if __name__ == "__main__":
    main()
