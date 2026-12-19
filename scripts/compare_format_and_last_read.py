"""Cross issue geometry, result placement and receiver eligibility."""

import json
from itertools import product
from struct import unpack

from compare_last_read_static import separate_queue_peak
from native_cohort_arithmetic import execute, f32, fp8_source
from replay_inverse_pair_reuse import ROW_SERVICE, TILES, VECTOR_BYTES


def inverse_service(fragment_width, *, alias, extra_gap=0):
    fragments = 768 // fragment_width
    tick = vertical_available = stalls = 0
    release = [0] * TILES
    conflicts = []
    for row, plane, fragment, tile in product(range(4), range(4), range(fragments), range(TILES)):
        if (row, plane, fragment, tile) == (3, 0, 0, 0):
            tick += extra_gap
        tick += 1
        if fragment != fragments - 1:
            continue
        if alias and plane == 0 and tick < release[tile]:
            delay = release[tile] - tick
            conflicts.append(dict(row=row, tile=tile, tick=tick, until=release[tile]))
            stalls += delay
            tick += delay
        if plane == 3:
            write_done = max(tick + 1, release[tile])
            tick = write_done - 1
            vertical_available = max(write_done, vertical_available) + ROW_SERVICE[row]
            release[tile] = vertical_available
    return dict(
        finish=vertical_available,
        stalls=stalls,
        result_bytes=TILES * (7 if alias else 9) * VECTOR_BYTES,
        conflicts=conflicts,
    )


def receiver_values():
    """Evaluate the same finite receiver test for BF16 and E4M3."""
    results = {}
    for value, name in ((129 / 128, "shifted"), (1.0, "exact")):
        wide_input = [value] * 256
        narrow_input = [fp8_source(value, "e4m3fn")[1]] * 256
        outputs = {}
        for label, inputs, chunk in (("bf16", wide_input, 128), ("fp8", narrow_input, 256)):
            words = execute(inputs, chunk)["outputs"]
            pair = [unpack("<f", word.to_bytes(4, "little"))[0] for word in words[:2]]
            a, b = [f32(f32(value + value) + value) for value in pair]
            outputs[label] = dict(contrast=a - b, relu=max(0.0, a - 771), projection=a)
        results[name] = outputs
    return results


def feasible_choices(geometry, outputs):
    """Choose from fixed plans at capacity, quality and conversion prices."""
    scenarios = []
    for receiver, limit, extra_service in product(("contrast", "relu"), (28, 36), (0, 192, 400)):
        ranked = []
        for label, alias in product(("bf16", "fp8"), (False, True)):
            row = geometry[label, alias, 0]
            error = abs(outputs[label][receiver] - outputs["bf16"][receiver])
            if row["result_bytes"] <= limit * 1024 and error <= 1 / 4:
                cost = row["finish"] + (extra_service if label == "fp8" else 0)
                ranked.append((cost, row["result_bytes"], label, alias))
        cost, size, label, alias = min(ranked)
        scenarios.append(dict(receiver=receiver, limit_kib=limit, conversion=extra_service,
                              finish=cost, result_bytes=size, mode=label, alias=alias))
    return scenarios


def main():
    timings = {
        (label, alias, gap): inverse_service(width, alias=alias, extra_gap=gap)
        for (label, width), alias, gap in product((("bf16", 128), ("fp8", 256)), (False, True), (0, 2))
    }
    assert timings["bf16", True, 0]["stalls"] == timings["fp8", False, 0]["stalls"] == 0
    assert timings["fp8", True, 0]["stalls"] == 2
    assert timings["fp8", True, 2]["stalls"] == 0
    observed = receiver_values()
    assert observed["shifted"]["bf16"]["projection"] == 774
    assert observed["shifted"]["fp8"]["projection"] == 768
    assert observed["shifted"]["bf16"]["relu"] == 3
    assert observed["shifted"]["fp8"]["relu"] == 0
    assert observed["shifted"]["fp8"]["contrast"] == 0
    assert observed["exact"]["fp8"] == observed["exact"]["bf16"]
    print(json.dumps(dict(
        timing=[dict(mode=label, alias=alias, gap=gap, **row)
                for (label, alias, gap), row in timings.items()],
        receivers=observed,
        menu=feasible_choices(timings, observed["shifted"]),
        archive_queue_control=separate_queue_peak(),
    ), indent=4))


if __name__ == "__main__":
    main()
