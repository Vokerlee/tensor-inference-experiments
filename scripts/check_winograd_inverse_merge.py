"""Check the first-corner bound and same-address merger in the warm calendar."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from check_paired_winograd_tile import (
    PERIOD, PLANES, POSITIONS, RETURN_DELAY, SCALED_WEIGHT_TRANSFORM,
    SOURCE_TRANSFORM, check_calendar, examples, inverse, transform,
)
from check_shared_dyadic_error import rounded
from check_winograd_joint_phase import FORMS, SINGLE_FORMS, describe, outer_terms
from check_winograd_phase_return import INCOMING, ISSUE_TICKS


def check_reachable_planes():
    # Raw two-axis impulses with unchanged filters when amplitudes are zeroed.
    axes = (((0, 0, 1),), ((1, 0, 1), (1, 1, 1)),
            ((1, 0, -1), (1, 1, 1)), ((3, 2, -1),))
    for plane in ((i, j) for i in range(3) for j in range(3)):
        terms = outer_terms(axes[plane[0]], axes[plane[1]], scale=2)
        shifted = describe(terms)
        original = describe([(*term[:4], 0) for term in terms])
        assert all(shifted[p] - original[p] == 8 * (p == plane) for p in PLANES)
        assert all(shifted[p] % 8 == original[p] % 8 for p in PLANES)
        for step in (2, 4):
            assert sum(rounded(shifted[p], step) - rounded(original[p], step)
                       for p in PLANES if max(p) < 3) == 8


def events(delay_pairs):
    updates = defaultdict(list)
    for index, (issue, (operands, column)) in enumerate(zip(ISSUE_TICKS, FORMS, strict=True)):
        returned = issue + RETURN_DELAY + (delay_pairs and len(operands) == 2)
        destinations = [(pos, sign) for pos, sign in enumerate(column) if sign]
        for offset, (pos, sign) in enumerate(destinations):
            tick = returned + offset // 2
            bank = sum(POSITIONS[pos]) % 2
            updates[tick, bank].append((pos, sign, index))
    return dict(sorted(updates.items()))


def readiness(updates):
    return [max(tick for (tick, _), group in updates.items()
                if any(event[0] == pos for event in group))
            for pos in range(len(POSITIONS))]


def check_slots(last_ready):
    outgoing = []
    for incoming in INCOMING:
        outgoing.append(min(3 - incoming, 2, 16 - sum(outgoing)))
    assert sum(outgoing) == 16
    assert (last_ready // PERIOD + 1) * PERIOD == 26
    final_drain = 26 + max(i for i, count in enumerate(outgoing) if count)
    captures = {last_ready + k * PERIOD for k in range(6)}
    drains = {final_drain + k * PERIOD for k in range(6)}
    live = peak = 0
    for tick in sorted(captures | drains):
        live += tick in captures
        peak = max(peak, live)
        live -= tick in drains
        assert live >= 0
    assert live == 0 and peak == 2
    return outgoing, peak


def check_values(updates, first_ready):
    scenarios = 0
    for _, patches, filters in examples():
        sources = [transform(patch, SOURCE_TRANSFORM) for patch in patches]
        weights = [[transform(kernel, SCALED_WEIGHT_TRANSFORM) for kernel in lane]
                   for lane in filters]
        for step in (2, 4):
            planes = {p: [rounded(sum(a[p] * b[p] for a, b in zip(sources, lane, strict=True)),
                                  step) for lane in weights] for p in PLANES}
            expected = inverse(SINGLE_FORMS, [planes[p] for p in PLANES])
            returns = [[sum(sign * lane for (_, sign), lane in zip(operands, row, strict=True))
                        for row in zip(*(planes[p] for p, _ in operands), strict=True)]
                       for operands, _ in FORMS]
            merged = [a + b for a, b in zip(returns[3], returns[4], strict=True)]
            outputs = [[0] * len(weights) for _ in POSITIONS]
            for (tick, _), group in updates.items():
                pos, sign, index = group[0]
                value = merged if len(group) == 2 else returns[index]
                outputs[pos] = [word + sign * addition
                                for word, addition in zip(outputs[pos], value, strict=True)]
                if tick == first_ready and pos == 0:
                    assert outputs[0] == expected[0]
            assert outputs == expected
            scenarios += 1
    return scenarios


def run():
    check_reachable_planes()
    baseline = check_calendar(FORMS, INCOMING, 0)
    delayed = events(True)
    conflicts = {key: group for key, group in delayed.items() if len(group) > 1}
    assert conflicts == {(7, 0): [(0, 1, 3), (0, 1, 4)],
                         (7, 1): [(1, -1, 3), (1, -1, 4)]}
    ready = readiness(delayed)
    assert ready == [7, 13, 15, 15]
    outgoing, peak = check_slots(max(ready))
    windows = list(range(RETURN_DELAY, ready[0] + 1))
    required = (9 + 1) // 2
    assert required == len(windows)
    assert sum(range(required)) + required * RETURN_DELAY == sum(windows)
    return dict(baseline=baseline, merged_ready=ready, reachable_plane_witnesses=9,
                minimum_first_corner_returns=required, first_corner_write_ticks=windows,
                conflicts=[dict(tick=t, bank=b, updates=g) for (t, b), g in conflicts.items()],
                common_vector_adds=1, output_slots=outgoing, egress_buffer_peak=peak,
                reference_tiles=check_values(delayed, ready[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")


if __name__ == "__main__":
    main()
