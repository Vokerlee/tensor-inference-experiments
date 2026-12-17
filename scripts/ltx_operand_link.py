"""Use both hardware lowerings' prepared operand arrivals to stress link placement."""

from itertools import product

from learned_protected_cohorts import brief
from ltx_banked_lowering_schedule import MODES, load
from ltx_inverse_capacity_replay import anchors, feeder
from inverse_state_schedule import RASTER
from operand_link_reservation import Operand, UNIT, WIDE_HALF, occupy, replay, slot_controls


def trace(mode, channels, mask):
    planes = (0,) if mode == MODES[0] else RASTER
    plan = feeder(mode, channels, mask, planes, False)
    assert plan is not None
    prepared = sorted(plan["ready"].items(), key=lambda row: (row[1], row[0]))
    assert len(prepared) >= 8
    # Compare one eight-operand link segment with the true relative
    # release spacing at this boundary. This is not a full convolution.
    return prepared[:8]


def deadlines(releases, bandwidth, aligned, ticks):
    capacity = bandwidth // UNIT
    wide = occupy(WIDE_HALF, capacity, aligned)
    pointer = matrix = 0
    issue = []
    for when in releases:
        pointer = max(pointer, when * capacity)
        half_times = []
        for _ in range(2):
            pointer += wide
            start = max(matrix, -(-pointer // capacity))
            matrix = start + ticks
            half_times.append(start)
        issue.append(tuple(half_times))
    return issue, matrix


def transport():
    ledger, _, digest = load()
    rows = []
    for operator, region, channels, _, mask in anchors(ledger):
        for lowering, location, bandwidth in product(MODES, ("prepared", "resident"), (128, 256)):
            original = trace(lowering, channels, mask)
            opening = original[0][1]
            releases = [stamp - opening if location == "prepared" else 0 for _, stamp in original]
            for aligned, sideband in ((False, False), (True, True)):
                reserve, bound = deadlines(releases, bandwidth, aligned, 1)
                for delay, parity in product((1, 4), (0, 1)):
                    # These are imposed transport outcomes. The shapes
                    # and bank release times are captured; this mask does
                    # not test the neural network after mixed encoding.
                    ops = tuple(Operand(when, when, left, right, when + delay, (i % 3) != parity)
                                for i, (when, (left, right)) in enumerate(zip(releases, reserve, strict=True)))
                    outputs = {}
                    for policy in ("wide", "post", "wait", "eager", "cutoff"):
                        cost = replay(ops, bandwidth, policy, 1, aligned=aligned, sideband=sideband)
                        last = 0
                        for ready in cost["arrivals"]:
                            for stamp in ready:
                                last = max(last, stamp) + 1
                        assert last <= bound
                        outputs[policy] = brief(cost)
                        outputs[policy].pop("arrivals")
                        outputs[policy]["matrix"] = last
                    rows.append(dict(operator=operator, region=region, lowering=lowering, arrivals=location,
                                     bytes_per_tick=bandwidth, aligned=aligned, sideband=sideband,
                                     report_delay=delay, rejected_mod3=parity, release_ticks=releases,
                                     wide_deadline=bound, results=outputs))
    assert len(rows) == 960
    return dict(prepared_source=digest, slot_controls=slot_controls(), segments=rows)
