"""Move reference observations before commitment and check source availability."""

import argparse
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from zipfile import ZipFile

from conv_budgeted_issues import weights
from conv_credit_cycle_bound import ROOT, encode
from conv_shared_join import cohort_inputs
from gemm_rms_periodic import numerics, schedule
from gemm_rms_periodic_program import compile_stream
from gemm_rms_wide_observation import PAIRS, load_inputs as load_wide
from streamed_rms_receiver import observed_moments


PROTOCOL = ROOT / "data/gemm-rms-observation-order-20261216/protocol.json"
CANONICAL = tuple(range(4))
ORDERS = tuple(permutations(CANONICAL))
PAIR_ID = {pair: i for i, pair in enumerate(PAIRS)}


def load_inputs(raw):
    spec = json.loads(raw)
    wide_protocol = (ROOT / spec["parent_protocol"]).read_bytes()
    assert sha256(wide_protocol).hexdigest() == spec["parent_protocol_sha256"]
    wide, parent, _ = load_wide(wide_protocol)
    archive_path = ROOT / spec["parent_evidence"]
    assert sha256(archive_path.read_bytes()).hexdigest() == spec["parent_evidence_sha256"]
    with ZipFile(archive_path) as archive:
        old = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    assert old["protocol_sha256"] == spec["parent_protocol_sha256"]
    return spec, wide, parent, old


def admits(demand, credit, budget, mask, observed, order, early=0):
    balance = budget + sum(credit[i] for i in CANONICAL if early & (1 << i))
    for i in order:
        bit = 1 << i
        if (observed ^ early) & bit:
            balance += credit[i]
        if mask & bit:
            balance -= demand[i]
            if balance < 0:
                return False
    return True


def physical(mask, order):
    return sum(1 << position for position, tile in enumerate(order) if mask & (1 << tile))


def menus(tiles, epsilon, k, previous):
    moments = [observed_moments(tile) for tile in tiles]
    demand = [4 * k**4 * alternatives[-1][0] for _, alternatives in moments]
    credit = [(4 * k * k - 1) * lower for lower, _ in moments]
    budget = (4 * k * k - 1) * epsilon
    fixed = previous["allowed"]["prefix"]
    reordered = {}
    scans = []
    for index in previous["allowed"]["terminal"]:
        mask, observed = PAIRS[index]
        assert admits(demand, credit, budget, mask, observed, CANONICAL) == (index in fixed)
        for order in ORDERS:
            if not admits(demand, credit, budget, mask, observed, order):
                continue
            row = PAIR_ID[physical(mask, order), physical(observed, order)]
            reordered.setdefault(row, order)
        donors = observed ^ mask
        for early in range(1, 16):
            if early & donors == early and admits(demand, credit, budget, mask, observed, CANONICAL, early):
                scans.append((mask, observed, early))
    return dict(fixed=fixed, reordered=sorted(reordered.items()), scans=scans)


def repeat_value(values, i, period):
    wrap, slot = divmod(i, len(values))
    return values[slot] + wrap * period


def producer_ceiling(row, witness, order, state, timing, backing):
    early = row.get("early", 0)
    donor_labels = [i for i in CANONICAL if early & (1 << i)]
    program = compile_stream(row["mask"], state, 1, timing, row["observed"], early)
    frame_size = len(program.events)
    reads = [(i, event.duration) for i, event in enumerate(program.events) if event.kind in ("read", "scan_read")]
    labels = donor_labels + list(order)
    assert len(labels) == len(reads)
    starts = witness["starts"]
    count, period = witness["patterns"], witness["period"]
    assert len(starts) == frame_size * count
    needs, freed = [], []
    for group in range(count):
        begin = group * frame_size
        readings = [(starts[begin + t], duration) for t, duration in reads]
        needs.append(tuple(min(start for j, (start, _) in zip(labels, readings, strict=True) if j == i)
                           for i in CANONICAL))
        freed.append(max(start + duration for start, duration in readings))
    result = {}
    for depth in backing:
        ceiling = Fraction(period, 4 * count)
        for group, row_deadlines in enumerate(needs):
            for earlier in range(group - count + 1, group + 1):
                released = repeat_value(freed, earlier - depth, period)
                for tile, deadline in enumerate(row_deadlines):
                    ceiling = min(ceiling, Fraction(deadline - released, 4 * (group - earlier) + tile + 1))
        result[str(depth)] = encode(ceiling) if ceiling >= 0 else None
    return result


def optimum(choices, calendar, state, timing, backing):
    lower = min(max(row["link"], Fraction(*row["ratio"])) for row, _ in choices)
    found = []
    for row, order in choices:
        witness = row["witness"][calendar]
        if witness is not None:
            period = Fraction(witness["period"], witness["patterns"])
            identity = (row["mask"], row["observed"], row.get("early", 0), order)
            moved = int(order != CANONICAL) + identity[2].bit_count()
            found.append((period, moved, identity, row))
    if not found:
        return dict(lower=encode(lower), attained=None, action=None, source=None)
    time, _, action, row = min(found, key=lambda x: x[:3])
    assert time >= lower
    return dict(lower=encode(lower), attained=encode(time), action=action,
                source=producer_ceiling(row, row["witness"][calendar], action[-1], state, timing, backing))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    spec, _, parent, old = load_inputs(raw)
    numeric = json.loads((ROOT / parent["numerical_protocol"]).read_bytes())
    cohorts = []
    scan_actions = set()
    for (_, n, group, _, _, captures, _), previous in zip(cohort_inputs(numeric), old["cohorts"], strict=True):
        assert (group["keys"], group["family"]) == (previous["keys"], previous["family"])
        source = dict(captures=captures, outputs=n["active_outputs"],
                      weights=weights(n["channels_per_band"], n["active_outputs"], group["family"]))
        cases = []
        for bits, reference in zip(parent["widths"], previous["cases"], strict=True):
            assert bits == reference["bits"]
            tiles, epsilons = numerics(source, numeric, bits)
            options = menus(tiles, sum(epsilons), parent["tolerance_denominator"], reference)
            scan_actions.update(options["scans"])
            cases.append(dict(bits=bits, menus=options, timing=[]))
        cohorts.append(dict(keys=group["keys"], family=group["family"], cases=cases))
    hardware = []
    for entry in old["hardware"]:
        state = entry["setting"]
        timing = dict(parent, service=dict(parent["service"], observation=entry["fee"]))
        scans = {key: dict(schedule(key[0], state, timing, key[1], key[2]), observed=key[1], early=key[2])
                 for key in sorted(scan_actions)}
        hardware.append(dict(setting=state, fee=entry["fee"], scans=list(scans.values())))
        rows = entry["rows"]
        for group in cohorts:
            for case in group["cases"]:
                options = case["menus"]
                fixed = [(rows[i], CANONICAL) for i in options["fixed"]]
                reordered = [(rows[i], order) for i, order in options["reordered"]]
                read_ahead = fixed + [(scans[key], CANONICAL) for key in options["scans"]]
                policies = dict(fixed=fixed, reordered=reordered, read_ahead=read_ahead)
                case["timing"].append({calendar: {name: optimum(items, calendar, state, timing,
                                                              spec["backing_source_frames"])
                                                 for name, items in policies.items()}
                                       for calendar in parent["replay"]["calendars"]})
    counts = dict(new_scan_actions=len(scan_actions), scan_timing_graphs=len(scan_actions) * len(hardware))
    result = dict(protocol_sha256=sha256(raw).hexdigest(), hardware=hardware, cohorts=cohorts, counts=counts)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0))
    print(json.dumps(counts, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
