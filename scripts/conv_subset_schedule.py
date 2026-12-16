"""Price non-prefix masks certified by additive receiver support bounds."""

import argparse
import gzip
import json
from pathlib import Path

from conv_receiver_energy import PROTOCOL as ENERGY_PROTOCOL
from conv_receiver_energy import ceil_root, dot
from conv_receiver_energy import inputs as energy_inputs
from conv_receiver_energy import prepare
from conv_receiver_schedule import PROTOCOL as SCHEDULE_PROTOCOL
from conv_receiver_schedule import ROOT, frozen, inputs, packet_plan
from conv_supported_release_service import plane_order
from conv_timed_mask_search import resources, search_options, simulate, timed_packets


PROTOCOL = ROOT / "data/conv-subset-schedule-20261216/protocol.json"


def cases():
    study = json.loads(PROTOCOL.read_bytes())
    frozen(SCHEDULE_PROTOCOL.relative_to(ROOT), study["schedule_protocol_sha256"])
    frozen(ENERGY_PROTOCOL.relative_to(ROOT), study["energy_protocol_sha256"])
    spec, link, rates, cohorts = inputs()
    _, source, native, captures = energy_inputs()
    by_id = {(tuple(row["key"]), row["family"], row["bits"], row["path"]): row for row in native}
    for label, family, rate, scope, mode in study["settings"]:
        setup = dict(cohort=(label, family), rate=rates[rate], result_bytes=study["result_bytes"],
                     receiver=scope, mode=mode, policy="charged")
        group = cohorts[label, family]
        path = "im2col" if mode == "direct" else "winograd"
        operands = [(captures[tuple(row["key"])], by_id[tuple(row["key"]), family, row["bits"], path])
                    for row in group]
        yield setup, group, operands, source["active_outputs"], spec, link, study


def indices(mask):
    return [j for j in range(mask.bit_length()) if mask & (1 << j)]


def masks_from_packets(packets):
    return sum(1 << j for j in packets)


def constraint_rows(raw, archived, outputs, scope, denominator):
    matrices, _, errors = prepare(raw, archived["family"], outputs, archived["bits"], archived["path"])
    packets = []
    for matrix, e in zip(matrices, errors, strict=True):
        if scope == "contrast":
            matrix = [[a - b for a, b in zip(left, right, strict=True)]
                      for left, right in zip(matrix[::2], matrix[1::2], strict=True)]
        energy = dot(e, e)
        packets.append([ceil_root(energy * dot(row, row)) for row in matrix])
    tolerance = archived["amplitude"] // denominator
    limits = [tolerance] * len(packets[0])
    if scope == "relu":
        limits = [tolerance + max(0, -ref) for ref in archived["reference"]]
    return packets, limits


def components(packets):
    """Split packet choices that never have a common receiving constraint."""
    trails = {}
    groups = []
    for j, lines in enumerate(packets):
        linked = {trails[i] for i, cost in enumerate(lines) if cost and i in trails}
        if linked:
            first = min(linked)
            groups[first].extend([j])
            for old in linked - {first}:
                groups[first].extend(groups[old])
                groups[old].clear()
            trails = {i: first if label in linked else label for i, label in trails.items()}
        else:
            first = len(groups)
            groups.append([j])
        trails.update({i: first for i, cost in enumerate(lines) if cost})
    return sorted(sorted(group) for group in groups if group)


def assemble(marked, number, count, burden, mask, early, late):
    if number not in marked:
        marked[number] = [count, (burden, mask), early, late]
        return
    row = marked[number]
    row[0] += count
    row[1] = min(row[1], (burden, mask))
    row[2] = min(row[2], early)
    row[3] = max(row[3], late)


def catalog_component(group, packets, limits):
    rows = sorted({i for j in group for i, value in enumerate(packets[j]) if value})
    costs = [(j, tuple(packets[j][i] for i in rows)) for j in group]
    marked = {}

    def visit(cursor, remaining, chosen, count, burden):
        if cursor == len(costs):
            assemble(marked, count, 1, burden, chosen, chosen, chosen)
            return
        j, cost = costs[cursor]
        visit(cursor + 1, remaining, chosen, count, burden)
        residual = tuple(a - b for a, b in zip(remaining, cost, strict=True))
        if all(value >= 0 for value in residual):
            visit(cursor + 1, residual, chosen | (1 << j), count + 1, burden + sum(cost))

    visit(0, tuple(limits[i] for i in rows), 0, 0, 0)
    return marked


def catalog(packets, limits, groups):
    counts = {0: [1, (0, 0), 0, 0]}
    for group in groups:
        part = catalog_component(group, packets, limits)
        peered = {}
        for n, (cn, (bn, mn), en, ln) in counts.items():
            for m, (cm, (bm, mm), em, lm) in part.items():
                assemble(peered, n + m, cn * cm, bn + bm, mn | mm, en | em, ln | lm)
        counts = peered
    return counts


def bound(packets, limits, chosen):
    return all(sum(packets[j][i] for j in indices(chosen)) <= limit for i, limit in enumerate(limits))


def timed_floor(setup, spec, mask):
    (row,) = packet_plan(setup["mode"], indices(mask))[0]["plans"].values()
    durations = row["duration"]
    if setup["mode"] != "direct":
        durations = [durations[j] for j in plane_order("site_first")]
    return timed_packets(durations, setup["rate"], spec["token_ticks"])


def run(setup, group, operands, outputs, spec, link, study):
    options, numerical, longest, fullest = [], [], [], []
    path = "im2col" if setup["mode"] == "direct" else "winograd"
    scope = setup["receiver"]
    denominator = spec["tolerance_denominator"]
    for row, (raw, previous) in zip(group, operands, strict=True):
        packets, limits = constraint_rows(raw, previous, outputs, scope, denominator)
        groups = components(packets)
        records = catalog(packets, limits, groups)
        possible = {mask for _, (_, low_cost), early, late in records.values()
                    for mask in (low_cost, early, late)}
        baseline = []
        order = row[path]["order"]
        for p, stage in enumerate(row[path]["stages"]):
            mask = masks_from_packets(order[:p])
            eligible = bound(packets, limits, mask)
            assert eligible == (stage[scope][1] * denominator <= row["amplitude"])
            if eligible:
                baseline.append(mask)
        longest.append(baseline[-1])
        fullest.append(records[max(records)][1][1])
        possible.update(baseline)
        assert all(bound(packets, limits, mask) for mask in possible)
        options.append({mask: timed_floor(setup, spec, mask) for mask in sorted(possible)})
        numerical.append(dict(counts=[records[p][0] for p in range(max(records) + 1)],
                              components=groups, longest=baseline[-1], fullest=fullest[-1]))

    def evaluate_choice(pattern):
        record = simulate(setup, group, spec, link, study["calendar"], masks=[indices(mask) for mask in pattern])
        record["prefixes"] = pattern
        return record

    seeds = [tuple(0 for _ in group), tuple(longest), tuple(fullest)]
    saved = search_options(setup, group, spec, study, options, seeds, evaluate_choice, int.bit_count)
    saved["numerical"] = numerical
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arg = parser.parse_args()
    saved = []
    for args in cases():
        saved.append(run(*args))
        print(json.dumps({"setup": saved[-1]["setup"], "tested": len(saved[-1]["tested"])}), flush=True)
    arg.output.mkdir(parents=True, exist_ok=False)
    (arg.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps({"cases": saved}, sort_keys=True).encode(), mtime=0))


if __name__ == "__main__":
    main()
