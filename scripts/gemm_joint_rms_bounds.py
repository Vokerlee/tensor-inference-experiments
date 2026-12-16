"""Use shared signed moments for joint Euclidean RMS certificates."""

import argparse
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile

from conv_budgeted_issues import round_group, weights
from conv_credit_cycle_bound import ROOT
from conv_lattice_promotion import raw_integer, source_arrays
from conv_shared_join import box_rows, cohort_inputs, group_ranges
from gemm_dual_receiver import CANONICAL, best, build, predicate
from gemm_heterogeneous_receiver import load_inputs as receiver_inputs, menus, projected_budget
from gemm_rms_periodic import numerics
from streamed_rms_receiver import residual


PROTOCOL = ROOT / "data/gemm-joint-rms-bounds-20261216/protocol.json"
HADAMARD = ((1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1))
VARIANTS = ("axis", "reference", "rotated_error", "diameter", "coarse_joint", "fine_axis", "fine_joint")


def load_inputs(raw):
    spec = json.loads(raw)
    inherited = (ROOT / spec["parent_protocol"]).read_bytes()
    assert sha256(inherited).hexdigest() == spec["parent_protocol_sha256"]
    receiver, parent, numeric = receiver_inputs(inherited)
    evidence = ROOT / spec["parent_evidence"]
    assert sha256(evidence.read_bytes()).hexdigest() == spec["parent_evidence_sha256"]
    with ZipFile(evidence) as archive:
        old = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    assert old["protocol_sha256"] == spec["parent_protocol_sha256"]
    return spec, receiver, parent, numeric, old


@lru_cache(maxsize=32)
def group_geometry(kernel, lanes):
    columns = list(zip(*kernel, strict=True))
    result = []
    for i in range(0, len(columns), lanes):
        panel = columns[i:i + lanes]
        norms = [sum(x * x for x in col) for col in panel]
        diam = max((sum((x - y)**2 for x, y in zip(a, b, strict=True)) for a, b in combinations(panel, 2)),
                   default=0)
        result.append((min(norms), max(norms), diam))
    return tuple(result)


def magnitude(intervals):
    return sum(max(-lo, hi)**2 for lo, hi in intervals)


def floor(intervals):
    return sum(max(lo, -hi, 0)**2 for lo, hi in intervals)


def norm_upper(rows, geometry, lanes):
    total = 0
    for row in rows:
        costs, weights_ = [], []
        for i, (low, high, width) in enumerate(geometry):
            part = row[lanes * i:lanes * (i + 1)]
            pos = sum(max(x, 0) for x in part)
            neg = sum(max(-x, 0) for x in part)
            if pos + neg == 0:
                continue
            costs.append(pos * neg * width + abs(pos - neg) * (max(pos, neg) * high - min(pos, neg) * low))
            weights_.append(1 << (pos + neg - 1).bit_length())
        equally = len(costs) * sum(costs)
        weighted = sum(weights_) * sum(-(-u // w) for u, w in zip(costs, weights_, strict=True))
        total += min(equally, weighted)
    # Squared factor four for the doubled product lattice, and four
    # more to use the same integer units as the rotated certificate.
    return 16 * total


def shifted(box, values):
    return tuple((a + v, b + v) for (a, b), v in zip(box, values, strict=True))


def tile_bounds(tiles, captures, source, bits, numeric, fine):
    channels = len(source["weights"]) // source["outputs"]
    assert source["outputs"] == 4
    kernel = tuple(tuple(source["weights"][o * channels + c][4] for c in range(channels)) for o in range(4))
    folded = tuple(tuple(sum(w * x for w, x in zip(row, col, strict=True)) for col in zip(*kernel, strict=True))
                   for row in HADAMARD)
    coarse = numeric["range_lanes"]
    original_by_fine = group_ranges(kernel, fine)
    folded_by_lanes = {lanes: group_ranges(folded, lanes) for lanes in (coarse, fine)}
    by_lanes = {lanes: group_geometry(kernel, lanes) for lanes in (coarse, fine)}
    positions = numeric["gemm_positions"]
    bounds = []
    for tile, source_words in zip(tiles, captures, strict=True):
        input_ = source_arrays(source_words)
        rows = [tuple(raw_integer(lane[p]) << 17 for lane in input_) for p in positions]
        errors = [round_group(row, bits)[1] for row in rows]
        bias = residual(source_words, positions, 4, numeric["residual_multiplier"])
        rotor_bias = tuple(sum(coeff[o] * bias[o * len(positions) + i] for o in range(4))
                           for coeff in HADAMARD for i in range(len(positions)))
        axis = (4 * floor(tile.box), 4 * magnitude(tile.errors[-1]))
        fine_axis = (4 * floor(shifted(box_rows(rows, original_by_fine, fine), bias)),
                     4 * magnitude(box_rows(errors, original_by_fine, fine)))
        rotated = {
            lanes: (floor(shifted(box_rows(rows, ranges, lanes), rotor_bias)),
                    magnitude(box_rows(errors, ranges, lanes))) for lanes, ranges in folded_by_lanes.items()
        }
        norms = {lanes: norm_upper(errors, geometry, lanes) for lanes, geometry in by_lanes.items()}
        coarse_joint = max(axis[0], rotated[coarse][0]), min(axis[1], rotated[coarse][1], norms[coarse])
        bounds.append(dict(
            axis=axis, reference=(max(axis[0], rotated[coarse][0]), axis[1]),
            rotated_error=(axis[0], min(axis[1], rotated[coarse][1])),
            diameter=(axis[0], min(axis[1], norms[coarse])), coarse_joint=coarse_joint, fine_axis=fine_axis,
            fine_joint=(max(coarse_joint[0], fine_axis[0], rotated[fine][0]),
                        min(coarse_joint[1], fine_axis[1], rotated[fine][1], norms[fine])),
        ))
    return bounds


def state(rows, method, epsilon, k):
    gain = 4 * k * k - 1
    return 4 * gain * epsilon, [gain * tile[method][0] for tile in rows], [
        4 * k**4 * tile[method][1] for tile in rows
    ]


def terminal_masks(budget):
    initial, energy, errors = budget
    cap = initial + sum(energy)
    return [mask for mask in range(16) if sum(e for i, e in enumerate(errors) if mask & (1 << i)) <= cap]


def prepare(spec, receiver, parent, numeric, old):
    cohorts = []
    for (_, n, group, _, _, captures, _), saved in zip(cohort_inputs(numeric), old["cohorts"], strict=True):
        assert (group["keys"], group["family"]) == (saved["keys"], saved["family"])
        source = dict(captures=captures, outputs=n["active_outputs"],
                      weights=weights(n["channels_per_band"], n["active_outputs"], group["family"]))
        cases = []
        for bits, inherited in zip(parent["widths"], saved["cases"], strict=True):
            assert bits == inherited["bits"]
            original, eps = numerics(source, numeric, bits)
            bounds = tile_bounds(original, captures, source, bits, numeric, spec["fine_group_lanes"])
            budgets = {method: state(bounds, method, sum(eps), parent["tolerance_denominator"]) for method in VARIANTS}
            useful = {method: terminal_masks(value) for method, value in budgets.items()}
            proj = projected_budget(inherited["boxes"], 1, 1 << receiver["projection_epsilon_power"],
                                    receiver["projection_tolerance_denominator"])
            legal = {method: menus(value, proj, proj)[0]["directional"]
                     for method, value in budgets.items() if method in ("axis", "coarse_joint", "fine_joint")}
            assert list(map(list, legal["axis"])) == inherited["menus"]["directional"]
            cases.append(dict(bits=bits, bounds=bounds, terminal=useful, menus=legal))
        cohorts.append(dict(keys=group["keys"], family=group["family"], cases=cases))
    return cohorts


def time_cases(spec, receiver, parent, old, numerical, frames):
    inherited, = (setting for setting in old["hardware"] if setting["slots"][0] == frames)
    slots = inherited["slots"]
    cases = [case for group in numerical for case in group["cases"]]
    coarse_fee = receiver["extra_directional_ticks"]
    fine_fee = spec["fine_extra_observer_ticks"]
    policies = {
        "axis": ("axis", "equal"),
        "coarse_joint": ("coarse_joint", "equal"),
        "fine_joint": ("fine_joint", "equal"),
        "coarse_priced": ("coarse_joint", "coarse_price"),
        "fine_priced": ("fine_joint", "fine_price"),
    }
    used = {"equal": "fine_joint", "coarse_price": "coarse_joint", "fine_price": "fine_joint"}
    timing_parents, rows = {}, {}
    for name, increment in (("equal", 0), ("coarse_price", coarse_fee), ("fine_price", fine_fee)):
        timing = dict(parent, service=dict(parent["service"], observation=parent["service"]["observation"] + increment))
        timing_parents[name] = timing
        existing = {} if name == "fine_price" else {tuple(row["action"]): row for row in inherited[
            "equal_cost" if name == "equal" else "priced"
        ]}
        actions = sorted({tuple(action) for case in cases for action in case["menus"][used[name]]})
        rows[name] = {action: existing[action] if action in existing else build(action, slots, timing, receiver)
                      for action in actions}
    for case in cases:
        case["timing"] = {}
        for cal in parent["replay"]["calendars"]:
            case["timing"][cal] = {name: best(
                [(tuple(choice), CANONICAL) for choice in case["menus"][menu]], rows[cost],
                slots, cal, receiver, timing_parents[cost],
            ) for name, (menu, cost) in policies.items()}
    return dict(slots=slots, grids={kind: list(table.values()) for kind, table in rows.items()},
                comparison=[case["timing"] for case in cases])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    spec, receiver, parent, numeric, old = load_inputs(raw)
    identifier = sha256(raw).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.frames is None:
        path = args.output / "numerical.json.gz"
        result = dict(protocol_sha256=identifier, cohorts=prepare(spec, receiver, parent, numeric, old))
    else:
        saved = json.loads(gzip.decompress((args.output / "numerical.json.gz").read_bytes()))
        assert saved["protocol_sha256"] == identifier
        path = args.output / f"frames-{args.frames}.json.gz"
        result = dict(protocol_sha256=identifier,
                      **time_cases(spec, receiver, parent, old, saved["cohorts"], args.frames))
    with path.open("xb") as target:
        target.write(gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"completed": path.name}), flush=True)


if __name__ == "__main__":
    main()
