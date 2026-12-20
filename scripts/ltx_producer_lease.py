"""Audit finite producer holds and identical-prefix ambiguity on LTX."""

import argparse
from hashlib import sha256
import gzip
from itertools import combinations_with_replacement
import json
from pathlib import Path

from check_result_release_contract import Traced, TraceFactory
from gradient_streamed_landing import exact_source, independent_source, make_calendar, prepare
from ltx_reversible_format_layers import GRADIENT, LINE, RAW, ROOT, SCRATCH, Sizes, calendar, ledger


SOURCE = ROOT / "reports/statistics/2026-12-20-ltx-reversible-format-layers/result.json.gz"
CAPACITY = 1792
BANDWIDTH = 4
SLOTS = (0, 16, 40, 72)
OBSERVATION_COST = 2


def leases(model, budget, bandwidth):
    granted = {}
    for i, panel in enumerate(model["stages"]):
        if not panel["capture"]:
            continue
        local, backing, encoding = panel["producer"]
        # The fenced publication has no competing older descriptors.
        # Its two stores can proceed concurrently after encoding.
        local_ticks = (local - panel["raw_read"]) // LINE
        backing_ticks = (backing + bandwidth - 1) // bandwidth
        duration = encoding + max(local_ticks, backing_ticks)
        if duration <= budget:
            granted[i] = duration
    return granted


def placement_pool(count):
    choices = tuple((name, remote) for name in ("raw", "exponent", "mirror", "mirror_exponent")
                    for remote in (False, True)) + (("split_rank", True),)
    for recipe in combinations_with_replacement(choices, count):
        yield from sorted({recipe, recipe[::-1]})


def exact_set(label):
    return frozenset((5,)) if label == "one" else frozenset(range(6))


def layout(signature, possible):
    selected = iter(signature)
    return tuple(next(selected) if i in possible else ("raw", False) for i in range(6))


def run(row, possible, recipe, budget, *, fixed=None, late_indices=None):
    placed = layout(recipe, possible)
    model = ledger(row, possible, "raw", False, BANDWIDTH, trace=True, placement=placed)
    allowed = leases(model, budget, BANDWIDTH)
    if fixed is not None:
        assert set(fixed) <= allowed.keys()
        allowed = {i: allowed[i] for i in fixed}
    requires_local = any(panel["capture"] and i not in allowed for i, panel in enumerate(model["stages"]))
    area = model["local"] + SCRATCH + (RAW if requires_local else 0)
    if area > CAPACITY:
        return None
    outcome = calendar(model, BANDWIDTH, leased_panels=allowed.keys(), measure_lease=True,
                       late_indices=late_indices)
    for i, duration in outcome["dwell"].items():
        assert duration <= allowed[i] <= budget
    return dict(area=area, lease=allowed, **outcome)


def relax_lease_selection(row, possible, recipe, budget):
    """Allow a fixed representation to decline an otherwise valid lease."""
    initial = run(row, possible, recipe, budget)
    model = ledger(row, possible, "raw", False, BANDWIDTH, trace=True, placement=layout(recipe, possible))
    grants = tuple(leases(model, budget, BANDWIDTH))
    subsets = {grants, ()}
    subsets.update(tuple(j for j in grants if j != removed) for removed in grants)
    candidates = [initial]
    candidates += [run(row, possible, recipe, budget, fixed=subset)
                   for subset in sorted(subsets) if subset != grants]
    return min((r for r in candidates if r is not None),
               key=lambda r: (r["finish"], r["early"], r["area"], tuple(r["lease"])), default=None)


def nominal(row, possible, recipe, external):
    placed = layout(recipe, possible)
    model = ledger(row, possible, "raw", False, BANDWIDTH, trace=True, placement=placed)
    total = model["reserved"] - (RAW if external else 0)
    if total > CAPACITY:
        return None
    return calendar(model, BANDWIDTH, producer_hold=external, measure_lease=True)


def evaluate(rows, contract):
    possible = exact_set(contract)
    ceiling = [Sizes(max(row[i].exponent for row in rows), max(row[i].rank for row in rows),
                     max(row[i].delta for row in rows)) for i in range(6)]
    costs = {}
    opt = {}
    for recipe in placement_pool(len(possible)):
        results = {budget: relax_lease_selection(ceiling, possible, recipe, budget) for budget in SLOTS}
        valid = {budget: record for budget, record in results.items() if record is not None}
        if valid:
            costs[recipe] = valid
    for budget in SLOTS:
        opt[budget] = min((recipe for recipe, table in costs.items() if budget in table),
                          key=lambda recipe: (costs[recipe][budget]["finish"], costs[recipe][budget]["early"], recipe))
    common = min((recipe for recipe, table in costs.items() if len(table) == len(SLOTS)),
                 key=lambda recipe: (
                     max(costs[recipe][budget]["finish"] - costs[opt[budget]][budget]["finish"] for budget in SLOTS),
                     sum(costs[recipe][budget]["finish"] for budget in SLOTS), recipe))
    infinite = {}
    for external in (False, True):
        controls = [(recipe, result) for recipe in costs
                    if (result := nominal(ceiling, possible, recipe, external)) is not None]
        infinite[external] = min(controls, key=lambda x: (x[1]["finish"], x[1]["early"], x[0]))

    cases = {}
    for budget in SLOTS:
        chosen = opt[budget]
        timed = results_on_rows(rows, possible, chosen, budget, costs[chosen][budget]["lease"],
                                overhead=OBSERVATION_COST)
        same = results_on_rows(rows, possible, common, budget, costs[common][budget]["lease"])
        cases[budget] = dict(oracle=chosen, guarded=timed, fixed=same,
                             chosen_bound=costs[chosen][budget], same_bound=costs[common][budget])
        print(contract, budget, "oracle", chosen, timed, "fixed", common, same, flush=True)

    # A before-dispatch advertisement may distinguish the short and
    # long lease. If the boundary is hidden, the choice must be the same.
    paired = []
    for early, late in ((16, 72), (0, 40)):
        common_pair = min((recipe for recipe, table in costs.items() if early in table and late in table),
                          key=lambda recipe: (max(costs[recipe][b]["finish"] - costs[opt[b]][b]["finish"]
                                           for b in (early, late)), recipe))
        paired.append(dict(short=early, long=late, common=common_pair,
                           bound_regret=[costs[common_pair][b]["finish"] - costs[opt[b]][b]["finish"]
                                         for b in (early, late)]))
    hidden_readers = {}
    if contract == "all":
        # Pick with knowledge of the producer lease, but before knowing
        # whether only panel 5 or the complete exact set will be read.
        for budget in SLOTS:
            menu = [r for r in costs if budget in costs[r]]
            hidden_solo, hidden_all = {}, {}
            for recipe in menu:
                reserve = costs[recipe][budget]["lease"]
                hidden_solo[recipe] = run(ceiling, possible, recipe, budget, fixed=reserve,
                                            late_indices=(5,))
                hidden_all[recipe] = run(ceiling, possible, recipe, budget, fixed=reserve,
                                           late_indices=tuple(sorted(possible)))
                assert hidden_solo[recipe]["prefix_sha256"] == hidden_all[recipe]["prefix_sha256"]
            one_oracle = min(row["finish"] for row in hidden_solo.values())
            all_oracle = min(row["finish"] for row in hidden_all.values())
            joint = min(menu, key=lambda recipe: (
                max(hidden_solo[recipe]["finish"] - one_oracle, hidden_all[recipe]["finish"] - all_oracle),
                hidden_solo[recipe]["finish"] + hidden_all[recipe]["finish"], recipe))
            fixed = costs[joint][budget]["lease"]
            hidden_readers[budget] = dict(recipe=joint,
                one=results_on_rows(rows, possible, joint, budget, fixed, late_indices=(5,)),
                all=results_on_rows(rows, possible, joint, budget, fixed, late_indices=tuple(sorted(possible))))
    return dict(contract=contract, common=common, count=len(costs), cases=cases, paired=paired,
                hidden_readers=hidden_readers,
                no_deadline={str(key): dict(recipe=value[0], **value[1]) for key, value in infinite.items()})


def results_on_rows(rows, possible, recipe, budget, granted, *, overhead=0, late_indices=None):
    outputs = [run(row, possible, recipe, budget, fixed=granted, late_indices=late_indices) for row in rows]
    assert all(r is not None for r in outputs)
    return dict(early=overhead + sum(r["early"] for r in outputs) / len(rows),
                finish=overhead + sum(r["finish"] for r in outputs) / len(rows),
                max_area=max(r["area"] for r in outputs))


def worst_capture(factory, record):
    tasks = factory.cal.tasks
    starts, ends = factory.cal.traces[record["policy"]]
    captures = [i for i, task in enumerate(tasks) if task[2] == "capture_first"]
    encodes = [i for i, task in enumerate(tasks) if task[2] == "encode_or_raw"]
    if not captures:
        return [], None
    held = [ends[end] - starts[begin] for begin, end in zip(captures, encodes, strict=True)]
    i = max(range(len(held)), key=held.__getitem__)
    blockers = []
    for step in range(captures[i], encodes[i] + 1):
        port, length, name, preds = tasks[step]
        ready = max((ends[p] for p in preds), default=0)
        if length == 0 or ready == starts[step]:
            continue
        overlap = [(other[2], max(ready, starts[j]), min(starts[step], ends[j]))
                   for j, other in enumerate(tasks)
                   if other[0] == port and other[1] and starts[j] < starts[step] and ends[j] > ready]
        blockers.append(dict(command=name, wait=starts[step] - ready, occupied=overlap))
    return held, dict(packet=i, start=starts[captures[i]], end=ends[encodes[i]], blockers=blockers)


def exact_gradient_control():
    """Measure how long the independently captured raw stage stays live."""
    archive = json.loads(gzip.decompress(GRADIENT.read_bytes()))
    primary = archive["cases"][0]
    recreated, _ = exact_source([primary["offset"]])
    independent, _ = independent_source()
    cases = []
    for case, source in ((primary, recreated[0]), (archive["cases"][-1], independent)):
        reference = next(w["best_shared"] for w in case["widths"] if w["width"] == 512)
        prepared = prepare(source, line_bytes=512, across_panels=True)
        options = {}
        for slots in (1, 2):
            rows = {}
            for mode, fenced, chunk in ((None, False, None), ("whole", False, None),
                                        ("halves", False, None), ("halves", True, None),
                                        (None, False, 4096), ("halves", False, 4096),
                                        ("halves", True, 4096)):
                factory = TraceFactory(Traced)
                record = make_calendar(source, prepared, "K-major", 4, True, slots, "slab",
                                       line_bytes=512, ordered_lines=True, control_ticks=1,
                                       directory=False, carry_byte=True, calendar_type=factory,
                                       early_reuse=mode, owner_before_capture=fenced, rhs_chunk=chunk)
                if slots == 2 and mode is None and chunk is None:
                    assert record["completions_sha256"] == reference["completions_sha256"]
                for key in ("fc2_issue", "fc2_result", "gradient_operand_stage", "gradient_issue",
                            "gradient_return", "fc2_rhs_stage", "gradient_rhs_stage"):
                    assert record["bytes"][key] == reference["bytes"][key]
                held, worst = worst_capture(factory, record)
                label = "halves_owner_ready" if fenced else mode or "append"
                if chunk:
                    label += "_chunked"
                rows[label] = dict(finish=record["finish"], leases=len(held), max_hold=max(held, default=0),
                                   worst=worst, by_budget={b: sum(t <= b for t in held) for b in SLOTS})
            best = {b: min((item for item in rows.items() if item[1]["max_hold"] <= b),
                           key=lambda item: item[1]["finish"])[0] for b in SLOTS}
            options[slots] = dict(options=rows, best_by_budget=best)
        cases.append(dict(label=case["offset"], slots=options))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = gzip.decompress(SOURCE.read_bytes())
    original = json.loads(prior)
    cells = [Sizes(**record) for record in original["codecs"]]
    rows = [cells[i:i+6] for i in range(0, len(cells), 6)]
    assert len(rows) == 320 and all(len(row) == 6 for row in rows)
    # Charge the chosen dispatch two serial control ticks.
    # The fixed recipe can omit that format-selection cost.
    results = [evaluate(rows, label) for label in ("one", "all")]
    args.output.write_text(json.dumps(dict(parent=sha256(prior).hexdigest(),
                                           capacity=CAPACITY, bandwidth=BANDWIDTH,
                                           observation_ticks=OBSERVATION_COST, results=results,
                                           gradient=exact_gradient_control()),
                                      separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
