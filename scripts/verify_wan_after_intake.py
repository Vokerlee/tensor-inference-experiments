"""Price a common compulsory landing before a Wan representation choice."""

import argparse
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

from verify_wan_common_physical_prefix import (
    BOUND, PARENT, continuation, event, first_fit, labelled, path_before, reached_prefix,
)
from wan_frame_observation_deadline import latest_arrival, make_model
from wan_joint_frame_window import physical_trace, place_intervals
from wan_prefix_size_policy import frame_bounds
from wan_window_reader_calendar import PORT, RAW_FRAME


RECORDS = PARENT.parent.parent / "2026-12-20-wan-common-physical-prefix"
COSTS = (0, 9, 18)
THRESHOLD = 3168


def first_landings(model, state, reveal):
    return {name: (after, finish, peak, backing)
            for after, finish, name, peak, backing in model.transitions(state, reveal)
            if name.startswith("arrive")}


def test_state(models, state, reveal, latest):
    menus = [first_landings(model, state, reveal) for model in models]
    assert menus[0] == menus[1]
    viable_alone = [{name for name, (after, finish, _, _) in menu.items() if bound(after) >= finish}
                    for menu, bound in zip(menus, latest, strict=True)]
    checked = []
    for name in sorted(viable_alone[0] & viable_alone[1]):
        after, finish, peak, backing = menus[0][name]
        slack = min(bound(after) - finish for bound in latest)
        landing = event(models[0], state, after, reveal, finish, name, peak, backing)
        checked.append(dict(state=state, after=after, landing=landing, slack=slack))
    return viable_alone, checked


def physical(models, predecessors, pick, latest, deadlines, cost):
    prefix = path_before(predecessors, pick["state"]) + [pick["landing"]]
    tails = [continuation(model, pick["after"], pick["landing"]["finish"] + cost, deadline, bound)
             for model, deadline, bound in zip(models, deadlines, latest, strict=True)]
    traces = [physical_trace(model, {"path": prefix + tail}) for model, tail in zip(models, tails, strict=True)]
    common, edges, shared_ids = labelled(*traces, 2 * len(prefix))
    for opposed in (False, True):
        pair = [first_fit(trace, model.capacity, opposed=opposed) for trace, model in zip(traces, models, strict=True)]
        if all(r["status"] == "feasible" for r in pair):
            assert all(pair[0]["addresses"][key] == pair[1]["addresses"][key] for key in shared_ids)
            address = dict(status="feasible", rule="opposed" if opposed else "upward", pair=pair)
            break
    else:
        address = place_intervals(common, models[0].capacity, 2000, conflicts=edges)
    return dict(pick=pick, prefix=prefix, tails=tails, allocation=address,
                finishes=[(tail or prefix)[-1]["finish"] for tail in tails])


def audit_horizon(models, frontier, predecessors, reveal, deadlines):
    latest = [latest_arrival(model, end) for model, end in zip(models, deadlines, strict=True)]
    intersections = []
    pre = []
    divergent = []
    for state in sorted(frontier):
        if not all(bound(state) >= reveal for bound in latest):
            continue
        pre.append(state)
        unilateral, shared = test_state(models, state, reveal, latest)
        assert all(unilateral)
        if not shared:
            divergent.append(dict(state=state, modes=[sorted(modes) for modes in unilateral]))
        intersections.extend(shared)
    intersections.sort(key=lambda pick: (-pick["slack"], pick["state"], pick["landing"]["name"]))
    paid = {}
    for cost in COSTS:
        feasible = [pick for pick in intersections if pick["slack"] >= cost]
        attempts = []
        for pick in feasible:
            check = physical(models, predecessors, pick, latest, deadlines, cost)
            attempts.append(check)
            if check["allocation"]["status"] == "feasible":
                break
        paid[cost] = dict(logical=len(feasible), logical_states=len({r["state"] for r in feasible}),
                          witness=bool(attempts and attempts[-1]["allocation"]["status"] == "feasible"),
                          attempts=attempts)
    # This is conditional on a separate observer that does not contend
    # with the serial intake, and can begin on the first input beat.
    overlap = {cost: sum(pick["slack"] >= max(0, cost - (RAW_FRAME // PORT)) for pick in intersections)
               for cost in COSTS}
    for bound in latest:
        bound.cache_clear()
    return dict(deadlines=deadlines, feasible_before_intake=len(pre), divergent=divergent,
                landings=intersections, paid=paid, independent_ingress=overlap)


def run(port):
    source = PARENT.read_bytes()
    archived = BOUND.read_bytes()
    saved = (RECORDS / f"port-{port}.json").read_bytes()
    hints = {row["preserved"]: row for row in json.loads(saved)["outcomes"]}
    cases = json.loads(decompress(source))["cases"]
    case = next(row for row in cases if row["read_port"] == port and row["triple_changed"])
    replacement = next(row for row in cases if row["read_port"] == port and not row["triple_changed"])
    bounds = frame_bounds(4)
    parent = json.loads(decompress(archived))["profiles"][str(port)]
    outcomes = []
    for row in parent:
        count = row["preserved"]
        if count < 2:
            continue
        reveal = row["reveal"]
        archive = row["archive"]
        sizes = [archive[k] for k in ("original", "replaced")]
        models = [make_model(case, sizes=vec) for vec in sizes]
        frontier, predecessors = reached_prefix(models[0], count, reveal)
        assert set(frontier) == {tuple(record["state"]) for record in row["rows"]}
        optimum = row["deadlines"]
        assert optimum == hints[count]["deadlines"]
        fixed = hints[count]["fixed_modes"]
        target = [tick + fixed["lower"] - 1 for tick in optimum]
        strict = audit_horizon(models, frontier, predecessors, reveal, optimum)
        assert strict["feasible_before_intake"] == row["summaries"]["exact"]["both"]
        beaten = audit_horizon(models, frontier, predecessors, reveal, target)
        labels = [size[count] for size in sizes]
        observed = [bounds[tuple(row["source"])][count] for row in (case, replacement)]
        assert [x["archived_size"] for x in observed] == labels
        separates = (observed[0]["bound"] <= THRESHOLD) != (observed[1]["bound"] <= THRESHOLD)
        print(port, count, [(name, [r["paid"][k]["logical"] for k in COSTS])
                             for name, r in (("ideal", strict), ("target", beaten))], flush=True)
        outcomes.append(dict(equal=count, reveal=reveal, capacity=case["capacity"],
                             fixed=fixed, observed_size=labels, exponent_observation=observed, threshold=THRESHOLD,
                             bound_separates=separates, ideal=strict, beat_fixed_lower_bound=beaten))
    return dict(input_sha256=sha256(source).hexdigest(),
                bound_sha256=sha256(archived).hexdigest(),
                physical_sha256=sha256(saved).hexdigest(), port=port, outcomes=outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read-port", type=int, choices=(32, 128), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.read_port), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
