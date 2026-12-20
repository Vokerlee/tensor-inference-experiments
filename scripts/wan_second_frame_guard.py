"""Price a deferred Wan decision and test its fixed-slot safety envelope."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from wan_frame_observation_deadline import GatedPacking, PARENT, latest_arrival, make_model
from wan_joint_frame_window import physical_trace, place_intervals
from wan_prefix_size_policy import TRAINING, follow, frame_bounds, verify_fixed
from wan_window_reader_calendar import FRAMES, PORT, RAW_FRAME, graph


ROOT = Path(__file__).resolve().parents[1]
DEADLINES = ROOT / "reports/statistics/2026-12-20-wan-frame-observation-deadline/deadlines.json.gz"
PRICE = 9
THRESHOLD = 3168


def fixed_slots(case, recipe, slots, *, sizes=None, first=PRICE, second=PRICE):
    model = make_model(case, placement=tuple(recipe["frames"]), sizes=sizes)
    trace = follow(model, recipe, second, after_landing=2, first_observer_ticks=first)
    if trace["feasible"]:
        trace["fixed_addresses"] = verify_fixed(model, trace, slots)
    return trace


def oversize_reserve(case, recipe, slots, prefix):
    """Check all sizes below a rectangular upper bound using its largest corner."""
    targets = [i for i, placement in enumerate(recipe["frames"]) if i >= 2 and placement == "pack"]
    size = list(case["packed_frame_bytes"])
    base = max(size[i] for i in targets)
    size[:2] = prefix
    fixed = {slot["buffer"]: slot["address"] for slot in slots[:2]}
    rows = []
    for ceiling in range(base, RAW_FRAME + PORT, PORT):
        for i in targets:
            size[i] = ceiling
        trace = fixed_slots(case, recipe, slots, sizes=size)
        row = dict(ceiling=ceiling, sizes=list(size), finish=trace.get("finish"),
                   failed_at=trace.get("failed_at"), addresses=trace.get("fixed_addresses"))
        rows.append(row)
        if not trace["feasible"]:
            break
        model = make_model(case, placement=tuple(recipe["frames"]), sizes=size)
        allocation = place_intervals(physical_trace(model, trace), case["capacity"], fixed=fixed)
        row["reallocated"] = allocation
        if allocation["status"] != "feasible":
            break
        assert verify_fixed(model, trace, allocation["intervals"])["fits"]
    return rows


def hopeful_rescue(model, checkpoint, oracle):
    if not checkpoint["feasible"]:
        return None
    low = max(checkpoint["time"], oracle)
    high = oracle + 2 * model.pitch
    best = None
    while low <= high:
        limit = (low + high) // 2
        if latest_arrival(model, limit)(checkpoint["state"]) >= checkpoint["time"]:
            best = limit
            high = limit - 1
        else:
            low = limit + 1
    return best


def suffix_controls(good, weak, recipes):
    fast, slots = recipes[0]
    rows = []
    for preserved in (1, 2):
        sizes = good["packed_frame_bytes"][:preserved] + weak["packed_frame_bytes"][preserved:]
        model = make_model(good, sizes=sizes)
        oracle = model.solve()["finish"]
        early = make_model(good, placement=tuple(fast["frames"]), sizes=sizes)
        checkpoint = follow(early, fast, PRICE, after_landing=2, first_observer_ticks=PRICE,
                            stop_after=preserved + 1)
        trace = fixed_slots(good, fast, slots, sizes=sizes)
        static = fixed_slots(good, *recipes[1], sizes=sizes)
        rows.append(dict(preserved=preserved, sizes=sizes, oracle=oracle, fast=trace,
                         checkpoint=checkpoint, optimistic_rescue=hopeful_rescue(model, checkpoint, oracle),
                         static=static))
    return rows


def compiled_pair(fast, slow, weak):
    original = fast["addresses"]["intervals"]
    prefix = {r["buffer"]: r["address"] for r in original if r["buffer"] in (
        str(("raw", 0)), str(("raw", 1)))}
    model = make_model(weak, placement=tuple(slow["frames"]))
    allocation = place_intervals(physical_trace(model, slow), weak["capacity"], fixed=prefix)
    assert allocation["status"] == "feasible", allocation
    return [(fast, original), (slow, allocation["intervals"])]


class ReserveModel(GatedPacking):
    """Charge each observation when its raw frame finishes landing."""

    def transitions(self, state, time):
        for after, finish, name, size, traffic in super().transitions(state, time):
            if state[0] < 2 and name == "arrive-backed":
                continue
            if name.startswith("arrive") and after[0] <= 2:
                finish += PRICE
            yield after, finish, name, size, traffic


def reserve_recipe(good, limits, cases, evidence, prefix_slots):
    # Forbid useful packing of a later frame at the raw-size corner.
    # The same recipe then works for all future size sequences, because
    # later sizes are never used by any operation it contains.
    corner = list(limits) + [RAW_FRAME] * (FRAMES - len(limits))
    model = ReserveModel(graph("winograd", atomic=False), good["pitch"], good["capacity"],
                         tuple(corner), "mixed", good["read_port"], gate=2, targets=frozenset((0, 1)))
    recipe = model.solve()
    assert recipe["feasible"]
    if [(row["name"], row["frame"]) for row in recipe["path"][:2]] != [("arrive", 0), ("arrive", 1)]:
        return dict(corner=corner, result=recipe, reason="different_prefix")
    fixed = {slot["buffer"]: slot["address"] for slot in prefix_slots[:2]}
    allocation = place_intervals(physical_trace(model, recipe), good["capacity"], fixed=fixed)
    if allocation["status"] != "feasible":
        return dict(corner=corner, result=recipe, addresses=allocation)

    slots = allocation["intervals"]
    check = fixed_slots(good, recipe, slots, sizes=corner)
    assert check["finish"] == recipe["finish"] and check["fixed_addresses"]["fits"]
    rows = []
    for case in cases:
        observed = evidence[tuple(case["source"])]
        if all(x["bound"] <= limit for x, limit in zip(observed, limits, strict=True)):
            trace = fixed_slots(case, recipe, slots)
            assert trace["feasible"] and trace["fixed_addresses"]["fits"]
            assert trace["finish"] <= check["finish"]
            rows.append(dict(source=case["source"], **trace))
    return dict(corner=corner, result=recipe, addresses=allocation, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = gzip.decompress(PARENT.read_bytes())
    gates = json.loads(gzip.decompress(DEADLINES.read_bytes()))["32"]
    cases = [row for row in json.loads(prior)["cases"] if row["read_port"] == 32]
    good, weak = (next(row for row in cases if row["source"] == key) for key in TRAINING)
    good_gates = next(row["rows"] for row in gates["gates"] if row["source"] == TRAINING[0])
    fast = next(row for row in good_gates if row["label"] == "group" and row["landed"] == 2)
    slow = next(row for row in gates["static"]["cases"] if row["source"] == TRAINING[1])
    recipes = compiled_pair(fast, slow, weak)
    for recipe, _ in recipes:
        assert [(row["name"], row["frame"]) for row in recipe["path"][:2]] == [
            ("arrive", 0), ("arrive", 1)]

    evidence = frame_bounds(2)
    rows = []
    for case in cases:
        observed = evidence[tuple(case["source"])]
        assert [x["archived_size"] for x in observed] == case["packed_frame_bytes"][:2]
        bounds = [x["bound"] for x in observed]
        decision = 0 if all(x <= THRESHOLD for x in bounds) else 1
        control = next(row for row in gates["static"]["cases"] if row["source"] == case["source"])
        traces = {label: fixed_slots(case, *recipes[decision], first=first, second=second)
                  for label, (first, second) in (
                      ("free", (0, 0)), ("serial", (0, 2 * PRICE)), ("streamed", (PRICE, PRICE)))}
        result = dict(source=case["source"], bounds=bounds, decision=decision, traces=traces,
                      ideal=case["global_mixed"]["finish"], static=control["finish"])
        rows.append(result)
        print(case["source"], bounds, decision, control["finish"], [
            (trace.get("finish"), trace.get("fixed_addresses"), trace.get("failed_at")) for trace in traces.values()
        ], flush=True)

    training_prefix = [x["bound"] for x in evidence[tuple(good["source"])]]
    envelope = {label: oversize_reserve(good, *recipes[0], prefix)
                for label, prefix in (("training", training_prefix),
                                      ("admitted", [THRESHOLD, THRESHOLD]))}
    print("reserve", {key: [(x["ceiling"], x["finish"], x["addresses"], x["failed_at"],
                             x.get("reallocated", {}).get("status"))
                            for x in values] for key, values in envelope.items()}, flush=True)
    reserve = reserve_recipe(good, training_prefix, cases, evidence, recipes[0][1])
    print("robust reserve", reserve["corner"], reserve["result"].get("finish"),
          reserve["result"].get("backing_bytes"), reserve.get("reason"),
          reserve.get("addresses", {}).get("status"),
          [(row["source"], row["finish"], row["backing_bytes"]) for row in reserve.get("rows", [])],
          flush=True)
    suffix = suffix_controls(good, weak, recipes)
    for row in suffix:
        print("suffix", row["preserved"], row["oracle"], row["fast"].get("finish"),
              row["fast"].get("failed_at"), row["optimistic_rescue"], row["static"].get("finish"), flush=True)
    args.output.write_text(json.dumps(dict(parent=sha256(prior).hexdigest(),
                                          deadline_archive=sha256(DEADLINES.read_bytes()).hexdigest(),
                                          observer_ticks_per_frame=PRICE, threshold=THRESHOLD,
                                          slots=[slots for _, slots in recipes],
                                          rows=rows, envelope=envelope, reserve=reserve, suffix=suffix),
                                      separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
