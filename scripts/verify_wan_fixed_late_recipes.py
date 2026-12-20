"""Audit two fixed Wan recipes and a paid raw/backing recovery."""

import argparse
from gzip import decompress
from hashlib import sha256
from heapq import heappop, heappush
import json
from pathlib import Path

from verify_wan_common_physical_prefix import BOUND, STATIC, event
from wan_frame_observation_deadline import INITIAL, PARENT, make_model
from wan_joint_frame_window import action_subject, physical_trace, place_intervals
from wan_prefix_size_policy import frame_bounds
from wan_window_reader_calendar import FRAMES, RAW_FRAME, SCRATCH


WITNESS = PARENT.parent.parent / "2026-12-20-wan-after-intake/port-32.json"
PRICE = 18
THRESHOLD = 3168


def addresses(witness, branch):
    joint = witness["allocation"]
    if "pair" in joint:
        return joint["pair"][branch]["addresses"]
    common = {r["buffer"]: r["address"] for r in joint["intervals"] if not r["buffer"].startswith(("0/", "1/"))}
    return common | {r["buffer"][2:]: r["address"]
                     for r in joint["intervals"] if r["buffer"].startswith(f"{branch}/")}


def check_fixed(model, path, slots):
    """Check all simultaneous addresses through the prospective command."""
    active = []
    for value in physical_trace(model, {"path": path}, complete=False):
        pos = slots[value.label]
        if pos % value.step or pos < SCRATCH or pos + value.size > model.capacity:
            return dict(reason="extent", buffer=value.label, address=pos, bytes=value.size)
        active = [(prior, address) for prior, address in active if prior.end > value.start]
        for prior, address in active:
            if pos < address + prior.size and address < pos + value.size:
                return dict(reason="overlap", buffer=value.label, conflicts=prior.label,
                            address=pos, bytes=value.size)
        active.append((value, pos))
    return None


def follow(model, prefix, suffix, slots):
    state = INITIAL
    time = 0
    trace = []
    for i, recipe in enumerate((*prefix, *suffix)):
        name, frame = recipe["name"], recipe["frame"]
        if i == len(prefix):
            time += PRICE
        actions = [(after, end, size, bytes_moved)
                   for after, end, op, size, bytes_moved in model.transitions(state, time)
                   if op == name and action_subject(state, after, op) == frame]
        reason = None
        if not actions:
            reason = {"reason": "schedule"}
        else:
            assert len(actions) == 1
            after, end, size, bytes_moved = actions[0]
            action = event(model, state, after, time, end, name, size, bytes_moved)
            if action["start"] < time:
                reason = {"reason": "late_intake"}
            elif slots is not None:
                reason = check_fixed(model, [*trace, action], slots)
        if reason is not None:
            return dict(failure=dict(name=name, frame=frame, command=i, tick=time, **reason),
                        state=state, time=time, trace=trace, backing=sum(x["backing"] for x in trace))
        trace.append(action)
        state, time = after, end
    assert state[:2] == (FRAMES, model.complete)
    return dict(finish=time, trace=trace, backing=sum(x["backing"] for x in trace))


def no_pack_recovery(model, failed, slots, *, evacuate=False):
    """Keep placed buffers, prohibit new packing, and pay every fallback transfer."""
    fixed = {value.label: slots[value.label]
             for value in physical_trace(model, {"path": failed["trace"]}, complete=False)}
    initial, start = failed["state"], failed["time"]
    states = {initial: start}
    queue = [(start, initial)]
    previous = {}
    while queue:
        tick, state = heappop(queue)
        if tick != states[state]:
            continue
        if state[:2] == (FRAMES, model.complete):
            suffix = []
            cursor = state
            while cursor != initial:
                cursor, item = previous[cursor]
                suffix.append(item)
            suffix.reverse()
            trace = failed["trace"] + suffix
            allocation = place_intervals(physical_trace(model, {"path": trace}), model.capacity, 2000, fixed=fixed)
            return dict(finish=tick, status=allocation["status"],
                        extra_backing=sum(row["backing"] for row in suffix),
                        total_backing=sum(row["backing"] for row in trace),
                        suffix=suffix, allocation=allocation)
        admitted, done, packed, backed = state
        raw = any(model.readers[i] & ~done and not (packed | backed) & (1 << i) for i in range(admitted))
        for after, finish, name, peak, backing in model.transitions(state, tick):
            if evacuate and (name == "arrive" or raw and name != "spill"):
                continue
            if name == "pack" or finish >= states.get(after, float("inf")):
                continue
            step = event(model, state, after, tick, finish, name, peak, backing)
            if step["start"] < tick:
                continue
            states[after] = finish
            previous[after] = state, step
            heappush(queue, (finish, after))
    return dict(status="infeasible")


def conditioned(case, pair, witness, recipes, exponent):
    records = []
    for branch in range(2):
        initial = pair[branch]
        other = pair[1 - branch]
        for name, tail in (("captured", initial[4:]), ("exchanged", other[4:]),
                           ("larger", [3776, 3776]), ("raw_ceiling", [RAW_FRAME, RAW_FRAME])):
            sizes = initial[:4] + tail
            model = make_model(case, sizes=sizes)
            trace = follow(model, witness["prefix"], witness["tails"][branch], recipes[branch])
            assert trace.get("finish") == witness["finishes"][branch]
            assert trace["backing"] == sum(x["backing"] for x in witness["prefix"] + witness["tails"][branch])
            records.append(dict(kind=name, branch=branch, sizes=sizes, finish=trace["finish"],
                                backing=trace["backing"]))
    # Use the measured extent bounds for the already observed frame.
    for branch, values in enumerate(exponent):
        initial = pair[branch]
        sizes = initial[:3] + [values["bound"]] + [RAW_FRAME, RAW_FRAME]
        model = make_model(case, sizes=sizes)
        trace = follow(model, witness["prefix"], witness["tails"][branch], recipes[branch])
        relaxed = follow(model, witness["prefix"], witness["tails"][branch], None)
        recompiled = None
        if relaxed.get("finish") is not None:
            prefix = relaxed["trace"][:len(witness["prefix"])]
            fixed = {value.label: recipes[branch][value.label]
                     for value in physical_trace(model, {"path": prefix}, complete=False)}
            assigned = place_intervals(physical_trace(model, {"path": relaxed["trace"]}), model.capacity, 2000, fixed=fixed)
            recompiled = dict(finish=relaxed["finish"], address_status=assigned["status"], allocation=assigned)
        records.append(dict(kind="observed_bound_corner", branch=branch, sizes=sizes,
                            finish=trace.get("finish"), failure=trace.get("failure"),
                            backing=trace["backing"], recompiled=recompiled))
    return records


def run():
    measure = WITNESS.read_bytes()
    source = PARENT.read_bytes()
    reference = STATIC.read_bytes()
    outcomes = json.loads(measure)["outcomes"]
    test = next(row for row in outcomes if row["equal"] == 3)
    witness = test["ideal"]["paid"][str(PRICE)]["attempts"][-1]
    assert witness["allocation"]["status"] == "feasible"
    assert all(not (step["name"] == "pack" and step["frame"] >= 4)
               for path in witness["tails"] for step in path)
    cases = [row for row in json.loads(decompress(source))["cases"] if row["read_port"] == 32]
    good = next(row for row in cases if row["triple_changed"])
    parent = json.loads(decompress(BOUND.read_bytes()))["profiles"]["32"][2]["archive"]
    pair = [parent[key] for key in ("original", "replaced")]
    fixed = json.loads(decompress(reference))["32"]["static"]
    fixed_rows = {tuple(row["source"]): row for row in fixed["cases"]}
    thresholds = frame_bounds(4)
    recipes = [addresses(witness, i) for i in range(2)]
    trials = conditioned(good, pair, witness, recipes, test["exponent_observation"])
    held = []
    for case in cases:
        key = tuple(case["source"])
        observed = thresholds[key]
        for i, value in enumerate(observed):
            assert value["archived_size"] == case["packed_frame_bytes"][i]
        branch = int(observed[3]["bound"] > THRESHOLD)
        model = make_model(case)
        row = follow(model, witness["prefix"], witness["tails"][branch], recipes[branch])
        recovery = no_pack_recovery(model, row, recipes[branch]) if row.get("failure") else None
        evacuated = (no_pack_recovery(model, row, recipes[branch], evacuate=True)
                     if recovery is not None else None)
        fixed_row = fixed_rows[key]
        held.append(dict(source=case["source"], in_training=key in {(60, 0), (94, 11702)},
                         bounds=[x["bound"] for x in observed], selector_branch=branch,
                         static=fixed_row["finish"], independent_optimum=case["global_mixed"]["finish"],
                         static_backing=fixed_row["backing_bytes"], replay=row, recovery=recovery, evacuated=evacuated))
        print(key, branch, row.get("finish"), row.get("failure"), recovery and recovery["status"], flush=True)
    return dict(input_sha256=sha256(source).hexdigest(), measured_sha256=sha256(measure).hexdigest(),
                static_sha256=sha256(reference).hexdigest(), cost=PRICE, threshold=THRESHOLD,
                suffix_stress=trials, captured=held)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
