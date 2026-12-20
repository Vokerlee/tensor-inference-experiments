"""Replay a first-frame exponent-range decision with fixed command orders."""

import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path

from replay_wan_retained_packets import align, cases
from retained_bf16_packet import LANES, RAW_BYTES, decode, encode_exponent
from wan_frame_observation_deadline import INITIAL, PARENT, latest_arrival, make_model
from wan_joint_frame_window import action_subject, physical_trace
from wan_window_reader_calendar import FRAMES, PORT, SCRATCH


OBSERVATION_COSTS = (0, 9, 18)
TRAINING = ([60, 0], [94, 11702])


def frame_bounds(count):
    evidence = {}
    for (call, pair, position), history in cases():
        if pair != 0:
            continue
        records = []
        for frame in history[:count]:
            total = 0
            actual = 0
            for words in frame:
                assert len(words) == LANES
                exponents = [(word >> 7) & 255 for word in words]
                width = (max(exponents) - min(exponents)).bit_length()
                candidate = RAW_BYTES if width > 7 else 3 + LANES + (LANES * width + 7) // 8
                bound = min(RAW_BYTES, align(candidate, PORT))
                record = encode_exponent(words)
                exact = min(RAW_BYTES, align(len(record), PORT))
                assert decode(record) == words and exact <= bound
                total += bound
                actual += exact
            records.append(dict(bound=total, archived_size=actual, packets=len(frame)))
        assert len(records) == count
        evidence[call, position] = records
    assert len(evidence) == 6
    return evidence


def first_frame_bounds():
    return {key: frames[0] for key, frames in frame_bounds(1).items()}


def follow(model, reference, observer_ticks, *, after_landing=1, first_observer_ticks=0, stop_after=None):
    state = INITIAL
    time = 0
    peak = 0
    backing = 0
    path = []
    for plan in reference["path"]:
        name = plan["name"]
        selected = [(after, end, size, traffic)
                    for after, end, op, size, traffic in model.transitions(state, time)
                    if op == name and action_subject(state, after, op) == plan["frame"]]
        if len(selected) != 1:
            return dict(feasible=False, failed_at=name, frame=plan["frame"], time=time,
                        peak_before=peak, observations=observer_ticks, state=state, path=path)
        after, finish, size, traffic = selected[0]
        start = state[0] * model.pitch if name.startswith("arrive") else time
        if start < time:
            return dict(feasible=False, failed_at="late_intake", frame=plan["frame"], time=time,
                        peak_before=peak, observations=observer_ticks, state=state, path=path)
        path.append(dict(start=start, finish=finish, name=name, frame=plan["frame"], peak=size,
                         backing=traffic))
        peak = max(peak, size)
        backing += traffic
        arrival = after[0] != state[0]
        state = after
        time = finish + (observer_ticks if arrival and state[0] == after_landing else 0)
        if arrival and state[0] == 1:
            time += first_observer_ticks
        if arrival and state[0] == stop_after:
            return dict(feasible=True, time=time, state=state, path=path)
    assert state[:2] == (FRAMES, model.complete)
    return dict(feasible=True, finish=time, peak=peak, backing_bytes=backing,
                observations=observer_ticks, path=path)


def verify_fixed(model, trace, reference_slots):
    buffers = physical_trace(model, trace)
    assert len(buffers) == len(reference_slots)
    for i, buf in enumerate(buffers):
        offset = reference_slots[i]["address"]
        assert buf.label == reference_slots[i]["buffer"]
        if offset % buf.step or offset + buf.size > model.capacity:
            return dict(fits=False, buffer=buf.label, reason="extent")
        for j, other in enumerate(buffers[:i]):
            if buf.start >= other.end or other.start >= buf.end:
                continue
            opposite = reference_slots[j]["address"]
            if offset < opposite + other.size and opposite < offset + buf.size:
                return dict(fits=False, buffer=buf.label, conflicts=other.label, reason="overlap")
    return dict(fits=True)


def online_place(model, trace):
    occupied = []
    for buf in physical_trace(model, trace):
        occupied = [item for item in occupied if item[0].end > buf.start]
        offset = align(SCRATCH, buf.step)
        for live, pos in sorted(occupied, key=lambda item: item[1]):
            if offset + buf.size <= pos:
                break
            offset = align(max(offset, pos + live.size), buf.step)
        if offset + buf.size > model.capacity:
            return dict(fits=False, buffer=buf.label, peak_required=offset+buf.size)
        occupied.append((buf, offset))
    return dict(fits=True)


def max_observer_cost(model, reference, deadline):
    low, high = 0, model.pitch
    while low <= high:
        middle = (low + high) // 2
        row = follow(model, reference, middle)
        if row["feasible"] and row["finish"] <= deadline:
            low = middle + 1
        else:
            high = middle - 1
    return high


def synthetic_suffix(training, price):
    first, second = training
    template = first["best_triple"]
    # Preserve the first frame and substitute only the later lengths.
    # This is a serial scheduling fixture, not a new video capture.
    sizes = [first["packed_frame_bytes"][0], *second["packed_frame_bytes"][1:]]
    policy = make_model(first, placement=tuple(template["frames"]), sizes=sizes)
    trace = follow(policy, template, price)
    relaxed = make_model(first, sizes=sizes)
    oracle = relaxed.solve()
    rescue = None
    if not trace["feasible"] and oracle["feasible"]:
        # Give the recovery perfect knowledge from the first blocked
        # command. The existing logical live state cannot be rewound.
        low, high = max(trace["time"], oracle["finish"]), oracle["finish"] + 2 * relaxed.pitch
        while low <= high:
            limit = (low + high) // 2
            if latest_arrival(relaxed, limit)(trace["state"]) >= trace["time"]:
                rescue = limit
                high = limit - 1
            else:
                low = limit + 1
    return dict(sizes=sizes, prefix=first["source"], suffix=second["source"],
                observer=price, frozen=trace, oracle=oracle.get("finish"), optimistic_rescue=rescue)



def compare(cases_by_read, bounds):
    outputs = []
    for read, cases in cases_by_read.items():
        training = [next(case for case in cases if case["source"] == key) for key in TRAINING]
        values = [bounds[tuple(key)]["bound"] for key in TRAINING]
        # Fit the midpoint on the two training observations before replay.
        # This is a classifier, not a certificate for any future frame.
        threshold = (values[0] + values[1]) // 2 if values[0] < values[1] else -1
        rows = []
        for record in cases:
            seen = bounds[tuple(record["source"])]
            assert seen["archived_size"] == record["packed_frame_bytes"][0]
            category = 0 if seen["bound"] <= threshold else 1
            template = training[category]
            layout = tuple(template["best_triple"]["frames"])
            reference = template["best_triple"]
            addresses = template["physical"]["triple"]["intervals"]
            model = make_model(record, placement=layout)
            retimed = model.solve()
            row = []
            for price in OBSERVATION_COSTS:
                trace = follow(model, reference, price)
                if trace["feasible"]:
                    fixed = verify_fixed(model, trace, addresses)
                    online = online_place(model, trace)
                else:
                    fixed = online = dict(fits=False, reason="command_order")
                row.append(dict(price=price, fixed_addresses=fixed, online_addresses=online, **trace))
            observed_deadline = row[0].get("finish")
            extra = max_observer_cost(model, reference, observed_deadline) if observed_deadline is not None else -1
            rows.append(dict(source=record["source"], training=record["source"] in TRAINING, **seen,
                             chosen=category, input_ideal=record["global_mixed"]["finish"],
                             max_serial_observer_ticks=extra,
                             retimed=retimed.get("finish"), replays=row))
        outputs.append(dict(read_port=read, threshold=threshold, training_bounds=values, rows=rows,
                            synthetic=synthetic_suffix(training, OBSERVATION_COSTS[1])))
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = gzip.decompress(PARENT.read_bytes())
    all_cases = json.loads(prior)["cases"]
    cases_by_read = {read: [r for r in all_cases if r["read_port"] == read] for read in (128, 32)}
    results = compare(cases_by_read, first_frame_bounds())
    output = dict(sha256=sha256(prior).hexdigest(), results=results)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n")
    for group in results:
        print(group["read_port"], group["threshold"], len(group["rows"]))
        contrast = group["synthetic"]
        print("suffix", contrast["frozen"].get("failed_at"), contrast["frozen"].get("finish"),
              contrast["oracle"], contrast["optimistic_rescue"], flush=True)
        for row in group["rows"]:
            print(row["source"], row["bound"], row["chosen"], row["retimed"], [
                (r["price"], r.get("finish"), r["fixed_addresses"]["fits"], r["online_addresses"]["fits"])
                for r in row["replays"]
            ], flush=True)


if __name__ == "__main__":
    main()
