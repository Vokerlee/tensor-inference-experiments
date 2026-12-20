"""Audit deferred result allocation with physical source addresses and finite bank service."""

import argparse
from dataclasses import replace
from hashlib import sha256
import gzip
import json
from pathlib import Path

from check_wan_intake_competitor import ContendedModel, PHASES, SHAPE
from wan_joint_frame_window import Lifetime, place_intervals
from wan_subframe_last_read import CHUNK, INPUT_PORT, PARTS, RESULT_PORT, VECTOR
from verify_wan_subframe_addresses import needed


CASE_ARCHIVE = Path("reports/statistics/2026-12-20-wan-intake-competitor/result.json.gz")
ABLATION_ARCHIVE = Path("reports/statistics/2026-12-20-wan-intake-information/result.json.gz")
BANKS = 4


def final_sources(model, after, action):
    i, begin, end = action
    return tuple(frame * PARTS + part for frame in model.jobs[i].frames for part in range(begin, end)
                 if not needed(model, frame * PARTS + part, after[1]))


class LaunchModel(ContendedModel):
    def __init__(self, route, target, phase, read_rate, write_rate, late):
        super().__init__(route, replace(SHAPE, capacity=65536), True, PHASES[phase])
        self.target = target
        self.read_rate = read_rate
        self.write_rate = write_rate
        self.late = late

    def choices(self, state, time, *, dispatch_only=False):
        assert dispatch_only
        for after, finish, action, peak, feedback, programs in super().choices(
                state, time, dispatch_only=dispatch_only):
            i, begin, _ = action
            dst = self.jobs[i]
            read = dst.bytes_out if begin else sum(self.jobs[parent].bytes_out for parent in dst.parents)
            assert feedback == read + dst.bytes_out
            charged = read // self.read_rate + dst.bytes_out // self.write_rate
            yield after, finish + charged - feedback // RESULT_PORT, action, peak, feedback, programs

    def options(self, state, time, first=float("inf"), finish=float("inf")):
        for option in super().options(state, time, first, finish):
            after, _, _, action, peak, _, _ = option
            if peak <= self.target:
                yield option
            elif self.late and action is not None and not action[1]:
                sources = final_sources(self, after, action)
                if self.live(*state) <= self.target and peak - len(sources) * CHUNK <= self.target:
                    yield option


def trace_addresses(model, calendar):
    objects = []
    active = {}
    accesses = []
    transfers = []
    ids = model.indices
    admitted = 0
    done = model.initial[1]

    def assign(key, tick, size):
        obj = Lifetime(str(key), tick, None, size, VECTOR)
        active[key] = obj
        objects.append(obj)
        return obj

    def retire(key, tick):
        active.pop(key).end = tick

    def op(obj, start, size, rate, kind):
        assert size % rate == 0
        stop = start + size // rate
        accesses.append((obj, start, stop, size, rate, kind))
        return stop

    for start, finish, name, (begin, end), live in calendar:
        if name == "intake":
            assert start == model.arrivals[admitted] and live <= model.target
            raw = assign(("source", admitted), start, CHUNK)
            assert op(raw, start, CHUNK, INPUT_PORT, "write") == finish
            admitted += 1
            continue

        i = ids[name]
        job = model.jobs[i]
        assert done[i] == begin and all(done[p] == model.sizes[p] for p in job.parents)
        alias = next((p for p in job.parents if not begin and job.bytes_out and
                      model.jobs[p].bytes_out >= job.bytes_out and
                      all(j == i or done[j] for j in model.children[p])), None)
        after = done[:i] + (end,) + done[i + 1:]
        dead = final_sources(model, (admitted, after), (i, begin, end))

        tick = start
        for old in (i,) if begin else job.parents:
            obj = active[("result", old)]
            tick = op(obj, tick, obj.size, model.read_rate, "read")
        for frame in job.frames:
            for part in range(begin, end):
                obj = active[("source", frame * PARTS + part)]
                tick = op(obj, tick, CHUNK, model.scenario.read, "read")
        source_end = tick
        write_start = tick + job.math_ticks * (end - begin) // model.sizes[i]
        killed = {}
        if live > model.target:
            assert model.late and not begin and job.bytes_out == VECTOR and alias is None and dead
            for src in dead:
                killed[src] = active[("source", src)]
                retire(("source", src), source_end)

        if job.bytes_out:
            if begin:
                dst = active[("result", i)]
            elif alias is not None:
                dst = active[("result", i)] = active.pop(("result", alias))
            else:
                dst = assign(("result", i), write_start if killed else start, job.bytes_out)
            assert op(dst, write_start, job.bytes_out, model.write_rate, "write") == finish
            if killed:
                transfers.append(dict(job=name, result=dst, sources=killed, source_end=source_end,
                                      write_start=write_start, finish=finish))
        else:
            assert write_start == finish
        for p in job.parents:
            if ("result", p) in active and all(after[j] for j in model.children[p]):
                retire(("result", p), finish)
        if job.bytes_out and not model.children[i]:
            retire(("result", i), finish)
        for src in dead:
            if src not in killed:
                retire(("source", src), finish)
        done = after
    assert done == model.sizes and admitted == len(model.arrivals) and not active
    return objects, accesses, transfers


def bank_audit(model, outcome):
    trace, accesses, transfers = trace_addresses(model, outcome["calendar"])
    addresses = place_intervals(trace, model.target)
    if addresses["status"] != "feasible":
        return addresses
    rows = {r["buffer"]: r for r in addresses["intervals"]}
    beats = {}
    last = {}
    for obj, start, end, size, rate, kind in accesses:
        base = rows[obj.label]["address"]
        assert size == obj.size and obj.start <= start < end <= obj.end
        limit = (model.read_rate if kind == "read" else model.write_rate) // BANKS
        stripe = rate // BANKS
        assert base % VECTOR == 0 and size % VECTOR == 0 and stripe <= limit
        for tick in range(start, end):
            for bank in range(BANKS):
                key = tick, bank, kind
                beats[key] = beats.get(key, 0) + stripe
                assert beats[key] <= limit
        if kind == "read":
            last[obj.label] = end
    witnesses = []
    for move in transfers:
        target = rows[move["result"].label]["address"]
        eligible = [(src, obj) for src, obj in move["sources"].items()
                    if rows[obj.label]["address"] <= target <= rows[obj.label]["address"] + CHUNK - VECTOR]
        assert len(eligible) == 1
        src, raw = eligible[0]
        read_end = last[raw.label]
        assert read_end <= move["source_end"] <= move["write_start"]
        witnesses.append(dict(job=move["job"], source=src, bytes=VECTOR, address=target,
                              last_read=read_end, write_start=move["write_start"], write_end=move["finish"]))
    return dict(**addresses, overwrites=witnesses, audited_beats=len(beats))


def run():
    old, diagnosis = CASE_ARCHIVE.read_bytes(), ABLATION_ARCHIVE.read_bytes()
    archive = json.loads(gzip.decompress(old))
    cases = json.loads(gzip.decompress(diagnosis))["ablation"]["ablations"]
    assert len(cases) == 7
    outputs = []
    for record in cases:
        phase, route, capacity = (record[k] for k in ("phase", "route", "capacity"))
        tight = next(row for row in archive[phase]["routes"][route]["tight"].values()
                     if row["capacity"] == capacity)
        targets = tight["first"], tight["finish"]
        outcomes = {}
        controls = {}
        for rate_read, rate_write in ((256, 256), (256, 128), (128, 256), (128, 128)):
            widths = f"{rate_read}/{rate_write}"
            for late in (False, True):
                model = LaunchModel(route, capacity, phase, rate_read, rate_write, late)
                row = model.search(*targets)
                if row["feasible"]:
                    row["address_audit"] = bank_audit(model, row)
                model.live.cache_clear()
                if not late:
                    assert not row["feasible"]
                if not record["outcomes"]["intakes_free_feedback"]["feasible"]:
                    assert not row["feasible"]
                outcomes[f"{widths}/{'late' if late else 'launch'}"] = row
            if record["outcomes"]["stable"]["feasible"]:
                wide = LaunchModel(route, capacity + VECTOR, phase, rate_read, rate_write, False)
                baseline = wide.search(*targets)
                wide_fastest = wide.search()
                late = LaunchModel(route, capacity, phase, rate_read, rate_write, True)
                small_fastest = late.search()
                for model, result in ((wide, wide_fastest), (late, small_fastest)):
                    if result["feasible"]:
                        result["address_audit"] = bank_audit(model, result)
                    model.live.cache_clear()
                controls[widths] = dict(extra_word_at_deadlines=baseline, extra_word_fastest=wide_fastest,
                                        late_write_fastest=small_fastest)
        outputs.append(dict(phase=phase, route=route, capacity=capacity, targets=targets,
                            outcomes=outcomes, controls=controls))
    return dict(archive_sha256=sha256(old).hexdigest(), ablation_sha256=sha256(diagnosis).hexdigest(), cases=outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
