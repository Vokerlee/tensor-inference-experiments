"""Complete bounded policy traces and native words for scale-state controls.

This is a declared numerical/state model, not target timing, energy, or a
learned-network benchmark. Exhaustive policy rows use an explicit compact
schema; complete directed native frames are content-addressed, never sampled.
"""

import argparse
import base64
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import struct

from probe_radix_scale_placement import bf16_frame
from probe_segmented_radix_returns import execute_declared_model, f32, word
from scale_transition_control import (
    FixedIntervalRental, Interval, MedianPhases, hard_offline, soft_offline,
)
from segmented_radix_returns import exact_codebook


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def write_json(path, value):
    path.write_text(canonical(value) + "\n")


def interval_menu(states):
    return [Interval(lower, upper) for lower in range(states)
            for upper in range(lower, states)]


def projection_path(requests, initial=0):
    resident, path = initial, []
    for request in requests:
        resident = request.project(resident)
        path.append(resident)
    return path


def median_path(requests):
    policy, path, phases, intersections = MedianPhases(15), [], [], []
    for request in requests:
        path.append(policy.step(request))
        phases.append(policy.phase)
        intersections.append([policy.intersection.lower, policy.intersection.upper])
    return path, phases, intersections


def path_cost(path, metric, initial=0):
    previous, cost = initial, 0
    for resident in path:
        cost += abs(resident - previous) if metric == "line" else int(resident != previous)
        previous = resident
    return cost


def record_policy_corpus(directory):
    menu = interval_menu(4)
    with (directory / "hard.jsonl").open("w") as output:
        for length in range(1, 5):
            for indices in product(range(len(menu)), repeat=length):
                requests = [menu[index] for index in indices]
                controller = MedianPhases(4)
                medians, phases, intersections = [], [], []
                for request in requests:
                    medians.append(controller.step(request))
                    phases.append(controller.phase)
                    intersections.append([controller.intersection.lower, controller.intersection.upper])
                projections = projection_path(requests)
                metrics = []
                for metric in ("line", "flat"):
                    oracle = hard_offline(requests, 4, metric=metric)
                    metrics.append([path_cost(projections, metric), path_cost(medians, metric),
                                    oracle.cost, oracle.residents])
                output.write(canonical([indices, projections, medians, phases, intersections, *metrics]) + "\n")

    menu = interval_menu(3)
    with (directory / "soft.jsonl").open("w") as output:
        for length in range(1, 4):
            for indices in product(range(len(menu)), repeat=length):
                requests = [menu[index] for index in indices]
                for move, restore in ((0, 1), (1, 0), (1, 1), (8, 1)):
                    oracle = soft_offline(requests, 3, move=move, restore=restore)
                    output.write(canonical([indices, move, restore, oracle.cost, oracle.residents]) + "\n")

    rows = []
    request = Interval(1, 2)
    for move, restore in ((8, 1), (0, 1), (8, 0), (0, 0)):
        for horizon in range(1, 17):
            controller = FixedIntervalRental(3, request, 0, move=move, restore=restore)
            path = [controller.step(request) for _ in range(horizon)]
            rows.append(dict(horizon=horizon, move=move, restore=restore, path=path,
                             cost=controller.cost, switches=controller.switches,
                             restorations=controller.restorations))
    write_json(directory / "rental.json", rows)


class NativeRegistry:
    """Store complete frames once with explicit content hashes and references."""

    def __init__(self, directory):
        self.directory = directory
        self.objects = {}
        self.source_ids = {}
        self.frame_ids = {}
        self.book = exact_codebook("e4m3fn")
        self.weights = [[math.ldexp(-1 if (index & column).bit_count() & 1 else 1, -6)
                         for column in range(128)] for index in range(256)]
        self.banks = []
        for resident in range(15):
            raw = bytes(self.book[math.ldexp(value, resident)]
                        for row in self.weights for value in row)
            self.banks.append(self.add({"kind": "e4_rhs", "resident": resident,
                                       "base64": base64.b64encode(raw).decode()}))
        self.bf16_banks = []
        for start in (0, 128):
            raw = b"".join(struct.pack("<H", word(value) >> 16)
                           for row in self.weights[start:start + 128] for value in row)
            self.bf16_banks.append(self.add({"kind": "bf16_rhs", "start": start,
                                            "base64": base64.b64encode(raw).decode()}))

    def add(self, record):
        text = canonical(record) + "\n"
        identifier = sha256(text.encode()).hexdigest()
        if identifier not in self.objects:
            path = self.directory / "objects" / (identifier + ".json")
            path.parent.mkdir(exist_ok=True)
            path.write_text(text)
            self.objects[identifier] = record
        return identifier

    def source(self, lower, upper, *, empty=False):
        key = (lower, upper, empty)
        if key in self.source_ids:
            return self.source_ids[key]
        high, low = (math.ldexp(1, 23), math.ldexp(1, 8)) if empty else (
            math.ldexp(1, lower + 8), math.ldexp(1, upper - 6))
        vector = [high if (17 * index + 3 * index * index + 7 * (index >> 2)) % 11 < 5
                  else low for index in range(256)]
        reference_ids, partials = [], []
        for tile, start in enumerate((0, 128)):
            frame = bf16_frame(vector[start:start + 128], self.weights[start:start + 128])
            expected_rhs = self.objects[self.bf16_banks[tile]]["base64"]
            if frame.pop("rhs_base64") != expected_rhs:
                raise ValueError("Reference RHS registry mismatch")
            frame.update(kind="bf16_reference", rhs=self.bf16_banks[tile])
            partials.append(frame["output_words"])
            reference_ids.append(self.add(frame))
        merged = [word(f32(as_float(left) + as_float(right)))
                  for left, right in zip(*partials)]
        source = dict(kind="source", interval=None if empty else [lower, upper],
                      lhs_bf16_base64=base64.b64encode(b"".join(
                          struct.pack("<H", word(value) >> 16) for value in vector)).decode(),
                      references=reference_ids, output_words=merged)
        identifier = self.add(source)
        self.source_ids[key] = identifier
        return identifier

    def frame(self, request, resident, emitted):
        key = (request.lower, request.upper, resident, emitted)
        if key in self.frame_ids:
            return self.frame_ids[key]
        source_id = self.source(request.lower, request.upper)
        source = self.objects[source_id]
        raw = base64.b64decode(source["lhs_bf16_base64"])
        vector = [as_float(value[0] << 16) for value in struct.iter_unpack("<H", raw)]
        lhs = bytes(self.book[math.ldexp(value, -emitted)] for value in vector)
        if any(0 < (code & 127) < 8 for code in lhs):
            raise ValueError("FTZ-unsafe candidate")
        rhs = base64.b64decode(self.objects[self.banks[resident]]["base64"])
        words = execute_declared_model(lhs, rhs, "e4m3fn", True)
        exponent = emitted - resident
        restored = [word(f32(math.ldexp(as_float(value), exponent))) for value in words]
        result = dict(kind="candidate", source=source_id, rhs=self.banks[resident],
                      resident=resident, emitted=emitted, restoration_exponent=exponent,
                      lhs_base64=base64.b64encode(lhs).decode(), output_words=words,
                      restored_words=restored)
        identifier = self.add(result)
        self.frame_ids[key] = identifier
        return identifier

    def trace(self, requests, residents, *, move=1, restore=1):
        previous, steps = 0, []
        for request, resident in zip(requests, residents, strict=True):
            emitted = request.project(resident)
            steps.append(dict(resident=resident, emitted=emitted,
                              frame=self.frame(request, resident, emitted),
                              setup=int(resident != previous),
                              restoration=int(resident != emitted)))
            previous = resident
        return dict(steps=steps, move=move, restore=restore,
                    cost=sum(move * row["setup"] + restore * row["restoration"] for row in steps))


def as_float(value):
    return struct.unpack("<f", struct.pack("<I", value))[0]


def record_native_traces(directory):
    registry = NativeRegistry(directory)
    admission = []
    normal = {value for value, code in registry.book.items() if 8 <= (code & 127) < 127}
    for request in interval_menu(15):
        high, low = math.ldexp(1, request.lower + 8), math.ldexp(1, request.upper - 6)
        admitted = [all(math.ldexp(value, -scale) in normal for value in (high, low))
                    for scale in range(15)]
        admission.append(dict(interval=[request.lower, request.upper], admitted=admitted))
    write_json(directory / "admission.json", admission)

    nested = [Interval(lower, 14) for lower in range(1, 15)]
    projected = projection_path(nested)
    medians, phases, intersections = median_path(nested)
    d1 = dict(name="D1", intervals=[[item.lower, item.upper] for item in nested],
              projection=registry.trace(nested, projected),
              median=registry.trace(nested, medians), phases=phases, intersections=intersections,
              flat_oracle=registry.trace(nested, hard_offline(nested, 15).residents),
              line_oracle=registry.trace(nested, hard_offline(nested, 15, metric="line").residents),
              fixed_rhs=registry.trace(nested, [0] * len(nested)))
    write_json(directory / "D1.json", d1)

    wide = [Interval(1, 14)]
    medians, phases, intersections = median_path(wide)
    write_json(directory / "D2.json", dict(name="D2", intervals=[[1, 14]],
               projection=registry.trace(wide, projection_path(wide)),
               median=registry.trace(wide, medians), phases=phases, intersections=intersections))

    for horizon in (12, 32):
        request = Interval(4, 10)
        policy = FixedIntervalRental(15, request, 0, move=8, restore=1)
        requests = [request] * horizon
        residents = [policy.step(request)[0] for _ in requests]
        write_json(directory / f"D3-{horizon}.json", dict(name="D3", horizon=horizon,
                   intervals=[[4, 10]] * horizon,
                   threshold=registry.trace(requests, residents, move=8),
                   fixed_rhs=registry.trace(requests, [0] * horizon, move=8),
                   soft_oracle=registry.trace(requests, soft_offline(
                       requests, 15, move=8, restore=1).residents, move=8)))

    write_json(directory / "D4.json", dict(name="D4", native_request_source="D1.json",
               intervals=[[item.lower, item.upper] for item in nested],
               local_closest_purchase=registry.trace(nested, projected),
               soft_oracle=registry.trace(nested, soft_offline(nested, 15, move=1, restore=1).residents),
               global_two_competitive=False))
    write_json(directory / "D5.json", dict(name="D5", source=registry.source(0, 0, empty=True),
               candidate=None, refusal="no normal E4 scale", outside_nonempty_request_theorem=True))
    write_json(directory / "registry.json", dict(e4_rhs=registry.banks, bf16_rhs=registry.bf16_banks,
               objects=sorted(registry.objects), candidates=len(registry.frame_ids)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(protocol_sha256=args.protocol_sha256, status="started",
                    hard_schema=["request_indices", "projection", "median", "phases", "intersections",
                                 "line", "flat"],
                    metric_schema=["projection_cost", "median_cost", "offline_cost", "offline_path"],
                    soft_schema=["request_indices", "move", "restore", "offline_cost", "offline_path"],
                    native_fp8=[256, 128], native_bf16=[128, 128], initial_resident=0,
                    device_time_or_energy="not measured")
    write_json(args.output / "manifest.json", manifest)
    try:
        record_policy_corpus(args.output)
        print("Complete hard/soft/rental profiles written", flush=True)
        record_native_traces(args.output)
        manifest["status"] = "complete"
    except Exception as error:
        manifest.update(status="failed", producer_error=repr(error))
        raise
    finally:
        write_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
