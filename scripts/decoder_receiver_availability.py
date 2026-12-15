"""Inventory first consumers and side-input availability in frozen decoder traces."""

import argparse
from collections import Counter, defaultdict, deque
import gzip
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/decoder-receiver-availability-20261216/protocol.json"
NONLINEAR = {"relu", "silu", "gelu", "sigmoid", "tanh", "leaky_relu", "clamp", "clamp_min", "clamp_max"}
REDUCTION = {"group_norm", "native_group_norm", "layer_norm", "native_layer_norm", "rms_norm",
             "linalg_vector_norm", "mean", "sum", "amax", "var", "softmax", "_softmax"}
MATRIX = {"linear", "mm", "bmm", "addmm", "matmul", "conv2d", "conv3d", "convolution", "_convolution"}
ELEMENTWISE = {"add", "sub", "mul", "div", "neg", "addcmul"}


def storages(tensors):
    return {tensor["storage"] for tensor in tensors}


def logical_copy(event):
    if event["operation"] != "aten.clone.default" or event["mutable"]:
        return False
    if len(event["inputs"]) != 1 or len(event["outputs"]) != 1:
        return False
    source, target = event["inputs"][0], event["outputs"][0]
    return (source["storage"] != target["storage"] and source["shape"] == target["shape"]
            and source["dtype"] == target["dtype"])


def operation_class(event):
    if event["mutable"]:
        return "mutable"
    operation = event["operation"].split(".")[1]
    if operation in NONLINEAR:
        return "nonlinearity"
    if operation in REDUCTION:
        return "normalization-or-reduction"
    if operation in MATRIX:
        return "matrix"
    if operation in ELEMENTWISE:
        return "elementwise-arithmetic"
    return "other"


def presence(trace, uses, storage, start, end):
    created = trace["storages"][storage]["created_event"]
    writes = [event["id"] for event in uses[storage] if start <= event["id"] < end and event["mutable"]]
    if created is not None and created >= start:
        availability = "late"
    elif writes:
        availability = "changed-after-cut"
    else:
        availability = "present-at-cut"
    return {"storage": storage, "created_event": created, "possible_writes": writes, "availability": availability}


def analyze_call(trace, uses, call):
    work = deque((storage, call["end_event"]) for storage in sorted(storages(call["output"])))
    visited, boundaries, copies, visible = set(), defaultdict(set), set(), set()
    outputs = storages(trace["output"])
    while work:
        storage, ready = work.popleft()
        if storage in visited:
            continue
        visited.add(storage)
        invalidated = False
        for event in uses[storage]:
            if event["id"] < ready:
                continue
            if logical_copy(event):
                copies.add(event["id"])
                work.append((event["outputs"][0]["storage"], event["id"] + 1))
            else:
                boundaries[event["id"]].add(storage)
                if event["mutable"]:
                    invalidated = True
                    break
        if not invalidated and storage in outputs:
            visible.add(storage)

    entries = []
    for event_id, reached in sorted(boundaries.items()):
        event = trace["events"][event_id]
        entries.append({
            "event": event_id,
            "operation": event["operation"],
            "class": operation_class(event),
            "operator_options": event["operator_options"],
            "reached_storages": sorted(reached),
            "side_operands": [presence(trace, uses, storage, call["start_event"], event_id)
                              for storage in sorted(storages(event["inputs"]) - reached)],
        })
    return {"call": call["id"], "name": call["name"], "start_event": call["start_event"],
            "output_shapes": [tensor["shape"] for tensor in call["output"]], "copy_events": sorted(copies),
            "graph_output_storages": sorted(visible), "boundaries": entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    archive = ROOT / protocol["archive_directory"]
    manifest = json.loads((archive / "index.json").read_text())
    fingerprints = {file["archive"]: file["archive_sha256"] for file in manifest["files"]}
    args.output.mkdir(parents=True, exist_ok=True)
    for spec in protocol["traces"]:
        filename = spec["prefix"] + "-source-consumers-options-20261201.json.gz"
        data = (archive / filename).read_bytes()
        assert sha256(data).hexdigest() == fingerprints[filename]
        trace = json.loads(gzip.decompress(data))
        assert trace["model"] == spec["model"]
        uses = defaultdict(list)
        for event in trace["events"]:
            if not event["alias_only"]:
                for storage in storages(event["inputs"]):
                    uses[storage].append(event)
        rows = [analyze_call(trace, uses, call) for call in trace["calls"] if call["candidate"]]
        assert len(rows) == spec["candidate_calls"]
        boundaries = [entry for row in rows for entry in row["boundaries"]]
        summary = {"candidate_calls": len(rows), "boundaries": len(boundaries),
                   "classes": dict(Counter(entry["class"] for entry in boundaries)),
                   "operations": dict(Counter(entry["operation"] for entry in boundaries)),
                   "side_operands": dict(Counter(operand["availability"] for entry in boundaries
                                                for operand in entry["side_operands"])),
                   "calls_with_late_or_changed_input": sum(
                       any(operand["availability"] != "present-at-cut" for entry in row["boundaries"]
                           for operand in entry["side_operands"]) for row in rows)}
        report = {"trace": filename, "trace_sha256": fingerprints[filename], "model": trace["model"],
                  "summary": summary, "calls": rows}
        (args.output / (spec["prefix"] + ".json")).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
