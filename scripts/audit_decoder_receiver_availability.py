"""Independently replay the receiver frontier of archived shape-only traces."""

import argparse
from collections import Counter
import copy
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/decoder-receiver-availability-20261216/protocol.json"
DIGEST = "5877b27c2676aa7b4fe07f1b253c63397693b8bce337f2d8491ae4f1bc1a887f"


def boundary_class(name, mutable):
    if mutable:
        return "mutable"
    categories = {
        "nonlinearity": "relu silu gelu sigmoid tanh leaky_relu clamp clamp_min clamp_max",
        "normalization-or-reduction": "group_norm native_group_norm layer_norm native_layer_norm rms_norm "
                                      "linalg_vector_norm mean sum amax var softmax _softmax",
        "matrix": "linear mm bmm addmm matmul conv2d conv3d convolution _convolution",
        "elementwise-arithmetic": "add sub mul div neg addcmul",
    }
    for label, operators in categories.items():
        if name.split(".")[1] in operators.split():
            return label
    return "other"


def replay(trace, call):
    live = {tensor["storage"] for tensor in call["output"]}
    writers, boundaries, copies = {}, [], []
    for event in trace["events"][call["start_event"]:]:
        inputs = {tensor["storage"]: tensor for tensor in event["inputs"]}
        active = live & inputs.keys()
        if active and event["id"] >= call["end_event"] and not event["alias_only"]:
            if event["operation"] == "aten.clone.default" and not event["mutable"] and len(inputs) == 1:
                original = next(iter(inputs.values()))
                if len(event["outputs"]) == 1:
                    duplicate = event["outputs"][0]
                    if (duplicate["storage"] not in inputs and duplicate["shape"] == original["shape"]
                            and duplicate["dtype"] == original["dtype"]):
                        copies.append(event["id"])
                        live.add(duplicate["storage"])
                        continue
            side = []
            for identity in sorted(inputs.keys() - active):
                origin = trace["storages"][identity]["created_event"]
                mutations = writers.get(identity, [])[:]
                status = "present-at-cut"
                if origin is not None and origin >= call["start_event"]:
                    status = "late"
                elif mutations:
                    status = "changed-after-cut"
                side.append({"storage": identity, "created_event": origin,
                             "possible_writes": mutations, "availability": status})
            boundaries.append({"event": event["id"], "operation": event["operation"],
                               "class": boundary_class(event["operation"], event["mutable"]),
                               "operator_options": event["operator_options"],
                               "reached_storages": sorted(active), "side_operands": side})
            if event["mutable"]:
                live.difference_update(active)
        if event["mutable"]:
            for identity in inputs:
                writers.setdefault(identity, []).append(event["id"])
    outputs = {tensor["storage"] for tensor in trace["output"]}
    return {"call": call["id"], "name": call["name"], "start_event": call["start_event"],
            "output_shapes": [tensor["shape"] for tensor in call["output"]], "copy_events": copies,
            "graph_output_storages": sorted(live & outputs), "boundaries": boundaries}


def check(trace, report):
    expected = [replay(trace, call) for call in trace["calls"] if call["candidate"]]
    assert report["calls"] == expected, trace["model"]
    observed = [boundary for row in expected for boundary in row["boundaries"]]
    disallowed = {row["call"] for row in expected for edge in row["boundaries"] for side in edge["side_operands"]
                  if side["availability"] != "present-at-cut"}
    assert report["summary"] == {
        "candidate_calls": len(expected), "boundaries": len(observed),
        "classes": dict(Counter(row["class"] for row in observed)),
        "operations": dict(Counter(row["operation"] for row in observed)),
        "side_operands": dict(Counter(side["availability"] for row in observed for side in row["side_operands"])),
        "calls_with_late_or_changed_input": len(disallowed),
    }


def reject(trace, broken):
    try:
        check(trace, broken)
    except AssertionError:
        return
    raise AssertionError("corrupted receiver inventory accepted")


def controls(traces, reports):
    skipped = False
    promoted = False
    for trace, report in zip(traces, reports):
        if not skipped:
            broken = copy.deepcopy(report)
            for row in broken["calls"]:
                matching = next((edge for edge in row["boundaries"] if edge["class"] == "nonlinearity"), None)
                if matching is not None:
                    row["boundaries"].remove(matching)
                    reject(trace, broken)
                    skipped = True
                    break
        if not promoted:
            broken = copy.deepcopy(report)
            sides = (side for call in broken["calls"] for edge in call["boundaries"] for side in edge["side_operands"])
            operand = next((side for side in sides if side["availability"] != "present-at-cut"), None)
            if operand is not None:
                operand["availability"] = "present-at-cut"
                reject(trace, broken)
                promoted = True
    assert skipped and promoted, (skipped, promoted)
    missing = copy.deepcopy(reports[0])
    missing["calls"].pop()
    reject(traces[0], missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    protocol = json.loads(raw)
    archive = ROOT / protocol["archive_directory"]
    manifest = json.loads((archive / "index.json").read_text())
    fingerprints = {file["archive"]: file for file in manifest["files"]}
    traces, reports = [], []
    for spec in protocol["traces"]:
        filename = spec["prefix"] + "-source-consumers-options-20261201.json.gz"
        encoded = (archive / filename).read_bytes()
        data = gzip.decompress(encoded)
        trace = json.loads(data)
        report = json.loads((args.directory / (spec["prefix"] + ".json")).read_text())
        assert sha256(encoded).hexdigest() == fingerprints[filename]["archive_sha256"] == report["trace_sha256"]
        assert sha256(data).hexdigest() == fingerprints[filename]["payload_sha256"]
        assert report["trace"] == filename and trace["model"] == report["model"] == spec["model"]
        assert len(report["calls"]) == spec["candidate_calls"]
        check(trace, report)
        traces.append(trace)
        reports.append(report)
    controls(traces, reports)
    result = {
        "status": "complete",
        "source": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "protocol_sha256": DIGEST,
        "models": {report["model"]: report["summary"] for report in reports},
        "rejected_controls": protocol["controls"],
    }
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
