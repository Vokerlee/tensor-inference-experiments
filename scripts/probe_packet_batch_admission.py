"""Screen current-packet capacity gains against metadata and alignment controls.

All56 SANA calls/all17 formats; generic1..4MiB ARG capacities, independent4MiB
RESULT and explicit256KiB side metadata store. No model/tensor payload is read.
Only consecutive M128 blocks; all padded K256/N128 weight banks for one N panel
remain in ARG. Source is already encoded in GENERAL by a compatible producer.
Each N panel rereads sources; this is one loop nest, not a global schedule.
"""

import argparse
import gzip
import json
from math import ceil
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import complete_report, save_report, source_provenance
from packet_batch_admission import Block, admit


def load_blocks(directory, parent):
    variant = next(v for v in parent["variants"] if v["mode"] == "a9")
    details = directory / variant["packet_layouts"]
    assert digest(details) == variant["packet_layouts_sha256"]
    output = {}
    with gzip.open(details, "rt") as stream:
        for line in stream:
            record = json.loads(line)
            call = variant["calls"][record["projection"]]
            groups = ceil(call["input_shape"][1] / 256)
            chunk = record["context"] // groups
            for label, packet in record["controls"].items():
                header = 6 if label == "uniform" else 8
                for separate in (False, True):
                    for layout in ("stream", "row_aligned"):
                        data, side = 0, 0
                        if separate:
                            side = 8 + record["valid_m"] * header
                            lengths = [n - header for n in packet["compact_row_bytes"]]
                            data = (
                                sum(lengths)
                                if layout == "stream"
                                else sum(ceil(n / 256) * 256 for n in lengths)
                            )
                        else:
                            data = (
                                packet["encoded_bytes"]
                                if layout == "stream"
                                else packet["row_aligned_bytes"]["256"]
                            )
                        key = record["projection"], label, separate, layout
                        chunks = output.setdefault(key, {})
                        old = chunks.get(chunk, Block(record["valid_m"], 0, 0))
                        assert old.rows == record["valid_m"]
                        chunks[chunk] = Block(
                            old.rows, old.argument_bytes + data, old.side_bytes + side
                        )
    return output


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    source = source_provenance(
        root,
        (
            Path(__file__).name,
            "packet_batch_admission.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    parent = complete_report(a.full)
    variant = next(v for v in parent["variants"] if v["mode"] == "a9")
    blocks = load_blocks(a.full, parent)
    a.output.resolve().relative_to(root / "results")
    a.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **source,
        scope=__doc__,
        parent_sha256=digest(a.full / "report.json"),
        matrices=len(variant["calls"]),
        cases=0,
        configurations={},
        frontiers={},
        limitations=[
            "Capacity/reload counts only, not hardware time, energy or achieved schedule. Decoder/index/metadata ports and bank conflicts unmodeled.",
            "Separate metadata uses an additional256KiB store, not free ARG capacity. Peaks include displaced weight and source metadata; both formats receive identical treatment.",
            "Weight metadata residency0/512/1024 bytes per padded bank means the rest resides in the side store. It is not discarded or assumed unnecessary.",
            "Encoded GENERAL requires a compatible exclusive producer/consumer path. BF16 consumers and full network liveness are not validated.",
            "Maximal consecutive prefixes are optimal only for the stated additive monotone constraints and preserved order; alternatives across N/K and raw caching may be stronger.",
        ],
    )
    details = a.output / "batch-reservations.jsonl.gz"
    with gzip.open(details, "wt") as stream:
        for capacity in range(1 << 20, (4 << 20) + 1, 64 << 10):
            for separate in (False, True):
                for layout in ("stream", "row_aligned"):
                    for weight_metadata in (0, 512, 1024):
                        name = f"b{capacity}/source-meta-{'side' if separate else 'arg'}/{layout}/weight-meta{weight_metadata}"
                        totals = report["configurations"].setdefault(name, {})
                        for projection, call in enumerate(variant["calls"]):
                            k, n = call["input_shape"][1], call["output_shape"][1]
                            groups, panels = ceil(k / 256), ceil(n / 128)
                            labels = call["receiver_work"]["packet_storage"]
                            for label in labels:
                                chunks = blocks[projection, label, separate, layout]
                                assert set(chunks) == set(
                                    range(ceil(call["input_shape"][0] / 128))
                                )
                                result = admit(
                                    [chunks[i] for i in range(len(chunks))],
                                    argument_capacity=capacity,
                                    result_capacity=4 << 20,
                                    side_capacity=256 << 10,
                                    weight_bytes=groups * (32768 + weight_metadata),
                                    weight_side_bytes=groups * (1024 - weight_metadata),
                                )
                                aggregate = totals.setdefault(
                                    label,
                                    dict(
                                        feasible_matrices=0,
                                        weight_payload_bytes=0,
                                        source_argument_bytes=0,
                                        source_side_bytes=0,
                                        peak_side_bytes=0,
                                        reloads=0,
                                    ),
                                )
                                if result["feasible"]:
                                    aggregate["feasible_matrices"] += 1
                                    aggregate["reloads"] += result["weight_reloads"]
                                    aggregate["weight_payload_bytes"] += (
                                        result["weight_reloads"]
                                        * groups
                                        * panels
                                        * 32768
                                    )
                                    aggregate["source_argument_bytes"] += (
                                        sum(b.argument_bytes for b in chunks.values())
                                        * panels
                                    )
                                    aggregate["source_side_bytes"] += (
                                        sum(b.side_bytes for b in chunks.values())
                                        * panels
                                    )
                                    aggregate["peak_side_bytes"] = max(
                                        aggregate["peak_side_bytes"],
                                        max(b["side_bytes"] for b in result["batches"]),
                                    )
                                stream.write(
                                    json.dumps(
                                        dict(
                                            scenario=name,
                                            matrix=projection,
                                            control=label,
                                            result=result,
                                        ),
                                        separators=(",", ":"),
                                    )
                                    + "\n"
                                )
                                report["cases"] += 1
                        valid = {
                            k: v
                            for k, v in totals.items()
                            if v["feasible_matrices"] == len(variant["calls"])
                        }
                        if valid:
                            baseline = min(
                                (
                                    k
                                    for k in valid
                                    if k == "uniform" or k.startswith("binary")
                                ),
                                key=lambda k: valid[k]["weight_payload_bytes"],
                            )
                            selected = min(
                                valid, key=lambda k: valid[k]["weight_payload_bytes"]
                            )
                            report["frontiers"][name] = dict(
                                baseline=baseline,
                                selected=selected,
                                reduction_weight_reload_payload=1
                                - valid[selected]["weight_payload_bytes"]
                                / valid[baseline]["weight_payload_bytes"],
                            )
    report.update(
        status="complete", details=details.name, details_sha256=digest(details)
    )
    save_report(a.output / "report.json", report)


if __name__ == "__main__":
    main()
