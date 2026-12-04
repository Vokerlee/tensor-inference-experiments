"""Independent byte-level bank assembly and finite-service trace audit.

Does not import the bank packer, writer model or numerical producer. This
verifies the declared hypothetical layout/service contract, not physical
hardware timing, reader behavior, synthesis costs or energy.
"""

import argparse
from collections import deque
import gzip
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import source_provenance, save_report

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(directory, record):
    name = record["arrays"]
    require(Path(name).name == name, "array filename escapes its directory")
    path = directory / name
    require(digest(path) == record["arrays_sha256"], "array container identity changed")
    return np.load(path, allow_pickle=False)


def audit_service(events, deltas, record):
    """Check feasibility AND earliest admission, independently of jump scheduling."""
    admissions = np.cumsum(deltas.astype(np.int64))
    require(admissions.shape == events.shape, "service trace length mismatch")
    period, interval = record["service_period"], record["ingress_period"]
    capacity, latency = record["queue_capacity"], record["observer_latency"]
    outstanding = deque()
    previous, stalls, peak = latency - interval, 0, 0
    for index, (count, tick) in enumerate(zip(events, admissions, strict=True)):
        count, tick = int(count), int(tick)
        ready = max(latency + index * interval, previous + interval)
        require(tick >= ready, "vector admitted before it was ready")
        while outstanding and outstanding[0] <= tick - 1:
            outstanding.popleft()
        if tick > ready:
            require(
                len(outstanding) + count > capacity + 1,
                "nonminimal avoidable admission delay",
            )
        while outstanding and outstanding[0] <= tick:
            outstanding.popleft()
        require(len(outstanding) + count <= capacity + 1, "waiting capacity exceeded")
        completion = outstanding[-1] if outstanding else tick
        for _ in range(count):
            completion += period
            outstanding.append(completion)
        stalls += tick - ready
        peak = max(peak, max(0, len(outstanding) - 1))
        previous = tick
    finish = max(previous + 1, outstanding[-1] if outstanding else 0)
    require(finish == record["finish_tick"], "service completion differs")
    require(stalls == record["backpressure_ticks"], "backpressure total differs")
    require(
        peak == record["peak_waiting_transactions"] <= capacity, "peak queue differs"
    )
    require(
        int(events.sum(dtype=np.uint64)) == record["writer_transaction_count"],
        "writer count differs",
    )


def reference_words(vectors, classes, lengths):
    """Concatenate signed little-endian bytes per lane; no bit reservoir used."""
    chunks, offsets = [], [0]
    first = 0
    lanes = vectors.shape[1]
    for count in lengths:
        octets = (
            vectors[first : first + count]
            .astype("<i4")
            .view(np.uint8)
            .reshape(count, lanes, 4)
        )
        byte_mask = np.arange(4)[None, :] < (classes[first : first + count, None] // 8)
        packed = octets.transpose(1, 0, 2)[:, byte_mask]
        padded = np.pad(packed, ((0, 0), (0, (-packed.shape[1]) % 4)))
        words = np.ascontiguousarray(padded).view("<u4").reshape(lanes, -1).T
        chunks.append(words)
        offsets.append(offsets[-1] + len(words))
        first += count
    return np.concatenate(chunks), np.array(offsets, dtype=np.uint32)


def audit(args):
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "experiment_evidence.py", "array_evidence_audit.py")
    )
    evidence = json.loads((args.evidence / "report.json").read_text())
    require(evidence["status"] == "complete", "complete bank evidence required")
    raw_parent = gzip.decompress((args.parent / "report.json.gz").read_bytes())
    require(
        hashlib.sha256(raw_parent).hexdigest() == evidence["parent_report_sha256"],
        "parent report differs",
    )
    parent = json.loads(raw_parent)
    weights = {row["key"]: row for row in parent["weights"]}
    seen, byte_checks, services, mode_checks = set(), 0, 0, 0
    with load(args.evidence, evidence) as trace:
        for case in evidence["calls"]:
            key = case["call"], case["rounding"]
            require(
                key not in seen and key[1] in ("rne", "sr16"),
                "duplicate/unexpected bank case",
            )
            seen.add(key)
            call = parent["calls"][case["call"]]
            require(
                case["source_sha256"] == call["arrays_sha256"],
                "case source identity differs",
            )
            with load(args.parent, call) as arrays, load(
                args.parent, weights[call["checkpoint_key"]]
            ) as stored:
                q = arrays[case["rounding"] + "_integer_partials"]
                require(
                    array_identity(q) == case["partial_identity"],
                    "partial array identity differs",
                )
                fraction, exponent = np.frexp(arrays["source_scales"])
                require((fraction == 0.5).all(), "POT source scale required")
                exponent = (
                    (exponent - 1)[:, :, None] + stored["weight_exponents"][None]
                ).astype(np.int16)
            m, g, n = q.shape
            panels = n // 128
            cube = q.reshape(m, g, panels, 128)
            bounds = case["accumulation_bounds"]
            require(
                bounds["final_fp32_vectors"] == m * panels, "final vector count differs"
            )
            require(
                bounds["whole_sampled_output_state_bytes"] == m * n * 4,
                "accumulator state size differs",
            )
            require(
                bounds["one_panel_all_sampled_rows_state_bytes"] == m * 512,
                "panel state differs",
            )
            require(
                bounds["sram_accumulation_read_modify_write_transactions"]
                == m * panels * (2 * g - 1),
                "RMW baseline differs",
            )
            layouts = {row["name"]: row for row in case["layouts"]}
            require(
                set(layouts)
                == {
                    "continuous-mgn",
                    "continuous-gnm",
                    "gnm-streams",
                    "ngm-streams",
                    "per-vector",
                },
                "layout coverage differs",
            )
            for name, layout in layouts.items():
                require(
                    layout["order"]
                    == {
                        "continuous-mgn": "mgn",
                        "continuous-gnm": "gnm",
                        "gnm-streams": "gnm",
                        "ngm-streams": "ngm",
                        "per-vector": "mgn",
                    }[name],
                    "layout order label differs",
                )
                axes = {"mgn": (0, 1, 2), "gnm": (1, 2, 0), "ngm": (2, 1, 0)}[
                    layout["order"]
                ]
                vectors = cube.transpose(*axes, 3).reshape(-1, 128)
                exponents = exponent.transpose(*axes).reshape(-1)
                classes = np.where(
                    (vectors == 0).all(1),
                    0,
                    np.where(((vectors >= -32768) & (vectors <= 32767)).all(1), 16, 24),
                ).astype(np.uint8)
                require(
                    np.array_equal(trace[layout["widths_array"]], classes),
                    "width-class trace differs",
                )
                lengths = trace[layout["lengths_array"]].astype(int).tolist()
                expected = (
                    [m] * (g * panels)
                    if name.endswith("streams")
                    else [1] * len(vectors) if name == "per-vector" else [len(vectors)]
                )
                require(lengths == expected, "stream boundary trace differs")
                require(
                    {row["mode"] for row in layout["modes"]}
                    == {"adaptive", "fixed24", "fp32"},
                    "mode coverage differs",
                )
                for record in layout["modes"]:
                    mode = record["mode"]
                    bits = (
                        classes
                        if mode == "adaptive"
                        else np.full(
                            len(vectors),
                            24 if mode == "fixed24" else 32,
                            dtype=np.uint8,
                        )
                    )
                    offsets = np.concatenate(([0], np.cumsum(lengths)))
                    data_words = sum(
                        (int(bits[a:b].sum()) + 31) // 32
                        for a, b in zip(offsets[:-1], offsets[1:], strict=True)
                    )
                    directory = (
                        4 * (len(lengths) + 1)
                        if mode == "adaptive" and len(lengths) > 1
                        else 0
                    )
                    meta = (
                        0
                        if mode == "fp32"
                        else 10
                        + (3 if mode == "adaptive" else 2) * len(vectors)
                        + directory
                    )
                    meta_words = (meta + 511) // 512
                    require(
                        record["data_transactions"] == data_words
                        and record["metadata_bytes"] == meta,
                        "data/metadata count differs",
                    )
                    require(
                        record["offset_directory_bytes"] == directory,
                        "directory count differs",
                    )
                    require(
                        record["write_transactions"] == data_words + meta_words,
                        "write count differs",
                    )
                    require(
                        record["physical_store_bytes"]
                        == (data_words + meta_words) * 512,
                        "store bytes differ",
                    )
                    events = trace[record["events_array"]]
                    require(
                        len(events) == len(vectors)
                        and int(events.sum()) == data_words + meta_words,
                        "event trace totals differ",
                    )
                    expected_events = np.zeros(len(vectors), dtype=np.int64)
                    for a, b in zip(offsets[:-1], offsets[1:], strict=True):
                        prefix_bits = np.cumsum(bits[a:b].astype(np.int64))
                        expected_events[a:b] = np.diff(prefix_bits // 32, prepend=0)
                        expected_events[b - 1] += int(prefix_bits[-1] % 32 != 0)
                    if mode != "fp32":
                        meta_increments = np.full(
                            len(vectors), 3 if mode == "adaptive" else 2, dtype=np.int64
                        )
                        if directory:
                            meta_increments[offsets[1:] - 1] += 4
                        prefix_meta = (
                            10 + (4 if directory else 0) + np.cumsum(meta_increments)
                        )
                        expected_events += np.diff(prefix_meta // 512, prepend=0)
                        expected_events[-1] += int(prefix_meta[-1] % 512 != 0)
                    require(
                        np.array_equal(expected_events, events),
                        "per-vector transaction event trace differs",
                    )
                    if mode != "fp32":
                        words, word_offsets = reference_words(vectors, bits, lengths)
                        require(
                            digest_bytes(words.tobytes())
                            == record["bank_words_sha256"],
                            "independent bank-word bytes differ",
                        )
                        require(
                            digest_bytes(word_offsets.tobytes())
                            == record["offsets_sha256"],
                            "word-directory bytes differ",
                        )
                        header = struct.pack(
                            "<4sIH",
                            b"LBA1" if mode == "adaptive" else b"LBF1",
                            len(vectors),
                            128,
                        )
                        exbytes = exponents.astype("<i2").view(np.uint8).reshape(-1, 2)
                        if mode == "adaptive":
                            entries = (
                                np.column_stack((classes, exbytes))
                                .astype(np.uint8)
                                .tobytes()
                            )
                        else:
                            entries = exbytes.tobytes()
                        require(
                            digest_bytes(header + entries) == record["metadata_sha256"],
                            "independent metadata bytes differ",
                        )
                        byte_checks += 1
                    require(len(record["service"]) == 6, "service coverage differs")
                    combinations = {
                        (s["service_period"], s["queue_capacity"])
                        for s in record["service"]
                    }
                    require(
                        combinations == {(p, c) for p in (1, 2, 4) for c in (2, 4)},
                        "service configurations differ",
                    )
                    for service in record["service"]:
                        require(
                            service["observer_latency"]
                            == (2 if mode == "adaptive" else 0),
                            "observer scenario differs",
                        )
                        audit_service(
                            events, trace[service["admission_delta_array"]], service
                        )
                        services += 1
                    mode_checks += 1
    require(
        seen == {(i, r) for i in range(len(parent["calls"])) for r in ("rne", "sr16")},
        "case coverage incomplete",
    )
    result = {
        "status": "complete",
        "scope": __doc__,
        **provenance,
        "evidence_report_sha256": digest(args.evidence / "report.json"),
        "case_count": len(seen),
        "mode_ledger_checks": mode_checks,
        "independent_bank_byte_checks": byte_checks,
        "service_trace_checks": services,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(args.output / "report.json", result)
    print(result, flush=True)


def digest_bytes(values):
    return hashlib.sha256(values).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
