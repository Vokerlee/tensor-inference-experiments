"""Replay control bytes and cache transfers from exact accumulator evidence.

Expanded working sets repeat the selected records as a synthetic locality
stress, not newly measured neural-network rows. Counts are assumed physical
line transfers, not cycles or energy. Final control state is dead after the
last feedback read, so dirty cached records can be discarded then.
"""

import argparse
import hashlib
from pathlib import Path
import struct

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from metadata_line_cache import RecordCache
from probe_integer_partial_codec import load_arrays, read_parent


ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = (
    ("sample-resident", 1, "sequential", 1, False),
    ("sample-owner-switch", 1, "sequential", 1, True),
    ("expanded-sequential", 8, "sequential", 1, False),
    ("expanded-interleaved", 8, "interleaved", 1, False),
    ("expanded-cache-resident", 8, "interleaved", 8, False),
)


def control_bytes(words, exponents, group, panel):
    return struct.pack(
        "<B4h7x",
        int(words[group, panel] == 3),
        *(int(value) for value in exponents[group, :, panel]),
    )


def replay(
    words, exponents, *, repetitions=1, order="sequential", lines=1, flush=False
):
    groups, panels = words.shape
    if groups < 2 or panels % 32 or exponents.shape != (groups, 4, panels):
        raise ValueError("aligned 32-record lines and at least two reductions required")
    if not np.isin(words, (3, 4)).all() or repetitions not in (1, 8):
        raise ValueError("validated raw/INT24 widths and bounded repetitions required")
    records = panels * repetitions
    line_count = records // 32
    if order == "sequential":
        traversal = list(range(records))
    elif order == "interleaved":
        traversal = [
            offset + 32 * line for offset in range(32) for line in range(line_count)
        ]
    else:
        raise ValueError("unknown record order")
    cache = RecordCache(records, lines=lines)
    verified_reads = 0
    for group in range(groups):
        for record in traversal:
            panel = record % panels
            if group:
                expected = control_bytes(words, exponents, group - 1, panel)
                if cache.read(record) != expected:
                    raise ValueError(
                        "cache lost or changed preceding FP32-state control"
                    )
                verified_reads += 1
            if group < groups - 1:
                cache.write(record, control_bytes(words, exponents, group, panel))
        if flush:
            cache.flush()
    cache.discard_dead()
    counts = cache.counts()
    # Independent closed forms for the declared aligned, cyclic traversals.
    if not flush and lines >= line_count:
        expected_reads, expected_writes = line_count, 0
    elif order == "sequential" or flush and line_count == 1:
        expected_reads, expected_writes = groups * line_count, (groups - 1) * line_count
    elif order == "interleaved" and lines == 1:
        expected_reads, expected_writes = groups * records, (groups - 1) * records
    else:
        raise ValueError("unsupported independent transfer-count audit geometry")
    if (counts["read_transactions"], counts["write_transactions"]) != (
        expected_reads,
        expected_writes,
    ):
        raise ValueError("write-back trace differs from independent closed-form counts")
    return dict(
        **counts,
        verified_previous_control_reads=verified_reads,
        closed_form_reads=expected_reads,
        closed_form_writes=expected_writes,
        repetitions=repetitions,
        record_order=order,
        flush_each_reduction=flush,
        record_count=records,
        cache_lines=lines,
        cache_tags_lru_valid_dirty_cost="not synthesized; data capacity alone is counted",
    ), np.array(cache.transfers, dtype=np.int32).reshape(-1, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "metadata_line_cache.py",
            "probe_integer_partial_codec.py",
            "integer_partial_codec.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    parent, parent_sha = read_parent(args.evidence)
    if parent["status"] != "complete":
        raise ValueError("complete recurrent-state evidence required")
    arrays, rows = {}, []
    args.output.mkdir(parents=True, exist_ok=False)
    for record in parent["calls"]:
        with load_arrays(args.evidence, record) as stored:
            for name, repetitions, order, lines, flush in SCENARIOS:
                counts, transfers = replay(
                    stored["written_words"],
                    stored["selected_exponent"],
                    repetitions=repetitions,
                    order=order,
                    lines=lines,
                    flush=flush,
                )
                key = hashlib.sha256(transfers.tobytes()).hexdigest()
                arrays[key] = transfers
                data_bytes = record["actual_feedback_data_words"] * 512 * repetitions
                rows.append(
                    dict(
                        call=record["call"],
                        rounding=record["rounding"],
                        control=record["control"],
                        scenario=name,
                        transfers_array=key,
                        parent_arrays_sha256=record["arrays_sha256"],
                        baseline_fp32_feedback_bytes=record["baseline_feedback_bytes"]
                        * repetitions,
                        data_feedback_bytes=data_bytes,
                        total_feedback_bytes=data_bytes + counts["transfer_bytes"],
                        **counts,
                    )
                )
        print(
            "Checked", record["call"], record["rounding"], record["control"], flush=True
        )
    np.savez_compressed(args.output / "transfers.npz", **arrays)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            parent_report_sha256=parent_sha,
            calls=rows,
            arrays="transfers.npz",
            arrays_sha256=digest(args.output / "transfers.npz"),
            unique_transfer_arrays=len(arrays),
            limitations=[
                "Read allocation, full-line dirty writeback and modeled LRU, not hardware timing",
                "Expanded records repeat samples; no new model rows or measured hardware output order",
                "Terminal metadata is dead; discard is invalid if another consumer needs it",
                "Data access totals inherited from the independently audited FP32-state experiment",
                "Cache data bytes exclude tag, dirty, valid and LRU logic cost",
                "Near-core retention may eliminate data feedback completely",
            ],
        ),
    )


if __name__ == "__main__":
    main()
