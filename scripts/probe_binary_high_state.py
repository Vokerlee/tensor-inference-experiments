"""Preserve the strong uniform affine9 quantizer while changing HIGH execution.

This source-only gate checks whether one retained correction can avoid dense
HIGH array vectors. Every source code/step/zero point matches independent
arithmetic. Counts are declared fixed-bank work, not target energy or cycles.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_bounded_ltx_refinement import direct_sources
from binary_high_state import DENSE, DELTA, SPARSE, ZERO, prepare
from experiment_evidence import save_report, source_provenance
from probe_live_carry_state import SOURCES as OLD_SOURCES
from probe_narrow_carry_cache import contexts
from probe_shared_affine_portability import cohorts
from unsigned_affine9 import encode

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "binary_high_state.py",
            "unsigned_affine9.py",
            *OLD_SOURCES,
        )
    )
)


def verify(schedule, *, live=True):
    previous = None
    dense = sparse = delta = avoided = 0
    for current, route, updates in zip(
        schedule.high, schedule.routes, schedule.updates, strict=True
    ):
        count = int(np.count_nonzero(current))
        old = ZERO if count == 0 else SPARSE if count <= 4 else DENSE
        expected = old
        difference = None if previous is None else current.astype(np.int16) - previous
        if live and count and difference is not None:
            changed = int(np.count_nonzero(difference))
            if changed < count and changed <= 4:
                expected = DELTA
        assert int(route) == expected
        if expected in (SPARSE, DELTA):
            vector = difference if expected == DELTA else current
            actual = tuple((int(k), int(vector[k])) for k in np.flatnonzero(vector))
            assert updates == actual
            if expected == DELTA:
                rebuilt = previous.copy()
                for k, sign in updates:
                    rebuilt[k] += sign
                np.testing.assert_array_equal(rebuilt, current)
        else:
            assert not updates
        dense += expected == DENSE
        sparse += len(updates) if expected == SPARSE else 0
        delta += len(updates) if expected == DELTA else 0
        avoided += old == DENSE and expected != DENSE
        if count:
            previous = current.astype(np.int16)
    assert schedule.statistics["dense_vectors"] == dense
    assert schedule.statistics["direct_sparse_steps"] == sparse
    assert schedule.statistics["delta_steps"] == delta
    assert schedule.statistics["baseline_dense_vectors"] - dense == avoided


def observe(entry, values, previous):
    assert array_identity(values) == previous["source_identity"]
    source = encode(values)
    direct = direct_sources(values)["uniform-affine9-unsigned"]
    for actual, expected in zip(
        (source.codes, source.steps, source.centers), direct, strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
    high = (source.codes >> 8).astype(np.uint8)
    low_vectors = int(np.any((source.codes & 255) != 0, axis=-1).sum())
    cases = []
    for complement, live in (
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    ):
        total = {}
        histories = contexts(high, entry["family"])
        center_contexts = contexts(source.centers[..., None], entry["family"])
        for rows, centers in zip(histories, center_contexts, strict=True):
            schedule = prepare(rows, tail_complement=complement, live=live)
            verify(schedule, live=live)
            np.testing.assert_array_equal(
                schedule.high.astype(np.int16) + schedule.complements[:, None], rows
            )
            for k, v in schedule.statistics.items():
                total[k] = (
                    max(total.get(k, 0), v)
                    if k.startswith(("maximum", "minimum"))
                    else total.get(k, 0) + v
                )
            original = centers[:, 0]
            changed = original.astype(np.int32) + 256 * schedule.complements.astype(
                np.int32
            )
            for key, value in dict(
                original_offset_rows=np.count_nonzero(original),
                offset_rows=np.count_nonzero(changed),
                added_offset_rows=np.count_nonzero((original == 0) & (changed != 0)),
                removed_offset_rows=np.count_nonzero((original != 0) & (changed == 0)),
            ).items():
                total[key] = total.get(key, 0) + int(value)
        total["unchanged_low_vectors"] = low_vectors
        total["array_vectors"] = low_vectors + total["dense_vectors"]
        total["fixed_array_egress_word_bytes"] = 512 * total["array_vectors"]
        cases.append(dict(tail_complement=complement, live=live, statistics=total))
    return dict(
        source_identity=array_identity(values),
        affine9_identities={
            name: array_identity(a)
            for name, a in zip(("codes", "steps", "centers"), direct, strict=True)
        },
        cases=cases,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(args.source.read_text())
    assert parent["status"] == "complete" and len(parent["entries"]) == 336
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    entries = []
    for index, entry in enumerate(parent["entries"]):
        groups = [
            observe(entry, value, previous)
            for value, previous in zip(cohorts(entry), entry["groups"], strict=True)
        ]
        entries.append(
            dict(
                source_index=index,
                family=entry["family"],
                operation=entry.get("operation"),
                groups=groups,
            )
        )
        if len(entries) % 24 == 0:
            print(json.dumps(dict(entries=len(entries))), flush=True)
    report = dict(
        status="complete",
        **provenance,
        source_report=str(args.source),
        source_report_sha256=digest(args.source),
        entries=entries,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        limitations=[
            "Same frozen 336 source cases. Uniform affine9 codes, steps and centers are independently verified and unchanged; this screen loads no receiving weights and measures no task output.",
            "One fixed active padded N128 bank per context, four sampled LTX tokens or recorded SANA window order. No full-stream, zero-weight/support or all-panel energy claim.",
            "Binary HIGH state is seeded by required dense or sparse HIGH execution, not an extra policy matmul. All LOW and zero-point compensation work remains.",
            "Sparse/delta update cap4 matches the earlier declared route. Fewer array events may add vector/gather work and dependencies; they are not a cycle or energy comparison.",
            "Proposed packet byte counts use explicit modes, counts, byte indices, delta signs and dense HIGH bitmaps. These formulas are not a serialized hardware wire format or bank schedule.",
            "A 512B FP32 register reservation is conservative; the exact INT16 result payload is256B but physical packing, conversions, accesses, queues and context replication are not implemented.",
            "Array egress byte counts mean128FP32 words per declared issued vector, not mandatory external/SRAM writes or cost of a possible fused accumulation alternative.",
            "Tail-complement is an exact frequent-symbol compensation control: when at most four HIGH zeros remain, recode HIGH to HIGH-1 and add256 to the existing center. Codes and represented real values are unchanged; new offset rows and extra zero-tail observations are recorded.",
            "Differential/bit-pattern reuse is established prior; this is a scoped current-source execution experiment, not a novelty claim.",
        ],
    )
    save_report(output / "report.json", report)
    print(
        json.dumps(
            dict(
                status="complete",
                entries=len(entries),
                maximum_rss_kib=report["maximum_rss_kib"],
            )
        )
    )


if __name__ == "__main__":
    main()
