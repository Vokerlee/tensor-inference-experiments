"""Check narrowed exact-correction caches on the frozen endpoint source cohorts.

This extends the earlier weak FP32 result-cache screen, not a new reuse method.
INT16 entries and minimum-degree bypass change traffic costs, not quantization
or products. Contexts never mix Winograd planes, K groups or sampled calls.
Counts concern one representative N128 bank, not complete neural execution.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_carry_pattern_cache import replay
from carry_pattern_cache import simulate
from endpoint_affine_refinement import prepare
from experiment_evidence import save_report, source_provenance
from probe_header_endpoint_refinement import SOURCES as OLD_SOURCES
from probe_shared_affine_portability import cohorts

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "carry_pattern_cache.py",
            "audit_carry_pattern_cache.py",
            *OLD_SOURCES,
        )
    )
)
CONFIGURATIONS = (
    dict(
        name="bypass", kind="result", lines=0, result_bits=32, minimum_result_degree=1
    ),
    dict(
        name="fp32-result4",
        kind="result",
        lines=4,
        result_bits=32,
        minimum_result_degree=1,
    ),
    dict(
        name="int16-result8",
        kind="result",
        lines=8,
        result_bits=16,
        minimum_result_degree=1,
    ),
    dict(
        name="int16-result8-degree3",
        kind="result",
        lines=8,
        result_bits=16,
        minimum_result_degree=3,
    ),
    dict(
        name="int16-result16-degree3",
        kind="result",
        lines=16,
        result_bits=16,
        minimum_result_degree=3,
    ),
    dict(
        name="weight-row16",
        kind="weight-row",
        lines=16,
        result_bits=32,
        minimum_result_degree=1,
    ),
    dict(
        name="weight-row32",
        kind="weight-row",
        lines=32,
        result_bits=32,
        minimum_result_degree=1,
    ),
)
MAXIMUM_FIELDS = {"maximum_live_lines", "state_bytes"}


def contexts(high, family):
    """Keep the reduction axis fixed while varying only sampled source rows.

    Saved LTX shape is [sampled token, K group, K], NOT [plane, M, K].
    SANA shape is [Winograd plane, sampled window, K]. Neither is an assertion
    of the complete physical raster or token service order.
    """
    if family == "sana-dc-ae-post-f2":
        return [high[plane] for plane in range(high.shape[0])]
    if family == "ltx-denoiser-projection":
        return [high[:, group] for group in range(high.shape[1])]
    raise ValueError("recorded SANA or LTX family required")


def patterns(high):
    result = []
    for row in high:
        indices = np.flatnonzero(row)
        result.append(
            tuple((int(k), int(row[k])) for k in indices) if len(indices) else None
        )
    return result


def measure(entry, values, previous):
    assert array_identity(values) == previous["source_identity"]
    source = prepare(values, endpoint_provider="header")
    for name in ("low", "high", "centers", "steps", "formats"):
        assert (
            array_identity(getattr(source, name)) == previous[name + "_identity"]
        ), name
    streams = [patterns(rows) for rows in contexts(source.high, entry["family"])]
    cases = []
    for declared in CONFIGURATIONS:
        config = {k: v for k, v in declared.items() if k != "name"}
        aggregate = {}
        for stream in streams:
            settings = dict(
                config, cohort=len(stream), replacement="lru", maximum_coefficient=2
            )
            observed = simulate(stream, **settings)
            assert observed == replay(stream, dict(threshold=4, **settings))
            for k, v in observed.items():
                aggregate[k] = (
                    max(aggregate.get(k, 0), v)
                    if k in MAXIMUM_FIELDS
                    else aggregate.get(k, 0) + v
                )
        total = (
            aggregate["rhs_read_bytes"]
            + aggregate["local_value_read_bytes"]
            + aggregate["local_value_write_bytes"]
        )
        aggregate["total_payload_read_write_bytes"] = total
        aggregate["direct_payload_read_bytes"] = (
            aggregate["baseline_vector_steps"] * 128
        )
        cases.append(dict(configuration=declared, counts=aggregate))
    assert cases[0]["counts"]["baseline_vector_steps"] == int(
        np.count_nonzero(source.high)
    )
    return dict(
        source_identity=array_identity(values),
        source_rows=int(source.steps.size),
        contexts=len(streams),
        sampled_rows_per_context=[len(s) for s in streams],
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
            measure(entry, values, previous)
            for values, previous in zip(cohorts(entry), entry["groups"], strict=True)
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
    result = dict(
        status="complete",
        **provenance,
        source_report=str(args.source),
        source_report_sha256=digest(args.source),
        entries=entries,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        limitations=[
            "Same 336 saved sources, unchanged endpoint decisions; no full model, new trajectory or task-quality claim.",
            "Source contexts use identical weights only: LTX four sampled tokens are transposed across K groups; no cross-plane, K-group, layer, step or call reuse.",
            "One representative N128 weight bank is counted. No multiplied full-network traffic or device cycle claim.",
            "All contexts are cold and fully associative LRU; sparse patterns retain signed coefficients, and smaller-than-minimum degrees compute directly without allocation.",
            "INT16 correction results fit the declared bounded domain, but no actual target cache, ports, narrowing path, tags, replacement logic, physical timing or energy is implemented.",
            "Payload counts include miss fills and hit reads; comparison counts and state bytes are separate. Weight rows are already resident on chip, so these are not avoided DRAM transfers.",
            "Approximately matched state controls use 4FP32/8INT16 result entries and16W8 rows; exact state bytes differ by tag inventory and are recorded.",
        ],
    )
    save_report(output / "report.json", result)
    print(
        json.dumps(
            dict(
                status="complete",
                entries=len(entries),
                maximum_rss_kib=result["maximum_rss_kib"],
            )
        )
    )


if __name__ == "__main__":
    main()
