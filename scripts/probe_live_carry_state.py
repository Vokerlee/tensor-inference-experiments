"""Screen one live correction state on the unchanged frozen endpoint sources.

No network/weights are loaded. Exact packet reconstruction and an independent
dense transition oracle preserve every HIGH, original format and old source
identity. Counts price source comparisons/history plus constant live state;
they do not establish register service, cycles, energy or full-token reuse.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from endpoint_affine_refinement import prepare
from experiment_evidence import save_report, source_provenance
from live_carry_state import DELTA, decode_high, encode, packets
from probe_narrow_carry_cache import SOURCES as OLD_SOURCES, contexts
from probe_shared_affine_portability import cohorts

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys((Path(__file__).name, "live_carry_state.py", *OLD_SOURCES))
)
MAXIMUM_FIELDS = {
    "maximum_emitted_coefficient",
    "maximum_delta_chain",
    "maximum_rows_since_direct_seed",
    "proposed_receiver_register_bytes",
    "proposed_source_history_bytes",
}


def verify(high, formats, encoded):
    previous = np.zeros(high.shape[-1], np.int16)
    valid = False
    entries = direct_rows = delta_rows = exact_rows = empty_rows = 0
    for current, fmt, (mode, actual) in zip(
        high, formats, packets(encoded), strict=True
    ):
        expected = current.astype(np.int16)
        degree = int(np.count_nonzero(expected))
        if degree == 0:
            assert mode == int(fmt) and not actual
            empty_rows += 1
            continue
        delta = expected - previous
        delta_cost = np.count_nonzero(delta) + np.count_nonzero(np.abs(delta) == 3)
        use_delta = valid and delta_cost < degree
        chosen = delta if use_delta else expected
        positions = np.flatnonzero(chosen)
        packet = tuple((int(k), int(chosen[k])) for k in positions)
        assert mode == int(fmt) | (DELTA if use_delta else 0)
        assert actual == packet
        entries += len(packet)
        delta_rows += use_delta
        direct_rows += not use_delta
        exact_rows += use_delta and not packet
        previous[:] = expected
        valid = True
    for key, value in dict(
        emitted_entries=entries,
        direct_rows=direct_rows,
        delta_rows=delta_rows,
        exact_reuse_rows=exact_rows,
        zero_bypass_rows=empty_rows,
    ).items():
        assert encoded.statistics[key] == value, key
    rebuilt, original_formats = decode_high(encoded, high.shape[-1])
    np.testing.assert_array_equal(rebuilt, high)
    np.testing.assert_array_equal(original_formats, formats)
    assert encoded.payload.nbytes == 2 * len(high) + 2 * entries
    assert encoded.statistics["shift_add_vector_operations"] <= np.count_nonzero(high)


def observe(entry, values, previous):
    assert array_identity(values) == previous["source_identity"]
    selected = prepare(values, endpoint_provider="header")
    for name in ("low", "high", "centers", "steps", "formats"):
        assert (
            array_identity(getattr(selected, name)) == previous[name + "_identity"]
        ), name
    high_contexts = contexts(selected.high, entry["family"])
    format_contexts = contexts(selected.formats[..., None], entry["family"])
    total = {}
    for high, formats in zip(high_contexts, format_contexts, strict=True):
        formats = formats[:, 0]
        encoded = encode(high, formats)
        verify(high, formats, encoded)
        for k, v in encoded.statistics.items():
            total[k] = (
                max(total.get(k, 0), v) if k in MAXIMUM_FIELDS else total.get(k, 0) + v
            )
    return dict(
        source_identity=array_identity(values),
        contexts=len(high_contexts),
        statistics=total,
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
            "Same saved 336 cases and source order, not a complete token/raster trajectory or changed quantization policy.",
            "All original LOW/HIGH/center/scale/format identities are checked; every emitted stream also matches an independent dense transition oracle and reconstructs original HIGH/formats.",
            "Bit7 in the already byte-sized source mode field declares differential packets; the count byte and two-byte index/coefficient entries remain explicit. Scales, centers and dense LOW payloads are unchanged additional costs.",
            "One fixed active padded N128 weight bank is assumed per context, without inspecting weight zeros/support or full-panel fanout.",
            "No associative result cache/fill is modeled; a proposed live FP32 accumulator reserves512B and source history16B per active context. Actual registers, accesses, queues, lifetime, parallel context replication, decoding and ports remain paid implementation questions.",
            "No actual receiving product, physical target pipeline, cycle, area or energy result is measured by this source-only screen.",
            "Differential partial-sum reuse is established, including ISTS/TA; the identity and source-only work reduction are not novelty claims.",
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
