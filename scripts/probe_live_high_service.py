"""Replay conditional HIGH-register service on verified consecutive operands.

Each context is cold and drained. We evaluate a fixed scheduling policy, not
an optimal scheduler, target latency or a physical energy implementation.
All per-context outcomes, including regressions, are retained as gzip JSONL.
"""

import argparse
from dataclasses import asdict, replace
import gzip
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from binary_high_state import prepare
from experiment_evidence import complete_report, save_report, source_provenance
from live_high_service import Configuration, simulate
from unsigned_affine9 import encode

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name, "live_high_service.py", "binary_high_state.py",
    "unsigned_affine9.py", "post_affine_control.py", "producer_affine_quant.py",
    "array_evidence_audit.py", "experiment_evidence.py",
)


def scenarios():
    cases = []
    for latency in (16, 128, 256):
        for vector in (1, 4):
            for shared_arg in (False, True):
                cases.append((Configuration(
                    array_latency=latency, vector_period=vector,
                    shared_argument_port=shared_arg,
                ), 1))
    for vector in (1, 4):
        for shared_arg in (False, True):
            cases.append((Configuration(
                vector_period=vector, shared_argument_port=shared_arg,
                shared_join_unit=False,
            ), 1))
            cases.append((Configuration(
                vector_period=vector, shared_argument_port=shared_arg,
            ), 4))
    return cases


def add(summary, direct, live):
    summary["contexts"] = summary.get("contexts", 0) + 1
    key = "live_faster" if live["completion_ticks"] < direct["completion_ticks"] else "equal" if live["completion_ticks"] == direct["completion_ticks"] else "live_slower"
    summary[key] = summary.get(key, 0) + 1
    for label, stats in (("direct", direct), ("live", live)):
        output = summary.setdefault(label, {})
        for name, value in stats.items():
            if isinstance(value, dict):
                continue
            output[name] = max(output.get(name, 0), value) if name.startswith(("peak_", "receiver_")) else output.get(name, 0) + value


def capacity(tile, width, pending, *, live, receiver_state_bytes=None):
    """Explicit alternative queue placements; no proposed path is presumed real."""
    output = tile * width * 4
    weights = (256 * 128 + 128 * 6 + 64) * (width // 128)
    # Keep raw BF16 for other consumers plus fixed9 codes and16B row metadata.
    source = tile * (512 + 288 + 16)
    fixed_arg = weights + source + (33 if live else 0)
    return dict(
        output_partial_bytes=output,
        pending_temporary_bytes=pending,
        output_plus_fifo_result_bytes=output + pending,
        result_2mib_fit=output + pending <= 2 * 1024**2,
        proposed_arg_fifo_bytes=fixed_arg + pending,
        proposed_arg_fifo_2mib_fit=fixed_arg + pending <= 2 * 1024**2,
        register_bytes=(512 if live else 0) if receiver_state_bytes is None else receiver_state_bytes,
        arg_fifo_requires_separate_proposed_write_and_read_path=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", nargs="+", type=Path, required=True)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot-state", action="store_true")
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--degree-limit", type=int, choices=(0, 1, 2, 4), default=4)
    parser.add_argument("--core-scenarios", action="store_true")
    parser.add_argument("--tiles", type=int, nargs="+", choices=(64, 128), default=[64, 128])
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    screen = json.loads(args.screen.read_text())
    audit = json.loads(args.audit.read_text())
    assert screen["status"] == audit["status"] == "complete"
    assert audit["source_report_sha256"] == digest(args.screen)
    assert all(row["all_independent_checks_match"] for row in audit["entries"])
    verified = {(e["step"], e["block"], e["operation"]): e for e in screen["entries"]}
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running", scope=__doc__, **provenance,
        snapshot_state=args.snapshot_state, reference_only=args.reference_only,
        degree_limit=args.degree_limit,
        screen_report_sha256=digest(args.screen),
        audit_report_sha256=digest(args.audit), captures=[], entries=[],
        limitations=[
            "Abstract issue periods/latencies, not target cycles or measured energy; one fixed dispatcher and fully drained cold contexts.",
            "Independent FIFO accesses are assumed. Required payloads, traffic and simultaneous reads/writes are reported; no SRAM bank or output-port feasibility is asserted.",
            "One LOW job per row is valid for this verified cohort; zero LOW rows are rejected rather than silently overcounted.",
            "State remains owned until its consuming join completes. Pipelined early consumption and other dispatch policies are separate alternatives.",
            "Source periods model an additional live observer throughput cost but do not validate its circuit or switching energy.",
            "Capacity scenarios reserve FP32 full-width output partials and separate pending integer products. Aliasing changes arithmetic ordering and requires independent numerical proof.",
            "ARG queue placement is a proposed additional route, not an asserted existing hardware capability. No free new memory or port is credited.",
            "Snapshot mode pays a separate 512B copy per changed sparse/delta outcome, state-commit service and two-byte row references. Exact repeats share an immutable retained HIGH result; all consumer lifetimes are charged.",
            "Reference-only mode uses exact mask matches and existing direct HIGH FIFO products, without a HIGH arithmetic register, commits or copies. It pays two-byte row references and retains each previous product until its next source comparison as well as all output consumers.",
        ],
    )
    target = args.output / "report.json"
    seen = set()
    for directory in args.capture:
        parent = complete_report(directory)
        assert any(p["report_sha256"] == digest(directory / "report.json") for p in screen["parents"])
        report["captures"].append(dict(directory=str(directory), report_sha256=digest(directory / "report.json")))
        for call in parent["calls"]:
            key = (call["step"], call["block"], call["operation"])
            assert key not in seen and call["anchors_match_bytes"]
            seen.add(key)
            assert verified[key]["arrays_sha256"] == call["arrays_sha256"]
            path = directory / call["arrays"]
            assert digest(path) == call["arrays_sha256"]
            with np.load(path) as arrays:
                bits = arrays["bf16_bits"]
                assert array_identity(bits) == call["bf16_bits_identity"]
                values = (bits.astype(np.uint32) << 16).view(np.float32)
            batch, tokens, width = values.shape
            source = encode(values.reshape(batch, tokens, width // 256, 256).transpose(0, 2, 1, 3).reshape(-1, tokens, 256))
            assert np.all(np.any((source.codes & 255) != 0, axis=-1))
            high = (source.codes >> 8).astype(np.uint8).reshape(batch, width // 256, tokens, 256)
            filename = f"entry{len(report['entries']):02d}-contexts.jsonl.gz"
            summaries = {}
            with gzip.open(args.output / filename, "wt", encoding="utf-8") as stream:
                for tile in args.tiles:
                    previous = next(c for c in verified[key]["controls"] if c["tile"] == tile and not c["sampled"])
                    counts = [dict(array_vectors=0, sparse_steps=0) for _ in range(2)]
                    for b in range(batch):
                        for k in range(width // 256):
                            for start in range(0, tokens, tile):
                                masks = high[b, k, start:start + tile]
                                plans = [prepare(masks, tail_complement=True, live=live, degree_limit=args.degree_limit, delta_limit=0 if args.reference_only else None) for live in (False, True)]
                                for index, plan in enumerate(plans):
                                    counts[index]["array_vectors"] += len(masks) + plan.statistics["dense_vectors"]
                                    counts[index]["sparse_steps"] += plan.statistics["direct_sparse_steps"] + plan.statistics["delta_steps"]
                                for index, (configuration, live_source) in enumerate(scenarios()):
                                    if args.core_scenarios and (configuration.array_latency != 128 or live_source != 1):
                                        continue
                                    configuration = replace(configuration, snapshot_state=args.snapshot_state, reference_only=args.reference_only)
                                    direct, _, _ = simulate(plans[0], configuration, live=False)
                                    live, _, _ = simulate(plans[1], replace(configuration, source_period=live_source), live=True)
                                    label = f"m{tile}-case{index:02d}"
                                    summary = summaries.setdefault(label, dict(tile=tile, configuration=asdict(configuration), live_source_period=live_source, totals={}))
                                    add(summary["totals"], direct, live)
                                    record = dict(tile=tile, case=index, batch=b, k_group=k, first_row=start, direct=direct, live=live)
                                    json.dump(record, stream, allow_nan=False, separators=(",", ":"))
                                    stream.write("\n")
                    for index, old_index in ((0, 2), (1, 3)):
                        old = previous["cases"][old_index]["statistics"]
                        if args.degree_limit == 4 and not args.reference_only:
                            assert counts[index]["array_vectors"] == old["array_vectors"]
                            assert counts[index]["sparse_steps"] == old["direct_sparse_steps"] + old["delta_steps"]
            for summary in summaries.values():
                summary["capacity"] = {
                    label: capacity(summary["tile"], 4096, summary["totals"][label]["peak_temporary_payload_bytes"], live=label == "live", receiver_state_bytes=summary["totals"][label]["receiver_state_reservation_bytes"])
                    for label in ("direct", "live")
                }
            report["entries"].append(dict(
                step=key[0], block=key[1], operation=key[2],
                details=filename, details_sha256=digest(args.output / filename),
                summaries=list(summaries.values()),
            ))
            save_report(target, report)
            print("SERVICE", *key, flush=True)
    assert seen == set(verified)
    report.update(status="complete", maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save_report(target, report)


if __name__ == "__main__":
    main()
