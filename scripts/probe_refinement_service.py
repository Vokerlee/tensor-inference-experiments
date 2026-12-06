"""Conditional correction-subsystem projections from audited decoder row traces.

No neural execution or clock inference. Record context pinning/draining,
finite ordered result retention and declared service-rate alternatives.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import resource
import time

import numpy as np

from array_evidence_audit import digest
from audit_cpu_sana_post_controls import audit
from experiment_evidence import save_report, source_provenance
from refinement_service import Configuration, events, simulate

ROOT = Path(__file__).resolve().parents[1]
PROFILES = (
    (8, 4, 0, "pin"),
    (8, 4, 0, "drain"),
    (32, 4, 0, "pin"),
    (32, 4, 0, "drain"),
    (32, 2, 0, "pin"),
    (32, 4, 256, "pin"),
    (32, 4, 256, "drain"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            "probe_refinement_service.py",
            "refinement_service.py",
            "audit_cpu_sana_post_controls.py",
            "audit_cpu_sana_quantization.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    checked = audit(args.source)
    source = json.loads(args.source.read_text())
    assert source["settings"]["record_rows"] and source["settings"][
        "degree_limits"
    ] == [1, 2, 4, 8]
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        source_audit=checked,
        cases=[],
        limitations=[
            "Conditional subsystem stress model of saved software-batch order, not an optimal physical loop schedule, circuit, measured cycles or energy.",
            "Array period4 and correction-step2/4 ticks are declared ratios, not CPU/GPU timing or known hardware vector width.",
            "Zero context gap supplies saturated arrivals; gap256 supplies64 array-periods of common programming/preparation delay. Neither gap is measured target programming time.",
            "All rows retire in issue order. Zero-correction rows can hold results behind corrected rows. Arithmetic/selection remain unchanged, so this projection reuses existing quality.",
            "Pinning retains old correction weight banks/scales; drain waits at context changes. Peak bank inventory may overlap an existing ARG cache; never add a duplicate cache or assume free replacement.",
            "Correction-result records include512B LOW I32,4B source scale,16B position tags,1B count and2B per maximum sparse entry, aligned to16B. This is a declared representation, not a laid-out circuit.",
            "Common FP32 transforms, dual encodings, vector merges/scales/inverse, dependent ports, bank conflicts and result writes still cost service; this is not full end-to-end NPU latency.",
        "LOW availability and correction launch are synchronized here. Dispatching correction from source ahead of the actual matrix-output latency may change join buffers and stalls; that stronger pipeline control is separate and unimplemented.",
            "General64MiB,sharedARG2MiB,RESULT2MiB and source/weight/result coexistence are not proved by an isolated queue or bank-byte count. Native INT8 remains a proposed backend.",
        ]
    )
    started = time.monotonic()
    save_report(output / "report.json", report)
    for case in source["cases"]:
        if not case["mode"].startswith("adaptive9-"):
            continue
        path = args.source.parent / case["row_trace"]["arrays"]
        assert digest(path) == case["row_trace"]["arrays_sha256"]
        with np.load(path, allow_pickle=False) as arrays:
            contexts, degrees = events(case, arrays)
        record = dict(
            mode=case["mode"],
            quality=case["quality"],
            issued_vectors=case["issued_vectors"],
            selected_degree_histogram=np.bincount(degrees, minlength=9).tolist(),
            profiles=[],
        )
        report["cases"].append(record)
        for capacity, step, gap, lifetime in PROFILES:
            config = Configuration(
                queue_rows=capacity,
                correction_step_ticks=step,
                context_gap_ticks=gap,
                bank_lifetime=lifetime,
                degree_limit=int(case["mode"][-1]),
            )
            record["profiles"].append(
                dict(
                    configuration=asdict(config),
                    result=simulate(contexts, degrees, config),
                )
            )
            save_report(output / "report.json", report)
            print(
                json.dumps(dict(mode=case["mode"], profiles=len(record["profiles"]))),
                flush=True,
            )
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - started,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
