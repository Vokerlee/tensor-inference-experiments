"""Project source-early correction and LOW-latency join requirements.

No backpressure is applied: profiles expose the holding state needed for the
declared source arrival stream. Exceeding an arena rules out that protocol/rate,
not every alternative implementation or schedule.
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
from refinement_early_join import Configuration, project_layers
from refinement_service import events

ROOT = Path(__file__).resolve().parents[1]
PROFILES = tuple(
    (latency, step, gap)
    for latency in (0, 256, 1024)
    for step in (2, 4)
    for gap in (0, 256)
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            "probe_refinement_early_join.py",
            "refinement_early_join.py",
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
            "Each selected materialized layer drains before the next layer source becomes available. Completion totals cover only selected operators; intervening network work and true inter-layer fusion are outside this model.",
            "Same audited decoder source decisions and numerical quality; no new model execution, prompts or original-resolution validation.",
            "Fixed source issue period4, correction-step2/4, LOW latency0/256/1024 and context-gap0/256 ticks are abstract ratios, not measured NPU timing or native INT8 capability.",
            "Source-early dispatch uses the existing software-batch context order. Matrix pipeline latency and programming constraints of a concrete array remain unspecified.",
            "Unlimited holding and no backpressure expose requirements for this nominal schedule. Completion ratio is not finite-buffer NPU latency; failure of a payload fit does not rule out a different schedule.",
            "LOW wait intervals include zero-correction rows blocked by ordered retirement. Ready HIGH intervals end when LOW arrives; interval union avoids double-counting the same row at the join.",
            "Peak vector payloads exclude tags, scale state, correction accumulators, common inverse/output workspace and physical alignment; a payload below2MiB is not a complete RESULT fit.",
            "Pinned full-bank inventory includes32768B codes+512B scales per live context/current bank. It can overlap existing ARG cache; source and other live data still share2MiB.",
            "Copying required W rows is an alternative protocol, not an additional cache credited for free. Entire copied packets are held until correction completion; writes and later reads are paid separately.",
            "The copy alternative excludes common W-scale lifetime and port/bank/transfer scheduling. Copying, computation and joining may add service beyond this model; this is not energy.",
        ],
    )
    start = time.monotonic()
    save_report(output / "report.json", report)
    for case in source["cases"]:
        if not case["mode"].startswith("adaptive9-"):
            continue
        path = args.source.parent / case["row_trace"]["arrays"]
        assert digest(path) == case["row_trace"]["arrays_sha256"]
        with np.load(path, allow_pickle=False) as arrays:
            contexts, degrees = events(case, arrays)
        row = dict(
            mode=case["mode"],
            quality=case["quality"],
            issued_vectors=case["issued_vectors"],
            profiles=[],
        )
        report["cases"].append(row)
        for latency, step, gap in PROFILES:
            config = Configuration(
                low_latency_ticks=latency,
                correction_step_ticks=step,
                context_gap_ticks=gap,
                degree_limit=int(case["mode"][-1]),
            )
            projection = project_layers(contexts, degrees, config)
            assert projection["result"]["array_vectors"] == case["issued_vectors"]
            for measured, layer in zip(
                projection["layers"], case["layers"], strict=True
            ):
                measured["layer"] = layer["layer"]
            row["profiles"].append(dict(configuration=asdict(config), **projection))
            save_report(output / "report.json", report)
            print(
                json.dumps(dict(mode=case["mode"], profiles=len(row["profiles"]))),
                flush=True,
            )
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - start,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
