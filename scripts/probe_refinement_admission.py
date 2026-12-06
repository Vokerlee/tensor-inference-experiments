"""Frozen-source work admission with identical source decisions across N panels.

Each panel is completely drained, including LOW latency, before replaying the
same source decisions for its successor. Those boundaries and every repeated
repair are paid. Changed-network quality cannot be inherited from these rows.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_cpu_sana_post_controls import audit
from experiment_evidence import save_report, source_provenance
from refinement_admission import POLICIES, admit
from refinement_early_join import Configuration, project, timelines

ROOT = Path(__file__).resolve().parents[1]
PLANES = [4 * row + column for column in range(4) for row in range(4)]


def total_projection(previous, current, repeats):
    if previous is None:
        previous = {}
    for key, value in current.items():
        if key == "conditional_completion_ratio":
            continue
        if isinstance(value, bool):
            previous[key] = previous.get(key, False) or value
        elif key.startswith(("peak_", "alternative_peak_", "maximum_")):
            previous[key] = max(previous.get(key, 0), value)
        elif key == "declared_packet_bytes":
            assert previous.setdefault(key, value) == value
        else:
            previous[key] = previous.get(key, 0) + repeats * value
    previous["conditional_completion_ratio"] = (
        previous["completion_ticks"] / previous["ideal_pipeline_ticks"]
    )
    return previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            "probe_refinement_admission.py",
            "refinement_admission.py",
            "refinement_early_join.py",
            "audit_cpu_sana_post_controls.py",
            "audit_range_carry_rows.py",
            "audit_cpu_sana_quantization.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    checked = audit(args.source)
    source = json.loads(args.source.read_text())
    case = next(c for c in source["cases"] if c["mode"] == "adaptive9-s8")
    assert case["issued_vectors"] == sum(
        l["work"]["merged_coordinate_vectors"] for l in case["layers"]
    )
    assert all(
        l["input_shape"][1] == l["output_shape"][1] == 512 for l in case["layers"]
    )
    assert all(l["work"]["zero_weight_coordinate_rows"] == 0 for l in case["layers"])
    path = args.source.parent / case["row_trace"]["arrays"]
    assert digest(path) == case["row_trace"]["arrays_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        source_audit=checked,
        policies={k: asdict(v) for k, v in POLICIES.items()},
        batches=[],
        aggregates={},
        limitations=[
            "Frozen current-degree screen only. Changed source decisions need fresh network forwards; prior S8 image quality is not reused.",
            "Batch/panel/K/column/coordinate/window order is preserved. One source choice is replayed identically by all four N128 panels, every repair counted four times.",
            "Each panel fully drains LOW/HIGH before its successor. Every profile pays that same boundary, including fixed-threshold controls. Source acquisition, bank conflicts and intervening network work remain outside.",
            "Dedicated repair lane, array period4, repair step4/8/16 ticks and LOW latency0/256 are declared ratios, not measured NPU timing or free capacity on the existing VCU.",
            "Both coarse/fine encodings, statistics, source packet cache, scales/inverse, complete memory residency and control energy remain additional.",
            "No new quantization/scheduling principle claimed. Standard bounded-work admission is evaluated as a possible coupled-policy component.",
        ],
    )
    saved = {}
    with np.load(path, allow_pickle=False) as arrays:
        for li, layer in enumerate(case["row_trace"]["layers"]):
            start = 0
            for bi, batch in enumerate(layer["batches"]):
                end = start + batch["windows"]
                degrees = []
                live = []
                contexts = []
                for gi, g in enumerate(layer["groups"]):
                    for plane in PLANES:
                        d = arrays[g["arrays"]["candidate_degree"]["key"]][
                            plane, start:end
                        ]
                        l = arrays[g["arrays"]["live"]["key"]][plane, start:end] != 0
                        degrees.append(d)
                        live.append(l)
                        contexts.append(np.full(len(d), 16 * gi + plane, np.int32))
                degrees = np.concatenate(degrees)
                live = np.concatenate(live)
                contexts = np.concatenate(contexts)
                assert np.all(live)  # Bound current dense six-layer scope explicitly.
                key = f"layer{li}_batch{bi}"
                saved[key + "_candidate"] = degrees
                record = dict(
                    layer=layer["layer"],
                    batch=bi,
                    windows=batch["windows"],
                    source_rows=len(degrees),
                    panels=4,
                    cases=[],
                )
                candidates = []
                for name, config in POLICIES.items():
                    chosen, debt, stats = admit(degrees, live, config)
                    candidates.append(
                        (name, chosen, debt, stats, config.correction_step_ticks, 8)
                    )
                for threshold in (1, 2, 4, 8):
                    chosen = (degrees > 0) & (degrees <= threshold)
                    for step in (4, 8, 16):
                        candidates.append(
                            (
                                f"fixed-s{threshold}-step{step}",
                                chosen,
                                None,
                                None,
                                step,
                                threshold,
                            )
                        )
                for name, chosen, debt, stats, step, limit in candidates:
                    selected = np.where(chosen, degrees, 0).astype(np.uint8)
                    saved[key + "_" + name] = selected
                    row = dict(
                        name=name,
                        selected_rows=int(chosen.sum()),
                        selected_source_steps=int(selected.sum()),
                        selected_array_steps=4 * int(selected.sum()),
                        admission=stats,
                        profiles=[],
                    )
                    for latency in (0, 256):
                        config = Configuration(
                            correction_step_ticks=step,
                            low_latency_ticks=latency,
                            degree_limit=limit,
                        )
                        projected = project(contexts, selected, config)
                        if debt is not None:
                            arrivals, _, high, _ = timelines(contexts, selected, config)
                            oracle = np.maximum(
                                0, np.maximum.accumulate(high) - arrivals
                            )
                            np.testing.assert_array_equal(oracle, debt)
                            assert (
                                projected["correction_steps"] == stats["selected_steps"]
                            )
                        row["profiles"].append(
                            dict(low_latency_ticks=latency, result_per_panel=projected)
                        )
                        aggregate_key = f"{name}-latency{latency}"
                        report["aggregates"][aggregate_key] = total_projection(
                            report["aggregates"].get(aggregate_key), projected, 4
                        )
                    record["cases"].append(row)
                report["batches"].append(record)
                start = end
    path = output / "decisions.npz"
    np.savez_compressed(path, **saved)
    report.update(
        status="complete",
        arrays=path.name,
        arrays_sha256=digest(path),
        array_identities={k: array_identity(v) for k, v in saved.items()},
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
