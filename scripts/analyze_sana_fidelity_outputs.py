"""Audit preserved matched-input outputs, including explicitly selected prefixes."""

import argparse
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from fidelity_observation_analysis import field_gate
from sana_sampler_replay import replay

ROOT = Path(__file__).resolve().parents[1]


def read_report(path):
    """Fingerprint decoded JSON so plain and gzip archives share one identity."""
    payload = path.read_bytes()
    if path.suffix == ".gz":
        payload = gzip.decompress(payload)
    return json.loads(payload), sha256(payload).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, nargs="+", required=True, help="JSON or gzip report files")
    parser.add_argument("--context", type=Path, required=True, help="complete report with scheduler and conditioning")
    parser.add_argument("--allow-completed-prefix", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, [
        Path(__file__).name, "sana_sampler_replay.py",
        "fidelity_observation_analysis.py", "array_evidence_audit.py",
        "experiment_evidence.py",
    ])
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.25)
    context, context_hash = read_report(args.context)
    if context["status"] != "complete":
        raise ValueError("a complete scheduler/conditioning context is required")
    conditioning = args.context.parent / context["conditioning"]
    if digest(conditioning) != context["conditioning_sha256"]:
        raise ValueError("conditioning container changed")
    records, hashes = [], {}
    for path in args.capture:
        report, report_hash = read_report(path)
        hashes[str(path)] = report_hash
        if report["status"] != "complete" and not (
            args.allow_completed_prefix and report["status"] == "failed" and report.get("runs")
        ):
            raise ValueError("noncomplete campaign requires explicit completed-prefix selection")
        if report["checkpoint_files_sha256"] != context["checkpoint_files_sha256"]:
            raise ValueError("checkpoint identity differs between capture and context")
        with np.load(conditioning, allow_pickle=False) as shared:
            for run in report["runs"]:
                for call in run["calls"]:
                    for name in ("encoder_hidden_states", "encoder_attention_mask"):
                        if array_identity(shared[name]) != call["arguments"][name]["identity"]:
                            raise ValueError("completed prefix conditioning differs")
        for run in report["runs"]:
            if len(run["calls"]) != run["steps"]:
                raise ValueError("a completed trace must contain every native step")
            if not run["paired_matches_native_bytes"]:
                raise ValueError("capture did not preserve the native path")
            container = path.parent / run["arrays"]
            if digest(container) != run["arrays_sha256"]:
                raise ValueError("numeric capture container changed")
            with np.load(container, allow_pickle=False) as data:
                arrays = {name: data[name] for name in data.files}
            clean, checks = replay(report, run, arrays, context)
            times = np.array([row["model_timestep"] for row in run["calls"]])
            result = dict(
                steps=run["steps"], seed=run["seed"], parent=str(path),
                parent_status=report["status"], **checks, modes={},
            )
            for mode in ("a8", "a4"):
                high = [arrays[call["outputs"]["high"]["array"]] for call in run["calls"]]
                low = [arrays[call["outputs"][mode]["array"]] for call in run["calls"]]
                result["modes"][mode] = {
                    "raw_transformer": field_gate(high, low, times),
                    "predicted_clean_latent": field_gate(clean["high"], clean[mode], times),
                }
            records.append(result)
    output = dict(status="complete", **provenance, records=records,
                  versions={name: version(name) for name in ("torch", "numpy", "diffusers")},
                  parent_hashes=hashes, context_payload_sha256=context_hash,
                  conditioning_recovered_by_identity=True,
                  limits=["Same-path local diagnostics, not changed-path inference or decoded-image quality.",
                          "Prefix campaigns retain their original failed status; selected traces are independently checked.",
                          "SCM injects new noise; temporal derivative and residual-drift bounds are not certified.",
                          "Withheld high outputs evaluate controls; they are not supplied to geometry selection.",
                          "Observation costs differ between interpolation, paid paired anchors and cache-only controls."])
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(args.output / "report.json", output)
    print(json.dumps(dict(status="complete", runs=len(records), input_checks=sum(r["input_checks"] for r in records))))


if __name__ == "__main__":
    main()
