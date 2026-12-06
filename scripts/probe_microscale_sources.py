"""Matched low-bit source controls on existing SANA and LTX activation captures.

No model, receiving weights, new trajectory or activation calibration is loaded.
Only compact per-row error arrays, identities and declared costs are retained.
"""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from audit_lowbit_extension_vision import historical_sources
from experiment_evidence import save_report, source_provenance
from microscale_source_observer import CASES, observe
from probe_integer_microscale_vision import FAMILY
from probe_lowbit_extension_vision import SOURCES as VISION_SOURCES, disk_guard
from winograd_error_observer import subtile_inputs


ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "microscale_source_observer.py",
            "audit_lowbit_extension_vision.py",
            "winograd_error_observer.py",
            "winograd_reference.py",
            *VISION_SOURCES,
            *FAMILY.sources,
        )
    )
)


def source_groups(root, entry):
    """Reconstruct the original observation location and verify every identity."""
    path = root / entry["source_arrays"]
    if digest(path) != entry["source_arrays_sha256"]:
        raise ValueError("captured source container changed")
    with np.load(path, allow_pickle=False) as stored:
        if entry["family"] == "sana-dc-ae-post-f2":
            value = subtile_inputs(torch.from_numpy(stored["patches"]), 2).numpy()
            groups = [value[..., k : k + 256] for k in range(0, value.shape[-1], 256)]
        elif entry["family"] == "ltx-denoiser-projection":
            shape = entry["groups"][0]["shape"]
            groups = [stored["source_rows"].reshape(shape)]
        else:
            raise ValueError("unsupported observation location")
    if len(groups) != len(entry["groups"]):
        raise ValueError("source grouping differs from its fixed parent")
    for group, original in zip(groups, entry["groups"], strict=True):
        if array_identity(group) != original["source_identity"]:
            raise ValueError("reconstructed source differs from its fixed parent")
    return groups


def main(*, observer=observe, cases=CASES, extra_sources=()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    disk_guard()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    parent = json.loads(args.parent.read_text())
    if parent["status"] != "complete" or len(parent["entries"]) != 336:
        raise ValueError("complete fixed48 SANA/288 LTX source parent required")
    historical_sources(ROOT, parent)
    provenance = source_provenance(
        ROOT, tuple(dict.fromkeys((*SOURCES, *extra_sources)))
    )
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        parent_report=str(args.parent.resolve().relative_to(ROOT)),
        parent_report_sha256=digest(args.parent),
        cases=list(cases),
        entries=[],
        limitations=[
            "Source-only matched-input errors and proposed layouts; no receiving products, complete changed-model task quality, hardware timing or energy.",
            "SANA uses existing post-F2 coefficients on two exploratory inputs; LTX uses four sampled BF16-exact rows per call at three steps of one old video trajectory. Their observation locations and distributions differ.",
            "Fixed declared source controls, no fitted thresholds or activation calibration. Free FP32-scale G32 E2M1 is an explicit stronger format-quality control but does not generally fold into one INT8 K256 product. Its reconstruction uses the engine FP32 graph; other cases use ideal binary64 code*step decoding for error evaluation.",
            "Only source counters are retained; receiving fanout is not assumed. Byte inventories include declared code/scale headers but not physical transactions, retained-source ports, decoder bandwidth or N-panel multiplicity.",
        ],
    )
    for index, old in enumerate(parent["entries"]):
        summaries, saved = [], {}
        for g, source in enumerate(source_groups(ROOT, old)):
            summary, arrays = observer(source)
            summaries.append(summary)
            saved.update({f"g{g}_{name}": array for name, array in arrays.items()})
        path = output / f"source{index:04d}.npz"
        np.savez_compressed(path, **saved)
        identity = {
            key: value
            for key, value in old.items()
            if key not in ("groups", "arrays", "arrays_sha256")
        }
        report["entries"].append(
            dict(
                **identity,
                groups=summaries,
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
            )
        )
        if (index + 1) % 24 == 0:
            save_report(output / "report.json", report)
            print(json.dumps(dict(completed=index + 1)), flush=True)
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - started,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
