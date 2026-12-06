"""Compare source formats on existing SANA F2 and native LTX projection rows.

No model or receiving weights are loaded. This is a source-format opportunity
gate; captured tensors remain fixed and no complete-network change is tested.
"""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from projection_probe_data import arrays
from source_extension_statistics import observe
from winograd_error_observer import subtile_inputs


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "source_extension_statistics.py",
    "adaptive_sign_extension_packet.py",
    "sparse_sign_extension.py",
    "opportunistic_precision.py",
    "post_affine_control.py",
    "producer_affine_quant.py",
    "projection_fp8.py",
    "projection_probe_data.py",
    "one_sided_post_precision.py",
    "winograd_precision_control.py",
    "winograd_error_observer.py",
    "winograd_reference.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def store(output, index, identity, grouped):
    summaries, saved = [], {}
    for g, value in enumerate(grouped):
        summary, numerical = observe(value)
        summaries.append(summary)
        saved.update({f"g{g}_{name}": array for name, array in numerical.items()})
    path = output / f"source{index:04d}.npz"
    np.savez_compressed(path, **saved)
    return dict(
        **identity,
        groups=summaries,
        arrays=str(path.relative_to(ROOT)),
        arrays_sha256=digest(path),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sana",
        type=Path,
        required=True,
        help="Audited range/carry report with frozen source identities",
    )
    parser.add_argument(
        "--ltx-capture",
        type=Path,
        required=True,
        help="Existing native byte-repeat checked projection capture",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    sana = json.loads(args.sana.read_text())
    ltxpath = args.ltx_capture / "report.json"
    ltx = json.loads(ltxpath.read_text())
    assert (
        sana["status"] == ltx["status"] == "complete"
        and ltx["native_repeat_matches_bytes"] is True
    )
    assert len(sana["operators"]) == 48 and len(ltx["calls"]) == 288
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        sana_report=str(args.sana.resolve().relative_to(ROOT)),
        sana_report_sha256=digest(args.sana),
        ltx_capture_report=str(ltxpath.resolve().relative_to(ROOT)),
        ltx_capture_report_sha256=digest(ltxpath),
        entries=[],
        limitations=[
            "Source-only current-scale statistics and actually packed/decoded LOW+index/bitmap headers. No receiving weights/model execution, matrix outputs, task quality, energy, cycles or novelty result.",
            "SANA sources are FP32 post-F2 coefficients on the same two development inputs; LTX sources are sampled native BF16 denoiser projection inputs at three steps on one trajectory. These are different source locations, not interchangeable task distributions.",
            "Five numerical source controls: symmetric8, full symmetric9, old global degree8 adaptive9, current zero-point8, and block-POT E4M3. FP8 source error does not determine native FP8xFP8 receiving quality or energy.",
            "All packet source rows, including zeros and K tails, are serialized. Uniform/mixed native9, affine8 and FP8 byte counts are declared logical source controls; there is no N-panel repeat or physical burst/queue schedule here.",
            "A full9 native core can consume the same compressed metadata as the repair reference. Integer identity and index/bitmap selection are established principles, not novel hardware claims.",
            "Failed fine-trial fallback encoding visits are prospective lazy-work counts. The reference materializes all candidates; no such streaming encoder is implemented.",
        ],
    )
    for i, old in enumerate(sana["operators"]):
        path = ROOT / old["source_arrays"]
        assert digest(path) == old["source_arrays_sha256"]
        with np.load(path, allow_pickle=False) as data:
            coefficient = subtile_inputs(torch.from_numpy(data["patches"]), 2).numpy()
        entry = store(
            output,
            len(report["entries"]),
            dict(
                family="sana-dc-ae-post-f2",
                capture=old["capture"],
                layer=old["layer"],
                source_arrays=old["source_arrays"],
                source_arrays_sha256=old["source_arrays_sha256"],
            ),
            [
                coefficient[:, :, start : start + 256]
                for start in range(0, coefficient.shape[-1], 256)
            ],
        )
        for g, summary in enumerate(entry["groups"]):
            for name in ["symmetric8", "symmetric9", "adaptive9-s8", "zero-point8"]:
                previous = next(
                    c
                    for c in old["cases"]
                    if c["name"]
                    == {"symmetric8": "fixed8", "symmetric9": "fixed9"}.get(name, name)
                )["groups"][g]
                assert (
                    summary["source_code_identities"][name] == previous["source_codes"]
                )
                assert (
                    summary["source_step_identities"][name] == previous["source_steps"]
                )
        report["entries"].append(entry)
        if (i + 1) % 12 == 0:
            save_report(output / "report.json", report)
            print(json.dumps(dict(family="sana", complete=i + 1)), flush=True)
    for i, call in enumerate(ltx["calls"]):
        values = arrays(args.ltx_capture, call)["source_rows"]
        assert (
            values.dtype == np.float32
            and values.ndim == 2
            and values.shape[1] % 256 == 0
        )
        grouped = values.reshape(values.shape[0], -1, 256)
        identity = dict(
            family="ltx-denoiser-projection",
            **{k: call[k] for k in ["step", "block", "operation", "checkpoint_key"]},
            source_arrays=str(
                (args.ltx_capture / call["arrays"]).resolve().relative_to(ROOT)
            ),
            source_arrays_sha256=call["arrays_sha256"],
        )
        report["entries"].append(
            store(output, len(report["entries"]), identity, [grouped])
        )
        if (i + 1) % 24 == 0:
            save_report(output / "report.json", report)
            print(json.dumps(dict(family="ltx", complete=i + 1)), flush=True)
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - started,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
