"""Compare three scale boundaries on the same captured integer Winograd dots.

One set of required digit products feeds all three collectors; no additional
receiving multiplication chooses a mode. Complete integer retirement must
replay every historical identity. Early/mixed collectors change only receiving
arithmetic, not source/weight grids. Statistics/hashes only, no tensor outputs.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from compatible_integer_stream import CompatibleIntegerStream
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from mixed_inverse_stream import MixedInverseStream
from probe_compatible_integer_modes import SOURCES, assemble
from probe_compatible_integer_stream import replay
from probe_spatial_digit_quality import error_record
from winograd_online_scatter import OnlineColumnScatter
from vertical_integer_store import Packed

ROOT = Path(__file__).resolve().parents[1]


class IntegerWrites:
    def __init__(self):
        self.widths = [0] * 33
        self.valid_values = self.zero_vectors = 0
        self.packed_bytes = self.aligned64_bytes = 0

    def __call__(self, value):
        assert value.dtype == np.int32 and value.ndim == 1 and 0 < len(value) <= 128
        lower, upper = int(value.min()), int(value.max())
        width = max(upper, -1 - lower).bit_length() + 1
        self.widths[width] += 1
        self.zero_vectors += lower == upper == 0
        self.valid_values += len(value)
        size = 128 * (2 if width <= 16 else 3 if width <= 24 else 4)
        self.packed_bytes += size
        self.aligned64_bytes += (size + 1 + 63) // 64 * 64

    def report(self):
        return dict(
            signed_width_histogram=self.widths,
            vector_writes=sum(self.widths),
            zero_vector_writes=self.zero_vectors,
            valid_integer_values=self.valid_values,
            fixed_padded_int32_bytes=sum(self.widths) * 512,
            hypothetical_padded_16_24_32_payload_bytes=self.packed_bytes,
            hypothetical_aligned64_with_mode_bytes=self.aligned64_bytes,
            scope="Observed vertical state writes, not physical SRAM traffic or a source-only width predictor; one128-lane slot paid even for N tails. No compressed collector is implemented.",
        )


class Fanout:
    def __init__(self, *, packed_state=False, **shape):
        self.exact = CompatibleIntegerStream(**shape)
        self.writes = IntegerWrites()
        self.mixed = MixedInverseStream(**shape, observer=self.writes)
        self.early = OnlineColumnScatter(**shape)
        self.packed = (
            MixedInverseStream(**shape, storage_factory=Packed)
            if packed_state
            else None
        )

    def __getattr__(self, name):
        return getattr(self.exact, name)

    def begin_group(self, group, exponents, steps):
        self.exact.begin_group(group, exponents, steps)
        self.mixed.begin_group(group, exponents, steps)
        if self.packed is not None:
            self.packed.begin_group(group, exponents, steps)

    def push(self, group, column, coordinate, window, value):
        self.exact.push(group, column, coordinate, window, value)
        self.mixed.push(group, column, coordinate, window, value)
        if self.packed is not None:
            self.packed.push(group, column, coordinate, window, value)
        early = np.ldexp(value.astype(np.float32), self.exponents[window])
        early *= self.steps
        self.early.push(group, column, coordinate, window, early)

    def finish(self):
        self.mixed.finish()
        self.early.finish()
        if self.packed is not None:
            assert self.packed.finish().tobytes() == self.mixed.finish().tobytes()
        return self.exact.finish()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--packed-state", action="store_true")
    p.add_argument("--dense-evidence", type=Path)
    a = p.parse_args()
    source = source_provenance(
        ROOT,
        tuple(
            dict.fromkeys(
                (
                    Path(__file__).name,
                    "mixed_inverse_stream.py",
                    "winograd_online_scatter.py",
                    "compatible_integer_stream.py",
                    "integer_vector_packet.py",
                    "vertical_integer_store.py",
                    "probe_compatible_integer_stream.py",
                    "probe_compatible_integer_modes.py",
                    *SOURCES,
                )
            )
        ),
    )
    parent = json.loads(a.parent.read_text())
    assert parent["status"] == "complete"
    work = ROOT / parent["work_report"]
    assert digest(work) == parent["work_report_sha256"]
    a.output.resolve().relative_to(ROOT / "results")
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    dense = json.loads(a.dense_evidence.read_text()) if a.dense_evidence else None
    if dense is not None:
        assert dense["status"] == "complete" and dense["parent_sha256"] == digest(
            a.parent
        )
    report = dict(
        status="running",
        **source,
        scope=__doc__,
        parent_report=str(
            a.parent.relative_to(ROOT) if a.parent.is_absolute() else a.parent
        ),
        parent_sha256=digest(a.parent),
        operators=[],
        packed_state=a.packed_state,
        dense_evidence_sha256=digest(a.dense_evidence) if a.dense_evidence else None,
        limitations=[
            "Same48 frozen convolution cases/two existing inputs, not a changed full decoder or final-image quality result.",
            "No new source/weight quantizer, automatic policy or novelty claim for moving a scale through a linear transform.",
            "Six mixed planes versus ten full-integer planes excludes source/digit-provider scratch, current scales and one full M-row product-provider plane. Raw six-FP32-plane control remains mandatory.",
            "Two INT32 planes do not yet imply narrower SRAM storage. Width histograms observe state after arithmetic; codec/banks/metadata/port/controller costs are not implemented.",
            "CPU time is not hardware time. Collector fanout and overflow/statistical temporaries are offline instrumentation, not deployed allocation.",
        ],
    )
    for identity, data, weight, bias in operators(ROOT, work):
        old = parent["operators"][len(report["operators"])]
        assert all(old[k] == v for k, v in identity.items())
        fanouts = []

        def factory(**shape):
            receiver = Fanout(packed_state=a.packed_state, **shape)
            fanouts.append(receiver)
            return receiver

        exact, groups, panels = replay(
            data["patches"], weight, bias, old, stream_factory=factory
        )
        results = {"integer": exact}
        for mode in ("mixed", "early"):
            collector = np.concatenate(
                [getattr(f, mode).finish() for f in fanouts], axis=1
            )
            if bias is not None:
                collector += bias[None, :, None, None]
            results[mode] = assemble(collector, len(data["patches"]))
        controls = {}
        for mode, output in results.items():
            metrics, regions = error_record(output, data["reference_fp64"])
            arithmetic, _ = error_record(output, exact)
            controls[mode] = dict(
                identity=array_identity(output),
                metrics=metrics,
                per_region_squared_error=regions.tolist(),
                receiving_arithmetic_vs_integer=arithmetic,
                fp32_words_different_from_integer=int(
                    np.count_nonzero(output.view(np.uint32) != exact.view(np.uint32))
                ),
                bf16_words_different_from_integer=int(
                    torch.count_nonzero(
                        torch.from_numpy(output).bfloat16().view(torch.int16)
                        != torch.from_numpy(exact).bfloat16().view(torch.int16)
                    )
                ),
            )
        assert controls["integer"]["metrics"] == old["metrics"]
        if dense is not None:
            previous = dense["operators"][len(report["operators"])]
            assert controls == previous["controls"]
        packed_panels = (
            [
                dict(
                    state=f.packed.state,
                    storage=f.packed.storage.report(),
                    fp32_state_bytes=f.packed.output.nbytes,
                    all_outputs_exact_dense_mixed=True,
                )
                for f in fanouts
            ]
            if a.packed_state
            else []
        )
        report["operators"].append(
            dict(
                **identity,
                output_values=exact.size,
                groups=groups,
                panels=panels,
                controls=controls,
                mixed_panels=[
                    dict(
                        state=f.mixed.state,
                        integer_additions=f.mixed.integer_additions,
                        fp32_additions=f.mixed.fp32_additions,
                        converted_values=f.mixed.converted_values,
                        early_fp32_inverse_additions=f.early.scalar_additions,
                        early_converted_values=f.groups * 16 * f.windows * f.outputs,
                        vertical_state_writes=f.writes.report(),
                    )
                    for f in fanouts
                ],
                packed_panels=packed_panels,
            )
        )
        save_report(a.output / "report.json", report)
        print("MIXED_OPERATOR", len(report["operators"]), flush=True)
    assert len(report["operators"]) == 48
    report.update(
        status="complete",
        host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(a.output / "report.json", report)


if __name__ == "__main__":
    main()
