"""Fan exact INT8-code dot oracles to dense, supported and combined-scale inverses.

Replays every old grid/baseline field exactly before comparing the alternatives.
No additional matrix products select or validate the inverse variants: all
three consume identical already computed products. No output arrays are saved.
"""

import argparse
import gzip
import json
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest, round_bf16
from axis_scaled_scatter import AxisScaledScatter
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from probe_axis_scaled_receiver import replay
from probe_raw_winograd_frontends import SOURCES
from probe_spatial_digit_quality import error_record
from supported_axis_scatter import SupportedAxisScatter
from winograd_column_scatter import assemble_tiles

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        return json.load(stream)


class ProductFanout:
    def __init__(self, **shape):
        self.dense = AxisScaledScatter(**shape)
        self.alternatives = {
            "supported": SupportedAxisScatter(**shape),
            "combined": SupportedAxisScatter(**shape, precombine=True),
        }

    def begin_group(self, *args):
        for receiver in (self.dense, *self.alternatives.values()):
            receiver.begin_group(*args)

    def push(self, *args):
        for receiver in (self.dense, *self.alternatives.values()):
            receiver.push(*args)

    def finish(self):
        return self.dense.finish()

    def report(self):
        return self.dense.report()


def alternate_output(receivers, variant, axis, bias):
    windows = np.concatenate(
        [r.alternatives[variant].finish() for r in receivers], axis=1
    )
    if axis == "row":
        windows = windows.swapaxes(-1, -2)
    output = assemble_tiles(windows)
    if bias is not None:
        output += bias[None, :, None, None]
    return output


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "previous", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--axis", choices=("column", "row"), required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        tuple(
            dict.fromkeys(
                (
                    Path(__file__).name,
                    "supported_axis_scatter.py",
                    "axis_scaled_scatter.py",
                    "probe_axis_scaled_receiver.py",
                    "inverse_axis_scale_sharing.py",
                    "one_sided_post_precision.py",
                    "winograd_online_scatter.py",
                    *SOURCES,
                )
            )
        ),
    )
    raw, previous = load(args.raw), load(args.previous)
    assert raw["status"] == previous["status"] == "complete"
    assert previous["axis"] == args.axis
    work = ROOT / raw["work_report"]
    assert digest(work) == raw["work_report_sha256"]
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        axis=args.axis,
        parents={"raw": digest(args.raw), "previous": digest(args.previous)},
        operators=[],
        limitations=[
            "Same48 frozen convolution operands/two old inputs, not complete changed networks or final-image quality.",
            "Exact FP32 SGEMM evaluates the bounded INT8-code products once per control and fans them to all inverse variants. Modeled K256/N128 vector counts are not actual native INT8 instructions or target execution. No extra product or output-error decision is introduced.",
            "Supported sequential arithmetic validates a finite no-scaling-underflow positive-zero native-dot domain; equality on these inputs is not a universal IEEE proof.",
            "Combined current/prepared scales are a known dequantization optimization with distinct FP32 association. Exception formation/fallback and512B scratch remain paid.",
            "Support flags, first assignment, leading negation/zero canonicalization, arrays, source/frontend and physical ports are not free. No target cycles, energy, allocator or bank proof.",
        ],
    )
    torch.set_num_threads(2)
    for index, (identity, data, weight, bias) in enumerate(operators(ROOT, work)):
        created = []

        def factory(**shape):
            receiver = ProductFanout(**shape)
            created.append(receiver)
            return receiver

        outputs, work_record, grids = replay(
            data["patches"],
            weight,
            bias,
            raw["operators"][index],
            axis=args.axis,
            receiver_factory=factory,
        )
        old = previous["operators"][index]
        assert grids == old["grids"]
        panels = (weight.shape[0] + 127) // 128
        assert len(created) == len(outputs) * panels
        cases = {}
        for number, (name, baseline) in enumerate(outputs.items()):
            metrics, regions = error_record(baseline, data["reference_fp64"])
            difference, _ = error_record(baseline, outputs["coordinate"])
            before = old["cases"][name]
            assert array_identity(baseline) == before["output_identity"]
            assert (
                metrics == before["metrics"]
                and regions.tolist() == before["per_region_sse"]
            )
            assert difference == before["difference_from_coordinate"]
            assert work_record[name] == before["work"]
            receivers = created[number * panels : (number + 1) * panels]
            variants = {}
            for variant in ("supported", "combined"):
                value = alternate_output(receivers, variant, args.axis, bias)
                measures, regional = error_record(value, data["reference_fp64"])
                delta, _ = error_record(value, baseline)
                changed = int(
                    np.count_nonzero(value.view(np.uint32) != baseline.view(np.uint32))
                )
                if variant == "supported":
                    assert changed == 0
                variants[variant] = dict(
                    output_identity=array_identity(value),
                    metrics=measures,
                    per_region_sse=regional.tolist(),
                    difference_from_dense=delta,
                    changed_fp32_words=changed,
                    changed_bf16_words=int(
                        np.count_nonzero(
                            round_bf16(value).view(np.uint32)
                            != round_bf16(baseline).view(np.uint32)
                        )
                    ),
                    panels=[r.alternatives[variant].report() for r in receivers],
                )
            cases[name] = dict(
                baseline_exact=True,
                baseline_metrics=metrics,
                baseline_work=work_record[name],
                variants=variants,
            )
        report["operators"].append(
            dict(**identity, weight_shape=list(weight.shape), cases=cases)
        )
        save_report(args.output / "report.json", report)
        print("SUPPORTED_AXIS_OPERATOR", index + 1, flush=True)
    assert len(report["operators"]) == 48
    report.update(
        status="complete",
        host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
