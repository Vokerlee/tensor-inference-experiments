"""Replay the typed F2 column stream against the frozen exact operator.

Required INT8 digit dots execute once, column-major, through the established
receiver. A complete M-row coordinate matrix is the offline product provider;
its extra plane is explicit. No receiving GEMM selects a policy. Source and
weight transforms/preparation remain offline/reference allocations, not a
proof of a complete ARG/RESULT or bank-service implementation.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from compatible_integer_modes import _Receiver, _input_axis
from compatible_integer_stream import CompatibleIntegerStream, result_reservation
from compatible_receiver_width import certify
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from probe_compatible_integer_modes import SOURCES, assemble, prepare_weights
from probe_spatial_digit_quality import error_record
from producer_exact_winograd import reconcile_k
from producer_grid import quantize

ROOT = Path(__file__).resolve().parents[1]


def replay(patches, weight, bias, old, *, stream_factory=CompatibleIntegerStream):
    grid = quantize(torch.from_numpy(patches), spatial=1, group=128, bits=8)
    aligned = reconcile_k(grid.windows(0, 4 * len(patches), tile=2, padding=0))
    codes, exponents = aligned.codes.numpy(), aligned.exponents.numpy()
    assert aligned.statistics == old["source"]
    windows, groups = len(codes), (weight.shape[1] + 255) // 256
    output = np.empty((windows, len(weight), 2, 2), np.float32)
    records, panels, certificates = [], [], {}
    for start in range(0, len(weight), 128):
        stop = min(start + 128, len(weight))
        stream = stream_factory(groups=groups, windows=windows, outputs=stop - start)
        for k, first in enumerate(range(0, weight.shape[1], 256)):
            last = min(first + 256, weight.shape[1])
            source = codes[:, first:last]
            before = old["groups"][len(records)]
            if k not in certificates:
                certificates[k] = certify(source)
                assert all(certificates[k]["modes"]["winograd"]["safe32"])
            u, q, steps, _ = prepare_weights(weight[start:stop, first:last])
            assert array_identity(source) == before["source_codes"]
            assert array_identity(exponents[:, k]) == before["source_exponents"]
            assert array_identity(u) == before["transformed_weights"]
            assert array_identity(q) == before["spatial_weights"]
            assert array_identity(steps) == before["weight_steps"]
            transformed = _input_axis(_input_axis(source, 2), 3)
            receiver = _Receiver(32)
            previous_additions = stream.integer_additions
            stream.begin_group(k, exponents[:, k], steps)
            for j in range(4):
                for i in range(4):
                    coordinate = receiver.dot(
                        transformed[:, :, i, j], u[:, :, i, j], (i, j)
                    )
                    for m in range(windows):
                        stream.push(k, j, i, m, coordinate[m])
            # Historical group fingerprints use the INT64 oracle carrier.
            # Compare identical integers in that carrier and retain the actual
            # typed fingerprint separately; do not confuse dtype with value.
            wide_identity = array_identity(stream.integer.astype(np.int64))
            assert wide_identity == before["integer_output_identity"]
            work = before["work"]["winograd"]
            assert int(receiver.vectors.sum()) == work["issued_vectors"]
            assert receiver.vectors.tolist() == work["digit_pair_vectors"]
            assert (
                32768 * len(receiver.banks)
                == work["distinct_prepared_digit_bank_bytes"]
            )
            assert (
                receiver.digit_additions
                == work["digit_reconstruction_scalar_additions"]
            )
            assert receiver.digit_shifts == work["digit_reconstruction_scalar_shifts"]
            assert (
                receiver.vector_additions
                + stream.integer_additions
                - previous_additions
                == work["receiver_scalar_additions"]
            )
            records.append(
                dict(
                    output_start=start,
                    channel_start=first,
                    integer_output_identity=array_identity(stream.integer),
                    historical_int64_carrier_identity=wide_identity,
                    integer_values_checked=stream.integer.size,
                    issued_vectors=work["issued_vectors"],
                    digit_pair_vectors=work["digit_pair_vectors"],
                    maximum_checked_prefix=max(receiver.maximum, stream.maximum_prefix),
                    current_group_safe32=True,
                )
            )
        output[:, start:stop] = stream.finish()
        assert stream.integer_additions == 24 * groups * windows * (stop - start)
        assert stream.fp32_additions == 4 * (groups - 1) * windows * (stop - start)
        assert stream.converted_values == 4 * groups * windows * (stop - start)
        panels.append(
            dict(
                output_start=start,
                outputs=stop - start,
                windows=windows,
                groups=groups,
                state=stream.state,
                result_reservation=result_reservation(windows, outputs=stop - start),
                integer_additions=stream.integer_additions,
                fp32_additions=stream.fp32_additions,
                converted_values=stream.converted_values,
                power_of_two_scale_values=stream.converted_values,
                general_weight_scale_multiplies=stream.converted_values,
                retired_coordinate_vectors=stream.calls,
            )
        )
    if bias is not None:
        output += bias[None, :, None, None]
    output = assemble(output, len(patches))
    assert array_identity(output) == old["output_identity"]
    return output, records, panels


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = tuple(
        dict.fromkeys(
            (
                Path(__file__).name,
                "compatible_integer_stream.py",
                "probe_compatible_integer_modes.py",
                *SOURCES,
            )
        )
    )
    provenance = source_provenance(ROOT, names)
    parent = json.loads(args.parent.read_text())
    assert parent["status"] == "complete"
    work = ROOT / parent["work_report"]
    assert digest(work) == parent["work_report_sha256"]
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    report = dict(
        status="running",
        **provenance,
        parent_report=str(args.parent.resolve().relative_to(ROOT)),
        parent_report_sha256=digest(args.parent),
        work_report=str(work.relative_to(ROOT)),
        work_report_sha256=digest(work),
        operators=[],
        result_only_profiles=[
            dict(windows=m, **result_reservation(m))
            for m in (16, 64, 128, 256, 384, 512)
        ],
        limitations=[
            "Same 48 frozen operators/two old sources, not a modified full decoder or final image quality.",
            "Six retained INT32 plus four FP32 planes, current scales and a retired vector; wide overflow temporaries are instrumentation.",
            "The actual product provider materializes one additional M-row coordinate plane. A vector-only provider is hypothetical and priced separately.",
            "Complete source/ARG storage, bank transactions, observer and transform/digit-provider scratch, ports and target service are not proved.",
            "Ten planes describe this conservative collector, not a universal minimum; first-K aliasing, recomputation or other schedules may trade state/work.",
            "Native FP32 post-A8 and materialized transformed controls retain different approximation/rounding contracts; no matched-quality energy claim.",
        ],
    )
    for identity, data, weight, bias in operators(ROOT, work):
        old = parent["operators"][len(report["operators"])]
        assert all(old[k] == value for k, value in identity.items())
        output, records, panels = replay(data["patches"], weight, bias, old)
        metrics, per_region = error_record(output, data["reference_fp64"])
        assert metrics == old["metrics"]
        report["operators"].append(
            dict(
                **identity,
                groups=records,
                panels=panels,
                output_identity=array_identity(output),
                metrics=metrics,
                output_values_checked=output.size,
                per_region_squared_error=per_region.tolist(),
            )
        )
        save_report(args.output / "report.json", report)
        print("STREAM_OPERATOR", len(report["operators"]), flush=True)
    assert len(report["operators"]) == 48
    all_panels = [p for op in report["operators"] for p in op["panels"]]
    report.update(
        status="complete",
        host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        integer_group_values_checked=sum(
            g["integer_values_checked"]
            for op in report["operators"]
            for g in op["groups"]
        ),
        output_values_checked=sum(
            op["output_values_checked"] for op in report["operators"]
        ),
        converted_values=sum(p["converted_values"] for p in all_panels),
        integer_inverse_additions=sum(p["integer_additions"] for p in all_panels),
        fp32_group_additions=sum(p["fp32_additions"] for p in all_panels),
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
