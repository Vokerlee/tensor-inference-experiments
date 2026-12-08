"""Audit saved scale policies and price pre-product typed-prefix alternatives.

No neural tensors, checkpoints or products are loaded. Byte-width plans are
not executed SRAM allocations. Strict-FP32 and proposed typed-return conversion
costs are reported separately; packed-bank throughput and energy remain unknown.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from audit_axis_scale_headers import check_record, grouped
from axis_prefix_layout import layout, widths_from_geometry
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def screen(source, column, row):
    source, column, row = (p.resolve() for p in (source, column, row))
    report = json.loads(source.read_text())
    receivers = {
        "column": json.loads(column.read_text()),
        "row": json.loads(row.read_text()),
    }
    details = source.parent / report["details"]
    if report["status"] != "complete" or digest(details) != report["details_sha256"]:
        raise ValueError("complete unchanged source evidence required")
    summaries = {}
    scopes = []
    count = 0
    policies = 0
    with gzip.open(details, "rt") as stream:
        for line in stream:
            record = json.loads(line)
            checked = check_record(record)
            policies += len(checked)
            op_index, start = record["operator"], record["channel_start"]
            n = receivers["column"]["operators"][op_index]["weight_shape"][0]
            for axis, receiver in receivers.items():
                op = receiver["operators"][op_index]
                grid = next(g for g in op["grids"] if g["channel_start"] == start)
                if grid["source_shape"] != record["source_shape"]:
                    raise ValueError("receiver shape disagrees")
                for ratio in (1.5, 2.0, 4.0):
                    saved = record["controls"][f"{axis}/ratio{ratio}"]["decision"]
                    if (
                        saved["admitted"]
                        != grid["decisions"][f"range{ratio}"]["admitted"]
                    ):
                        raise ValueError(
                            "receiver decisions differ from source-only audit"
                        )
                for suffix in (None, "1.5", "2.0", "4.0"):
                    name = axis if suffix is None else f"{axis}/ratio{suffix}"
                    current = record["controls"][name]
                    norms = grouped(np.asarray(current["code_l1"], np.int32), axis)
                    flags = (
                        np.ones((4, norms.shape[-1]), bool)
                        if suffix is None
                        else np.asarray(current["decision"]["admitted"], bool)
                    )
                    total = summaries.setdefault(name, {})
                    total["source_norm_abs_elements"] = total.get(
                        "source_norm_abs_elements", 0
                    ) + int(np.prod(record["source_shape"]))
                    total["source_norm_sum_additions"] = total.get(
                        "source_norm_sum_additions", 0
                    ) + 16 * norms.shape[-1] * (record["source_shape"][2] - 1)
                    for first in range(0, n, 128):
                        outputs = min(128, n - first)
                        arena_max = baseline_max = 0
                        for j in range(4):
                            plan = layout(norms[j], flags[j], outputs=outputs)
                            for key in (
                                "typed_vertical_payload_traffic",
                                "zero_gated_fp32_payload_traffic",
                                "strict_fp32_return_extra_conversion_vectors",
                                "typed_return_saved_conversion_vectors",
                                "vertical_reads",
                                "vertical_writes",
                            ):
                                total[key] = total.get(key, 0) + plan[key]
                            inputs = int((norms[j] > 0).sum())
                            selected_inputs = int((norms[j] > 0)[:, flags[j]].sum())
                            # Exactly the reductions credited by the same-code
                            # late boundary, before any optional typed storage.
                            saved = plan["typed_return_saved_conversion_vectors"]
                            for key, value in (
                                ("unchanged_native_vectors", inputs),
                                (
                                    "same_code_early_scale_scalar_multiplies",
                                    2 * outputs * inputs,
                                ),
                                (
                                    "late_scale_scalar_multiplies_saved",
                                    2 * outputs * saved,
                                ),
                                (
                                    "strict_fp32_extra_scalar_conversions",
                                    outputs
                                    * plan[
                                        "strict_fp32_return_extra_conversion_vectors"
                                    ],
                                ),
                                (
                                    "proposed_typed_saved_scalar_conversions",
                                    outputs * saved,
                                ),
                                ("on_input_vectors", selected_inputs),
                                (
                                    "persistent_mode_presence_width_bits",
                                    9 * norms.shape[-1],
                                ),
                            ):
                                total[key] = total.get(key, 0) + value
                            arena_max = max(arena_max, plan["typed_vertical_bytes"])
                            baseline_max = max(
                                baseline_max, plan["zero_gated_fp32_vertical_bytes"]
                            )
                        c_bytes = 16 * norms.shape[-1] * outputs
                        scopes.append(
                            dict(
                                operator=op_index,
                                channel_start=start,
                                output_start=first,
                                policy=name,
                                typed_peak_plane_payload=arena_max + c_bytes,
                                strong_zero_fp32_peak_plane_payload=baseline_max
                                + c_bytes,
                                dense_six_plane_payload=24 * norms.shape[-1] * outputs,
                                scope="One K/N scope, max of sequential inverse columns plus four FP32 output planes. Header/code-cache/ports/provider and allocator effects excluded.",
                            )
                        )
            count += 1
    if count != report["groups"]:
        raise ValueError("missing source groups")
    for axis, receiver in receivers.items():
        for suffix in (None, "1.5", "2.0", "4.0"):
            key = axis if suffix is None else f"{axis}/ratio{suffix}"
            case = axis + "-late" if suffix is None else "range" + suffix
            native = sum(
                op["cases"][case]["work"]["issued_native_int8_vectors"]
                for op in receiver["operators"]
            )
            if native != summaries[key]["unchanged_native_vectors"]:
                raise ValueError(
                    "predicted source-code activity differs from actual receiver"
                )
        for op in receiver["operators"]:
            for current in op["cases"].values():
                expected_banks = (
                    len(op["grids"])
                    * ((op["weight_shape"][0] + 127) // 128)
                    * 16
                    * 32768
                )
                if current["work"]["prepared_weight_bank_bytes"] != expected_banks:
                    raise ValueError("dense prepared-weight bank premise fails")
    return dict(
        status="complete",
        checked_groups=count,
        independent_policy_checks=policies,
        parent_hashes={
            str(p.relative_to(ROOT)): digest(p) for p in (source, column, row)
        },
        geometry={str(k): widths_from_geometry(k) for k in (32, 64, 128, 256)},
        plans=summaries,
        plane_payload_scopes=scopes,
        limitations=[
            "Header equations, decisions and count agreement are independently checked; recorded numerical SSE is not recomputed without tensor data.",
            "Widths derive from current encoded-source L1 and universal127 weight bound before products; absolute/sum work is additional. No output maximum scan or decision GEMM.",
            "Byte arena, codec, running-offset controller and bank delivery are plans, not an executed backend. Nine persistent bits per row/column cover four code-presence, one mode and two two-bit width fields; transient norms/ranges/raw-presence are additional.",
            "Strict FP32 array return is current hardware context. Typed32 return is a separate proposed ISA/route. Both return128 four-byte scalars. No conversion-saving claim for the existing interface.",
            "Scale savings use the SAME codes and zero/liveness-gated early baseline. Matrix vectors/argument/return traffic do not fall. Four FP32 output planes and metadata remain; per-scope peaks must not be summed as simultaneous global memory.",
            "This is a stage cost screen, not whole-network quality, hardware timing, power or energy. A multiply-versus-conversion ratio alone omits codec, new source statistics and bank penalties.",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--column", type=Path, required=True)
    parser.add_argument("--row", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "audit_axis_scale_headers.py",
            "axis_prefix_layout.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            **screen(args.source, args.column, args.row),
            **provenance,
        ),
    )


if __name__ == "__main__":
    main()
