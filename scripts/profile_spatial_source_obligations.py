"""Charge a declared materialized fine8 encoder and repeated operand reads.

This ledger is not a bank schedule, target time or energy model. Fine codes are
written once before the all-K decision and only retained rows are reread for
packing. Fixed direct5/6 emits from a K256 range buffer without that fine8 stage.
A different fused/online encoder needs its own validated dataflow, not this bill.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from profile_spatial_source_packets import dense_stream_bytes, price_call


ROOT = Path(__file__).resolve().parents[1]


def obligations(call, widths, case):
    """One source preparation; encoded payload is reread for every N128 panel."""
    h, w, k, n = call["shape"]
    if min(h, w, k, n) < 1:
        raise ValueError("positive H/W/K/N dimensions required")
    tiles, groups, panels = (h // 4) * (w // 4), (k + 255) // 256, (n + 127) // 128
    widths = np.asarray(widths)
    if (
        widths.dtype != np.uint8
        or widths.shape != (tiles, 16)
        or not np.isin(widths, (0, 4, 6, 8)).all()
    ):
        raise ValueError("B4 row modes required")
    interior, edge = tiles * 16, h * w - tiles * 16
    retained = int(np.count_nonzero(widths))
    assert call["retained_rows"] == retained + edge
    packet = price_call(call, widths, 4)
    metadata = packet["mode_header_bytes"] + packet["directory_bytes"]
    # Declared cache: packed headers/directory fetched once, coefficient/edge
    # strips once per N panel. Mode-cache local accesses remain separate.
    reads = metadata + panels * (
        packet["coefficient_strip_bytes"] + packet["edge_stream_bytes"]
    )
    fine_writes, fine_reads = interior * k, retained * k
    alternatives = {}
    for bits in (5, 6):
        dense = dense_stream_bytes(h * w, k, bits)
        saving = dense * (1 + panels) - (packet["packed_source_bytes"] + reads)
        alternatives[str(bits)] = dict(
            encoded_write_bytes=dense,
            encoded_read_bytes=dense * panels,
            encoded_edge_saving_bytes=saving,
            fine_to_argument_byte_energy_break_even=(
                saving / (fine_writes + fine_reads)
                if saving > 0 and fine_writes + fine_reads
                else None
            ),
        )
    # Per-K256 fine-norm/4-bit-error/6-bit-error maxima are bounded by
    # 256*(127**2),256*(15**2),256*(3**2):22/16/12 bits respectively.
    # These are hypothetical tight integer fields, not the current uint64 store.
    records = 16 * groups if tiles else 0
    fine = 16 * k if tiles else 0
    raw = 16 * k * 4 if tiles else 0
    prototype_stats = records * (3 * 8 + 2)
    tight_stats = records * 9
    controller = 16 * 4 * 8 + 8 + 8 + 128 if tiles else 0
    haar = not case.startswith("identity")
    # Phase reservations describe one explicitly buffered packet implementation.
    # They do not prove actual liveness, bank mapping or a minimal allocation.
    phases = dict(
        transform=(2 * raw + 4 * 128 * 4 if haar and tiles else 0),
        quantize=(raw if haar else min(k, 256) * 4) + fine + prototype_stats,
        align=fine + prototype_stats + controller,
        control=fine + controller,
        emit=fine + 128,
    )
    return dict(
        shape=list(call["shape"]),
        N_panels=panels,
        fine_stage_writes_bytes=fine_writes,
        fine_stage_reads_bytes=fine_reads,
        fine_stage_traffic_bytes=fine_writes + fine_reads,
        bitstream_write_bytes=packet["packed_source_bytes"],
        bitstream_cached_reads_bytes=reads,
        bitstream_cached_traffic_bytes=packet["packed_source_bytes"] + reads,
        valid_three_statistic_values=3 * interior * k,
        padded_three_statistic_values=call["integer_square_values"],
        source_transform_scalar_adds=call["source_transform_adds"],
        source_transform_scalar_halves=20 * tiles * k if haar else 0,
        mode_cache_read_bytes_upper=tiles * groups * panels * 4,
        packet_fine_buffer_bytes=fine,
        packet_statistics_uint64_bytes=prototype_stats,
        packet_statistics_tight_candidate_bytes=tight_stats,
        declared_phase_bytes=phases,
        declared_packet_workspace_peak_bytes=max(phases.values()),
        direct_group_fp32_buffer_bytes=min(k, 256) * 4,
        fixed_controls=alternatives,
    )


def profile(paths):
    parents, cases = [], []
    for path in paths:
        path = path.resolve()
        path.relative_to(ROOT)
        parent = json.loads(path.read_text())
        assert parent["status"] == "complete" and not parent["experiments"]["dirty"]
        assert parent["settings"]["energy_allocator"] == "joint"
        parents.append(dict(report=str(path.relative_to(ROOT)), sha256=digest(path)))
        for case in parent["cases"]:
            if "energy-t" not in case["case"]:
                continue
            array_path = ROOT / case["arrays"]
            array_path.resolve().relative_to(ROOT)
            assert digest(array_path) == case["arrays_sha256"]
            calls = []
            with np.load(array_path, allow_pickle=False) as arrays:
                for call in case["calls"]:
                    calls.append(
                        dict(
                            layer=call["layer"],
                            input_index=call["input_index"],
                            **obligations(
                                call,
                                arrays[call["trace_prefix"] + "-widths"],
                                case["case"],
                            )
                        )
                    )
            keys = (
                "fine_stage_writes_bytes",
                "fine_stage_reads_bytes",
                "fine_stage_traffic_bytes",
                "bitstream_write_bytes",
                "bitstream_cached_reads_bytes",
                "bitstream_cached_traffic_bytes",
                "valid_three_statistic_values",
                "padded_three_statistic_values",
                "source_transform_scalar_adds",
                "source_transform_scalar_halves",
                "mode_cache_read_bytes_upper",
            )
            totals = {key: sum(c[key] for c in calls) for key in keys}
            controls = {}
            for b in ("5", "6"):
                controls[b] = {
                    key: sum(c["fixed_controls"][b][key] for c in calls)
                    for key in (
                        "encoded_write_bytes",
                        "encoded_read_bytes",
                        "encoded_edge_saving_bytes",
                    )
                }
                saving = controls[b]["encoded_edge_saving_bytes"]
                controls[b]["fine_to_argument_byte_energy_break_even"] = (
                    saving / totals["fine_stage_traffic_bytes"] if saving > 0 else None
                )
            record = dict(
                parent=len(parents) - 1,
                case=case["case"],
                row_penalty_bytes=parent["settings"]["row_penalty_bytes"],
                inputs=case["inputs_complete"],
                inherited_metrics=case["metrics"],
                totals=totals,
                fixed_controls=controls,
                packet_workspace_peak_bytes=max(
                    c["declared_packet_workspace_peak_bytes"] for c in calls
                ),
                calls=calls,
            )
            cases.append(record)
            print(
                case["case"], record["row_penalty_bytes"], totals, controls, flush=True
            )
    return dict(parents=parents, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "profile_spatial_source_packets.py",
            "spatial_source_packet.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = profile([path / "report.json" for path in args.campaign])
    save_report(
        output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            **report,
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            contract=dict(
                tile_size=4,
                arithmetic_source_bytes=4,
                fine_code_bytes=1,
                group=256,
                panel=128,
                packed_metadata_cache=True,
                emit_buffer_bytes=128,
                statistics_prototype_bytes_per_group_row=26,
                statistics_tight_candidate_bytes_per_group_row=9,
            ),
            limitations=[
                "One declared materialized-fine8 all-K encoder, not a universal lower bound on algorithms or verified bank/live-buffer schedule",
                "Fine code writes cover every interior value; emission reads retained values only; omitted rows do not incur that read",
                "Fine staging and observer work occur once per source, never multiplied by N panels",
                "Packed coefficient strips are reread per N panel; source bytes alone are not all execution reads",
                "Other source/Haar/observer/cache/control/inverse/bank costs remain additional; byte-energy ratios cover only two named edge classes",
                "A positive ratio states only the fine-versus-argument memory subset break-even under hypothetical uniform per-byte costs",
                "Raw-tensor placement/producer global-statistic barriers and raster line buffers remain separate; no earlier raw write is claimed saved",
                "Tight statistic widths are bounded field candidates, not an implemented packed counter format or a physical ROM/port design",
                "No new model quality, hidden activation reconstruction, target cycles or energy measurement",
            ]
        ),
    )


if __name__ == "__main__":
    main()
