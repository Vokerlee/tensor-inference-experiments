"""Compose declared source-memory edges without making observer fusion free.

Reuses the original inline-observer/materialized-fine8 contract. A literal
prepared-bank observer adds an all-fine-code read and padded slot reservation.
Byte/word counts and phase inventories are not bank schedules or energy.
"""

from profile_spatial_source_obligations import obligations
from profile_spatial_source_packets import dense_stream_bytes


BYTE_FIELDS = (
    "fine_writes_bytes",
    "fine_emit_reads_bytes",
    "observer_word_read_bytes",
    "inline_fine_edge_bytes",
    "literal_fine_edge_bytes",
    "encoded_write_bytes",
    "encoded_cached_read_bytes",
    "encoded_edge_bytes",
)


def compose(call, widths, case, *, observer_lanes=128):
    if type(observer_lanes) is not int or observer_lanes not in (16, 32, 64, 128):
        raise ValueError("declared observer read width16/32/64/128 required")
    original = obligations(call, widths, case)
    h, w, k, n = call["shape"]
    interior = (h // 4) * (w // 4) * 16
    reads = interior * sum(
        ((min(256, k - start) + observer_lanes - 1) // observer_lanes) * observer_lanes
        for start in range(0, k, 256)
    )
    padded_slot = (16 * ((k + 255) // 256) * 256) if interior else 0
    metadata = 64 * (interior // 16)
    if interior:
        metadata += (4 * (interior // 16 + 1) + 63) // 64 * 64
    row = dict(
        layer=call["layer"],
        input_index=call["input_index"],
        shape=list(call["shape"]),
        fine_writes_bytes=original["fine_stage_writes_bytes"],
        fine_emit_reads_bytes=original["fine_stage_reads_bytes"],
        observer_word_read_bytes=reads,
        inline_fine_edge_bytes=original["fine_stage_traffic_bytes"],
        literal_fine_edge_bytes=original["fine_stage_traffic_bytes"] + reads,
        encoded_write_bytes=original["bitstream_write_bytes"],
        encoded_cached_read_bytes=original["bitstream_cached_reads_bytes"],
        encoded_edge_bytes=original["bitstream_cached_traffic_bytes"],
        metadata_once_bytes=metadata,
        inline_packet_fine_bytes=original["packet_fine_buffer_bytes"],
        literal_packet_fine_slot_bytes=padded_slot,
        valid_three_statistic_values=original["valid_three_statistic_values"],
        padded_three_statistic_values=original["padded_three_statistic_values"],
        source_transform_adds=original["source_transform_scalar_adds"],
        source_transform_halves=original["source_transform_scalar_halves"],
        fixed_controls={},
    )
    for bits in (5, 6, 7, 8):
        dense = dense_stream_bytes(h * w, k, bits)
        edge = (original["N_panels"] + 1) * dense
        row["fixed_controls"][str(bits)] = dict(
            direct_edge_bytes=edge,
            encoded_saving_bytes=edge - row["encoded_edge_bytes"],
        )
    return row


def summarize(records):
    totals = {key: sum(row[key] for row in records) for key in BYTE_FIELDS}
    controls = {}
    for bits in ("5", "6", "7", "8"):
        values = {
            key: sum(row["fixed_controls"][bits][key] for row in records)
            for key in ("direct_edge_bytes", "encoded_saving_bytes")
        }
        saving = values["encoded_saving_bytes"]
        for mode in ("inline", "literal"):
            denominator = totals[mode + "_fine_edge_bytes"]
            values[mode + "_subset_byte_energy_break_even"] = (
                saving / denominator if saving > 0 and denominator else None
            )
        controls[bits] = values
    return dict(
        totals=totals,
        controls=controls,
        peak_inline_packet_fine_bytes=max(
            row["inline_packet_fine_bytes"] for row in records
        ),
        peak_literal_packet_fine_slot_bytes=max(
            row["literal_packet_fine_slot_bytes"] for row in records
        ),
    )
