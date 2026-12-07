"""Declared resource-demand floors with finite storage and explicit placements.

Slots are normalized capacity units, NOT target-chip cycles or energy. A floor
does not supply a feasible schedule: ordering, banks, arbitration, fill/drain,
codec circuits and routing can only add work. Producer storage is an explicit
single-compatible-consumer variant, not permission to overwrite shared BF16.
"""

from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class Contract:
    argument_bytes: int
    result_bytes: int
    beat_bytes: int = 256
    result_beat_bytes: int = 512
    source_layout: str = "stream"
    source_placement: str = "operand"
    loop_order: str = "MKN"
    result_placement: str = "materialized"
    argument_port: str = "1rw"
    result_port: str = "1rw"
    vector_units: int = 1
    local_weight_ports: int = 0
    header_observer_interval: int = 2

    def __post_init__(self):
        if (
            any(
                type(x) is not int or x < 1
                for x in (
                    self.argument_bytes,
                    self.result_bytes,
                    self.vector_units,
                    self.header_observer_interval,
                )
            )
            or self.beat_bytes not in (64, 128, 256)
            or self.result_beat_bytes not in (64, 128, 256, 512)
            or self.source_layout not in ("stream", "row_aligned")
            or self.source_placement not in ("operand", "producer")
            or self.loop_order not in ("MKN", "NKM")
            or self.result_placement not in ("materialized", "fused")
            or self.argument_port not in ("1rw", "1r1w")
            or self.result_port not in ("1rw", "1r1w")
            or type(self.local_weight_ports) is not int
            or self.local_weight_ports < 0
        ):
            raise ValueError(
                "positive capacities and explicit layout/port contracts required"
            )


def memory_slots(reads, writes, port):
    return reads + writes if port == "1rw" else max(reads, writes)


def demand(shape, packet, work, contract, *, header_window):
    """One fixed blocked loop nest for one matrix call, not a global optimum."""
    m, k, n = shape
    if any(type(x) is not int or x < 1 for x in shape):
        raise ValueError("positive M/K/N required")
    panels, groups = ceil(n / 128), ceil(k / 256)
    low, high = work["low_vectors"], work["high_vectors"]
    assert low == m * groups * panels
    tile_m = min(m, 128)
    floating = work["floating_offset_vectors"] > 0
    # Actual prepared W8 banks are K256/N128; scales and cached SUMW variants
    # stay explicit. These are declared residency choices, not target macros.
    weight_bank = 256 * 128 + 128 * (12 if floating else 8)
    scratch = 2 * tile_m * 128 * 4 if contract.result_placement == "materialized" else 0
    source_row_max = 256 + (12 if floating else 8) + 64
    if contract.source_layout == "row_aligned":
        source_reservation = (
            ceil(8 / contract.beat_bytes) * contract.beat_bytes
            + tile_m * ceil(source_row_max / contract.beat_bytes) * contract.beat_bytes
        )
    else:
        source_reservation = 8 + tile_m * source_row_max
    if contract.loop_order == "MKN":
        n_tile, repetitions = panels, ceil(m / 128)
        source_passes, resident_weights = 1, 1
        result_reservation = tile_m * panels * 128 * 4 + scratch
    else:
        n_tile = min(
            panels,
            (contract.result_bytes - scratch) // (m * 128 * 4),
            (contract.argument_bytes - source_reservation) // weight_bank,
        )
        if n_tile <= 0:
            return dict(feasible=False, reason="one declared N tile cannot fit")
        repetitions, source_passes, resident_weights = 1, ceil(panels / n_tile), n_tile
        result_reservation = m * n_tile * 128 * 4 + scratch
    argument_reservation = source_reservation + resident_weights * weight_bank
    if (
        argument_reservation > contract.argument_bytes
        or result_reservation > contract.result_bytes
    ):
        return dict(
            feasible=False,
            reason="declared source/weight/result residency exceeds capacity",
        )
    width = str(contract.beat_bytes)
    layout = contract.source_layout
    packet_writes = packet[layout + "_beats"][width] * source_passes
    packet_reads = packet[layout + "_arg_read_beats"][width]
    weight_loads = (
        repetitions * panels * groups * ceil(weight_bank / contract.beat_bytes)
    )
    weight_rows = work["sparse_weight_rows"]
    gather_beats = weight_rows * ceil(128 / contract.beat_bytes)
    arg_reads = (
        packet_reads
        + weight_loads
        + (gather_beats if not contract.local_weight_ports else 0)
    )
    arg_writes = packet_writes + weight_loads
    raw_source = ceil(m * k * 2 / contract.beat_bytes)
    encoded_source = packet[layout + "_beats"][width]
    if contract.source_placement == "operand":
        general_source_reads, general_source_writes = (
            source_passes * raw_source,
            raw_source,
        )
        quantization_passes = source_passes
    else:
        general_source_reads, general_source_writes = (
            source_passes * encoded_source,
            encoded_source,
        )
        quantization_passes = 1
    previous = m * (groups - 1) * panels
    high_nonzero = (
        packet["statistics"]["dense_high_rows"]
        + packet["statistics"]["sparse_high_rows"]
    ) * panels
    result_reads, result_writes = previous, low
    if contract.result_placement == "materialized":
        result_reads += low + high_nonzero
        result_writes += low + high_nonzero
    result_beats = ceil(512 / contract.result_beat_bytes)
    # Integer FMA/constant HIGH merge preserve the proved integer range. The
    # two general FP32 scales and floating offset multiply/add stay separate.
    vector_jobs = (
        work["sparse_vector_adds"]
        + work["nonzero_integer_center_vectors"]
        + high_nonzero
        + 2 * low
        + 2 * work["floating_offset_vectors"]
        + previous
    )
    resources = dict(
        array=low + high,
        array_fp32_return=low + high,
        argument=memory_slots(arg_reads, arg_writes, contract.argument_port),
        general=max(general_source_reads + weight_loads, general_source_writes),
        result=memory_slots(
            result_reads * result_beats,
            result_writes * result_beats,
            contract.result_port,
        ),
        vector=ceil(vector_jobs / contract.vector_units),
        observer=m
        * groups
        * quantization_passes
        * (contract.header_observer_interval if header_window else 1),
        formatter=ceil(m * k * quantization_passes / 128),
        local_weight=ceil(weight_rows / contract.local_weight_ports)
        if contract.local_weight_ports
        else 0,
    )
    floor = max(resources.values())
    return dict(
        feasible=True,
        service_floor=floor,
        bottlenecks=[key for key, value in resources.items() if value == floor],
        resources=resources,
        argument_read_beats=arg_reads,
        argument_write_beats=arg_writes,
        general_read_beats=general_source_reads + weight_loads,
        general_write_beats=general_source_writes,
        result_read_beats=result_reads * result_beats,
        result_write_beats=result_writes * result_beats,
        vector_jobs=vector_jobs,
        sparse_weight_rows=weight_rows,
        loop=dict(
            order=contract.loop_order,
            n_tile_panels=n_tile,
            source_passes=source_passes,
            weight_reload_count=repetitions,
        ),
        reserved=dict(
            argument_bytes=argument_reservation,
            result_bytes=result_reservation,
            additional_local_weight_bytes=resident_weights * weight_bank
            if contract.local_weight_ports
            else 0,
        ),
    )
