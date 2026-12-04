"""Causal source-byte live sets under declared producer and encoder schedules.

A step admits one complete producer vector and services a declared number of
ready vectors. It is an abstract ordering unit, NOT a hardware cycle. Every
incoming vector is staged and later read; no same-step bypass or hidden port is
assumed. Completed byte-slot output stays live until the global statistics
barrier. Operand banks, alignment, original norm state and PPA are outside this
source-only ledger and must be charged by an integration model.
"""

from collections import deque
from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class Geometry:
    rows: int
    channels: int
    producer: int = 128
    reduction: int = 256

    def __post_init__(self):
        if (
            any(
                type(x) is not int or x < 1
                for x in (self.rows, self.channels, self.producer, self.reduction)
            )
            or self.producer % 8
            or self.channels % self.producer
            or self.reduction % self.producer
        ):
            raise ValueError(
                "positive complete byte-packed producer cells and aligned reduction required"
            )

    def order(self, row_tile):
        if type(row_tile) is not int or row_tile < 1:
            raise ValueError("positive row tile required")
        for start in range(0, self.rows, row_tile):
            for panel in range(self.channels // self.producer):
                for row in range(start, min(start + row_tile, self.rows)):
                    yield row, panel


def eager_source(geometry, *, row_tile, service_vectors=1, carrier=False):
    """Finalize fixed8 groups as soon as ranges arrive, retaining completed bytes.

    `carrier=True` assumes an ADDITIONAL producer-rate fine encoder and a
    separate continuation recoder. Equal abstract service counts do not imply
    equal area, latency or energy to the raw-source direct encoder. Runtime
    lower-width choices after a global barrier need retained carrier metadata;
    this eager fixed8 path explicitly drops that future-query capability.
    """
    if type(service_vectors) is not int or service_vectors < 1:
        raise ValueError("positive declared vector service required")
    p, k, m, c = geometry.producer, geometry.reduction, geometry.rows, geometry.channels
    source_vector = p + p // 8 + 4 if carrier else 4 * p
    waiters, queue, scaled = {}, deque(), set()
    temporary = output = peak_temporary = peak_total = 0
    maximum_wait = served = step = 0
    source_writes = source_reads = 0
    groups_per_row = ceil(c / k)
    pending_after_production = None

    def observe_peak():
        nonlocal peak_total, peak_temporary
        peak_total = max(peak_total, temporary + output)
        peak_temporary = max(peak_temporary, temporary)

    def service():
        nonlocal temporary, output, maximum_wait, served, source_reads
        for _ in range(min(service_vectors, len(queue))):
            group, arrival = queue.popleft()
            temporary -= source_vector
            source_reads += source_vector
            output += p
            if group not in scaled:
                scaled.add(group)
                output += 2
            maximum_wait = max(maximum_wait, step - arrival)
            served += 1
            observe_peak()

    for row, panel in geometry.order(row_tile):
        step += 1
        group = row, panel // (k // p)
        entries = waiters.setdefault(group, [])
        entries.append((group, step))
        temporary += source_vector
        source_writes += source_vector
        expected = min(k // p, c // p - group[1] * (k // p))
        if len(entries) == expected:
            queue.extend(entries)
            del waiters[group]
        observe_peak()
        service()
    production_steps = step
    pending_after_production = temporary
    assert not waiters
    while queue:
        step += 1
        service()
    assert temporary == 0 and served == m * (c // p)
    assert output == m * (c + groups_per_row * 2)
    return dict(
        geometry=dict(rows=m, channels=c, producer=p, reduction=k),
        temporary_format="fp32-header-continuation" if carrier else "raw-fp32",
        row_tile=row_tile,
        service_vectors_per_abstract_step=service_vectors,
        producer_panel_visits=ceil(m / row_tile) * (c // p),
        production_steps=production_steps,
        completed_at_step=step,
        post_production_drain_steps=step - production_steps,
        maximum_vector_wait_steps=maximum_wait,
        temporary_bytes_at_statistics_barrier=pending_after_production,
        peak_temporary_source_bytes=peak_temporary,
        peak_total_source_bytes=peak_total,
        final_valid_byte_slots_and_int16_scales_bytes=output,
        temporary_source_write_bytes=source_writes,
        temporary_source_read_bytes=source_reads,
        final_source_write_bytes=output,
        original_fp32_values_observed=m * c,
        source_float_quantized_values=m * c,
        additional_integer_recode_values=m * c if carrier else 0,
        maximum_staged_vectors=ceil(peak_temporary / source_vector),
        includes_independent_producer_rate_fine_encoder=carrier,
        contains_hardware_timing_or_energy=False,
    )


def deferred_carrier(geometry):
    """Retain future2..8-width query support until statistics finish.

    This format can stream recoded output to a receiver or materialize it. Both
    ledger alternatives are reported without silently allocating both at once.
    """
    m, c, p, k = geometry.rows, geometry.channels, geometry.producer, geometry.reduction
    source = m * (c + c // 8 + (c // p) * 4)
    final = m * (c + ceil(c / k) * 2)
    return dict(
        retained_carrier_bytes=source,
        source_write_bytes=source,
        recode_source_read_bytes=source,
        materialized_final_write_bytes=final,
        out_of_place_materialization_upper_bound_bytes=source + final,
        source_float_quantized_values=m * c,
        deferred_integer_recode_values=m * c,
        original_fp32_values_observed=m * c,
        supports_future_widths=list(range(2, 9)),
        raw_fp32_deferred_bytes=4 * m * c,
        limitations="In-place packing and receiver-order ports require a separate schedule; no cycle/energy claim",
    )
