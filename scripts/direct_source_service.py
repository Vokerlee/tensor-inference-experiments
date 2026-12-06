"""Conservative source-delivery witness with an explicit direct-mapped cache.

Each bank uses a combined tag/data single-port probe. Hits deliver at that
phase's end. Misses take a source-read phase, then cache-fill plus registered
bypass delivery. Distinct banks operate independently; requests never overlap.
Source is already resident. This hypothetical protocol excludes producer ingress,
transforms and receiving products; service phases are not target clock cycles.
"""

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import struct

from context_source_replay import requests, update_identity


@dataclass(frozen=True)
class Cache:
    words: int
    banks: int = 128
    source_rows: int = 1024

    def __post_init__(self):
        if (
            any(
                type(n) is not int or n < 1
                for n in (self.words, self.banks, self.source_rows)
            )
            or self.words % self.banks
            or any(n & (n - 1) for n in (self.banks, self.source_rows, self.rows))
            or self.rows > self.source_rows
        ):
            raise ValueError("power-of-two banks/rows and finite direct cache required")

    @property
    def rows(self):
        return self.words // self.banks

    @property
    def tag_bits(self):
        return (self.source_rows // self.rows).bit_length() - 1


def replay(plan, cache, *, source_cell_padding=0):
    layout = plan.layout()
    if type(source_cell_padding) is not int or source_cell_padding not in (0, 1):
        raise ValueError("explicit zero/one source-cell padding required")
    if source_cell_padding and plan.packing != 1:
        raise ValueError("this padding control applies to raw BF16 cells only")
    storage_words = layout.cells * (layout.cell_words + source_cell_padding)
    if storage_words > cache.banks * cache.source_rows:
        raise ValueError("source cohort exceeds the declared backing SRAM")
    contents = [None] * cache.words
    identity, witness = hashlib.sha256(), hashlib.sha256()
    hits = misses = phases = largest = tasks = header_tasks = 0
    peak_bank_steps = 0
    no_cache_steps = 0
    for request in requests(plan):
        update_identity(identity, request)
        grouped = defaultdict(list)
        for word in request.words:
            address = word + (word // 128) * source_cell_padding
            grouped[address % cache.banks].append((word, address))
        no_cache_steps += max(map(len, grouped.values()))
        task_steps = 0
        for bank, words in sorted(grouped.items()):
            outcomes = bytearray()
            for word, address in words:
                slot = address % cache.words
                tag = address // cache.words
                hit = contents[slot] == tag
                outcomes.append(int(not hit))
                if hit:
                    hits += 1
                else:
                    misses += 1
                    # Logical update represents the protocol's final fill phase.
                    contents[slot] = tag
            steps = len(words) + 2 * sum(outcomes)
            task_steps = max(task_steps, steps)
            witness.update(struct.pack("<4I", tasks, bank, len(words), steps))
            witness.update(outcomes)
        tasks += 1
        header_tasks += int(request.plane < 0)
        phases += task_steps
        peak_bank_steps = max(peak_bank_steps, task_steps)
        largest = max(largest, len(request.words))
    result = dict(
        request_sha256=identity.hexdigest(),
        service_witness_sha256=witness.hexdigest(),
        requests=tasks,
        common_header_requests=header_tasks,
        source_read_words=misses,
        cache_probe_reads=hits + misses,
        cache_fill_writes=misses,
        cache_hit_words=hits,
        delivered_words=hits + misses,
        serial_delivery_service_phases=phases,
        maximum_request_service_phases=peak_bank_steps,
        cache_data_bytes=2 * cache.words,
        cache_tag_valid_bits=cache.words * (cache.tag_bits + 1),
        cache_tag_bits_per_entry=cache.tag_bits,
        cache_tag_valid_bytes=(cache.words * (cache.tag_bits + 1) + 7) // 8,
        gather_staging_bytes=2 * largest,
        source_fetch_register_bytes=2 * cache.banks,
        source_capacity_bytes=2 * cache.banks * cache.source_rows,
        source_payload_bytes=2 * layout.words,
        contains_target_cycles_or_energy=False,
    )
    # Preserve the recorded unpadded result schema and identities exactly.
    if source_cell_padding:
        result.update(
            source_cell_padding_words=source_cell_padding,
            source_storage_bytes=2 * storage_words,
            no_cache_source_service_phases=no_cache_steps,
        )
    return result
