"""Independent set-based allocation and split-word audit of retained quads.

No pooled-store or codec imports. Parent mode/byte references come from the
separately independently audited exact-FP32 slab experiment. This checks tier
placement and policy, not hardware allocator latency or target energy.
"""

import struct

import numpy as np


def same(actual, expected):
    if (
        actual.dtype != expected.dtype
        or actual.shape != expected.shape
        or (actual.tobytes() != expected.tobytes())
    ):
        raise ValueError("independent pooled byte/trace comparison failed")


def audit(words, exponents, reference_banks, reference_control, arrays, fast_slots):
    groups, blocks = words.shape
    available_fast = set(range(fast_slots))
    available_secondary = set(range(fast_slots, blocks))
    current = np.full(blocks, -1, dtype=np.int32)
    modes = words == 3
    expected_locations = np.full((groups, blocks), -1, dtype=np.int32)
    reads = np.zeros((groups, blocks, 2), dtype=np.uint8)
    writes = np.zeros_like(reads)
    allocations = frees = 0
    expected_counts = []
    for group in range(groups):
        for block in range(blocks):
            old = int(current[block])
            if group:
                reads[group, block, 0] = 3 + int(0 <= old < fast_slots)
                reads[group, block, 1] = int(old >= fast_slots and old >= 0)
            if modes[group, block]:
                if old >= 0:
                    destination = (
                        available_fast if old < fast_slots else available_secondary
                    )
                    destination.add(old)
                    frees += 1
                current[block] = -1
            elif old < 0:
                source = available_fast if available_fast else available_secondary
                if not source:
                    raise ValueError("independent bounded pool exhausted")
                slot = min(source)
                source.remove(slot)
                current[block] = slot
                allocations += 1
            slot = int(current[block])
            writes[group, block, 0] = 3 + int(0 <= slot < fast_slots)
            writes[group, block, 1] = int(slot >= fast_slots and slot >= 0)
        expected_locations[group] = current
        expected_counts.append(
            (
                allocations,
                frees,
                fast_slots - len(available_fast),
                blocks - fast_slots - len(available_secondary),
            )
        )
    same(arrays["locations"], expected_locations)
    same(arrays["reads"], reads)
    same(arrays["writes"], writes)
    same(arrays["pool_history"], np.array(expected_counts, dtype=np.int32))
    same(arrays["base_words"], reference_banks[:, :3])
    for block in range(blocks):
        control = arrays["control"][block].tobytes()
        if control[:9] != reference_control[block, :9].tobytes() or any(control[13:]):
            raise ValueError("pooled mode/exponents/reserved bytes differ")
        slot = struct.unpack_from("<I", control, 9)[0]
        expected_slot = int(current[block]) if current[block] >= 0 else (1 << 32) - 1
        if slot != expected_slot:
            raise ValueError("pooled descriptor refers to the wrong exception slot")
        if current[block] >= 0:
            source = (
                arrays["fast_pool"][slot]
                if slot < fast_slots
                else arrays["secondary_pool"][slot - fast_slots]
            )
            same(source, reference_banks[block, 3])
    same(arrays["free_fast"], np.array(sorted(available_fast), dtype=np.int32))
    same(
        arrays["free_secondary"],
        np.array(sorted(x - fast_slots for x in available_secondary), dtype=np.int32),
    )
    if not np.array_equal(
        exponents[-1].T, reference_control[:, 1:9].copy().view("<i2")
    ):
        raise ValueError("independent parent exponent/control relation differs")
    return dict(
        audited_prefix_slabs=groups * blocks,
        feedback_fast_words=int(reads[:, :, 0].sum() + writes[:-1, :, 0].sum()),
        feedback_secondary_words=int(reads[:, :, 1].sum() + writes[:-1, :, 1].sum()),
        nonterminal_peak_fast_exceptions=max(x[2] for x in expected_counts[:-1]),
        nonterminal_peak_secondary_exceptions=max(x[3] for x in expected_counts[:-1]),
        allocations=allocations,
        frees=frees,
    )
