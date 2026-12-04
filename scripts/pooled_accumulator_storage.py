"""Exact quad storage with fixed three-word bases and bounded exception tiers.

Raw mode places three FP32 words in the base and only its fourth word in a
pooled slot. Fast and secondary slot counts sum to the slab count, covering
the all-raw worst case. This relocates capacity between memory tiers; total
data capacity remains FP32-sized. It is not a new general compression scheme.
"""

import heapq
import struct

import numpy as np

from quad_accumulator_storage import CONTROL, INT24, RAW, QuadStore


POOLED_CONTROL = struct.Struct("<B4hI3x")
NO_SLOT = (1 << 32) - 1
UNINITIALIZED = 2


class PooledQuadStore:
    """Single-writer storage; existing raw slots are reused without promotion.

    A new raw slab takes a free fast slot, then a secondary slot. Returning
    to compact mode frees its old slot. No whole-slab migration or neighbor
    relocation occurs. Heap allocation is a software oracle; an equivalent
    hardware allocator, pointers and dependencies still require evaluation.
    """

    def __init__(self, blocks, *, fast_slots, lanes=128, max_elements=16 * 1024 * 1024):
        # Reuse the validated exact codec through one explicitly charged
        # staging slab, rather than duplicate its bitfield/packing arithmetic.
        self.staging = QuadStore(1, lanes, max_elements=max_elements)
        if (
            type(blocks) is not int
            or type(fast_slots) is not int
            or not 0 <= fast_slots <= blocks
            or not 0 < blocks < NO_SLOT
            or blocks * 4 * lanes > max_elements
        ):
            raise ValueError(
                "positive bounded slabs and valid fast-slot partition required"
            )
        self.base = np.zeros((blocks, 3, lanes), dtype=np.uint32)
        self.fast = np.zeros((fast_slots, lanes), dtype=np.uint32)
        self.secondary = np.zeros((blocks - fast_slots, lanes), dtype=np.uint32)
        self.control = np.zeros((blocks, POOLED_CONTROL.size), dtype=np.uint8)
        self.control[:, 0] = UNINITIALIZED
        self.free_fast = list(range(fast_slots))
        self.free_secondary = list(range(blocks - fast_slots))
        self.allocations = self.frees = 0
        self.last_access = dict(fast_words=0, secondary_words=0)

    def _index(self, index):
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(self.base):
            raise ValueError("slab index outside fixed base allocation")

    def _record(self, index):
        record = self.control[index].tobytes()
        if any(record[13:]):
            raise ValueError("reserved pooled control bytes must be zero")
        mode, *fields = POOLED_CONTROL.unpack(record)
        ell, slot = fields[:4], fields[4]
        if mode not in (RAW, INT24, UNINITIALIZED):
            raise ValueError("unknown pooled mode")
        if mode == RAW and slot >= len(self.base):
            raise ValueError("raw exception slot outside bounded pools")
        if mode == INT24 and slot != NO_SLOT:
            raise ValueError("compact slab must not reference an exception slot")
        return mode, ell, slot

    def _slot(self, index):
        if index < len(self.fast):
            return self.fast[index], True
        return self.secondary[index - len(self.fast)], False

    def _allocate(self):
        if self.free_fast:
            slot = heapq.heappop(self.free_fast)
        elif self.free_secondary:
            slot = len(self.fast) + heapq.heappop(self.free_secondary)
        else:
            raise ValueError("bounded exception pools exhausted before mutation")
        self.allocations += 1
        return slot

    def _free(self, slot):
        if slot < len(self.fast):
            heapq.heappush(self.free_fast, slot)
        else:
            heapq.heappush(self.free_secondary, slot - len(self.fast))
        self.frees += 1

    def store(self, index, values, exponents):
        self._index(index)
        old_mode, _, old_slot = self._record(index)
        words = self.staging.store(0, values, exponents)
        mode = INT24 if words == 3 else RAW
        slot = NO_SLOT
        if mode == RAW:
            slot = old_slot if old_mode == RAW else self._allocate()
        if old_mode == RAW and mode == INT24:
            self._free(old_slot)
        self.base[index] = self.staging.words[0, :3]
        fast_words, secondary_words = 3, 0
        if mode == RAW:
            destination, is_fast = self._slot(slot)
            destination[:] = self.staging.words[0, 3]
            fast_words += int(is_fast)
            secondary_words += int(not is_fast)
        _, *ell = CONTROL.unpack(self.staging.control[0].tobytes())
        self.control[index] = np.frombuffer(
            POOLED_CONTROL.pack(mode, *ell, slot), dtype=np.uint8
        )
        self.last_access = dict(fast_words=fast_words, secondary_words=secondary_words)
        return words

    def load(self, index):
        self._index(index)
        mode, ell, slot = self._record(index)
        if mode == UNINITIALIZED:
            raise ValueError("uninitialized pooled slab")
        self.staging.words[0, :3] = self.base[index]
        fast_words, secondary_words = 3, 0
        if mode == RAW:
            source, is_fast = self._slot(slot)
            self.staging.words[0, 3] = source
            fast_words += int(is_fast)
            secondary_words += int(not is_fast)
        self.staging.control[0] = np.frombuffer(
            CONTROL.pack(mode, *ell), dtype=np.uint8
        )
        self.staging.initialized[0] = True
        result = self.staging.load(0)
        self.last_access = dict(fast_words=fast_words, secondary_words=secondary_words)
        return result

    def inventory(self):
        # A proposed bounded free-slot stack needs one UINT32 index per
        # possible slot, plus two 32-bit stack heads/counts. Python heap/list
        # object overhead is not a hardware implementation estimate.
        allocator_bytes = len(self.base) * 4 + 8
        return dict(
            fast_base_bytes=self.base.nbytes,
            fast_exception_reserved_bytes=self.fast.nbytes,
            secondary_exception_reserved_bytes=self.secondary.nbytes,
            control_bytes=self.control.nbytes,
            proposed_free_stack_bytes=allocator_bytes,
            fast_resident_bytes_before_staging=(
                self.base.nbytes
                + self.fast.nbytes
                + self.control.nbytes
                + allocator_bytes
            ),
            proposed_codec_staging_bytes=self.staging.reserved_bytes,
            uncompressed_data_bytes=len(self.base) * 4 * self.base.shape[-1] * 4,
            live_fast_exceptions=len(self.fast) - len(self.free_fast),
            live_secondary_exceptions=len(self.secondary) - len(self.free_secondary),
            allocations=self.allocations,
            frees=self.frees,
        )
