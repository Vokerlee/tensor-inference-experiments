"""Fixed-address four-vector accumulator slabs with exact FP32 fallback.

A slab reserves four 32-bit bank words per lane, plus a separate 16-byte
control record. Exact INT24 mode touches three data words; raw mode touches
four. Capacity is NOT reduced. This portable storage oracle does not model
decoder/adder latency, metadata ports or synthesized energy.
"""

import struct

import numpy as np

from fp32_lattice_codec import grid_exponents, lattice_integers, restore_integers


CONTROL = struct.Struct("<B4h7x")
RAW, INT24 = 0, 1


class QuadStore:
    """Only a complete slab update changes mode; neighboring addresses stay fixed.

    A raw slab preserves all FP32 bits, including NaN payloads and negative
    zero. Exceptions in any value force raw mode for that entire slab. Slabs
    are single-writer, with no atomicity guarantee for concurrent readers.
    """

    def __init__(self, blocks, lanes=128, *, max_elements=16 * 1024 * 1024):
        if (
            not isinstance(blocks, int)
            or not isinstance(lanes, int)
            or blocks <= 0
            or lanes <= 0
            or blocks * 4 * lanes > max_elements
        ):
            raise ValueError("positive bounded slab geometry required")
        self.words = np.zeros((blocks, 4, lanes), dtype=np.uint32)
        self.control = np.zeros((blocks, CONTROL.size), dtype=np.uint8)
        self.initialized = np.zeros(blocks, dtype=bool)

    def _index(self, index):
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(self.words):
            raise ValueError("slab index outside fixed allocation")

    def store(self, index, values, exponents):
        """Update one slab; return number of full-width data words written."""
        self._index(index)
        values = np.asarray(values)
        if values.shape != self.words.shape[1:] or values.dtype != np.float32:
            raise ValueError("four FP32 vectors matching the lane geometry required")
        ell = grid_exponents(exponents, 4)
        integers, flags = lattice_integers(values, ell)
        mode = INT24 if flags.all() else RAW
        if mode == INT24:
            q = integers.astype(np.uint32) & np.uint32(0xFFFFFF)
            self.words[index, 0] = q[0] | (q[1] << np.uint32(24))
            self.words[index, 1] = (q[1] >> np.uint32(8)) | (q[2] << np.uint32(16))
            self.words[index, 2] = (q[2] >> np.uint32(16)) | (q[3] << np.uint32(8))
            # The fourth word is deliberately untouched and must not be read.
        else:
            self.words[index] = np.ascontiguousarray(values).view(np.uint32)
        record = CONTROL.pack(mode, *(int(value) for value in ell))
        self.control[index] = np.frombuffer(record, dtype=np.uint8)
        self.initialized[index] = True
        return 3 if mode == INT24 else 4

    def load(self, index):
        """Return exact FP32 vectors, grid metadata and data words read."""
        self._index(index)
        if not self.initialized[index]:
            raise ValueError("uninitialized slab has no FP32 value")
        record = self.control[index].tobytes()
        if any(record[9:]):
            raise ValueError("reserved control bits must be zero")
        mode, *ell = CONTROL.unpack(record)
        exponent = np.array(ell, dtype=np.int16)
        if mode == RAW:
            return self.words[index].copy().view(np.float32), exponent, 4
        if mode != INT24:
            raise ValueError("unknown slab encoding")
        words = self.words[index]
        q = np.stack(
            (
                words[0] & np.uint32(0xFFFFFF),
                ((words[0] >> np.uint32(24)) | (words[1] << np.uint32(8)))
                & np.uint32(0xFFFFFF),
                ((words[1] >> np.uint32(16)) | (words[2] << np.uint32(16)))
                & np.uint32(0xFFFFFF),
                words[2] >> np.uint32(8),
            )
        )
        signed = (q.astype(np.int32) << np.int32(8)) >> np.int32(8)
        return restore_integers(signed, exponent), exponent, 3

    @property
    def reserved_bytes(self):
        """Data and proposed control SRAM; excludes the oracle's initialized flags."""
        return self.words.nbytes + self.control.nbytes
