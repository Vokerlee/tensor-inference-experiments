"""Packed zero-tail continuation for later half-range integer quantization.

Base cells retain a fixed eleven-bit word window. Only their zero lanes can
need a continuation. A nonempty sidecar has a bitmap over those zero lanes and
one sign/position byte per selected lane. Dense uint16 offsets address each
row's sidecar arena; uint32 row bases address the complete byte stream.
"""

from dataclasses import dataclass

import numpy as np

from bf16_query_window import (
    QueryWindow,
    as_float32,
    divided_integer_codes,
    encode as encode_base,
)


@dataclass(frozen=True)
class ContinuedWindow:
    payload: np.ndarray
    headers: np.ndarray
    cell_offsets: np.ndarray
    row_bases: np.ndarray
    sidecar: np.ndarray
    cell_size: int

    @property
    def logical_bytes(self):
        return sum(array.nbytes for array in (
            self.payload, self.headers, self.cell_offsets, self.row_bases, self.sidecar
        ))

    def decode(self, *, fine=False, fine_cells=None):
        maximum = self.headers & np.uint16(0x7FFF)
        base = QueryWindow(self.payload, maximum, self.cell_size)
        words = base.decode_words()
        read_bytes = base.logical_bytes
        # Coarse reads deliberately do not access the sidecar or its indexes.
        if fine_cells is None:
            requested = np.full(maximum.shape, bool(fine), dtype=bool)
        elif (
            not isinstance(fine_cells, np.ndarray)
            or fine_cells.dtype != np.bool_
            or fine_cells.shape != maximum.shape
        ):
            raise ValueError("fine-query mask must match the stored cells")
        else:
            requested = fine_cells
        if not np.any(requested):
            return words, read_bytes
        active = ((self.headers & 0x8000) != 0) & requested
        if not np.any(active):
            return words, read_bytes
        if (
            words.ndim != 3
            or not isinstance(self.cell_offsets, np.ndarray)
            or self.cell_offsets.dtype != np.uint16
            or self.cell_offsets.shape != self.headers.shape
            or not isinstance(self.row_bases, np.ndarray)
            or self.row_bases.dtype != np.uint32
            or self.row_bases.shape != self.headers.shape[:1]
            or not isinstance(self.sidecar, np.ndarray)
            or self.sidecar.dtype != np.uint8
            or self.sidecar.ndim != 1
        ):
            raise ValueError("malformed continuation indexes or stream")
        for row in range(len(words)):
            if not np.any(active[row]):
                continue
            row_base = int(self.row_bases[row])
            read_bytes += 4
            for cell in np.flatnonzero(active[row]):
                zero = np.flatnonzero(words[row, cell] == 0)
                mask_bytes = (len(zero) + 7) // 8
                start = row_base + int(self.cell_offsets[row, cell])
                end = start + mask_bytes
                if not len(zero) or end > len(self.sidecar):
                    raise ValueError("truncated continuation bitmap")
                bitmap = np.unpackbits(self.sidecar[start:end], bitorder="little")
                if np.any(bitmap[len(zero):]):
                    raise ValueError("nonzero padding in continuation bitmap")
                selected = zero[bitmap[:len(zero)].astype(bool)]
                finish = end + len(selected)
                if not len(selected) or finish > len(self.sidecar):
                    raise ValueError("empty or truncated continuation values")
                values = self.sidecar[end:finish].astype(np.int32)
                lower = max(int(maximum[row, cell]) - 1151, 0)
                upper = max(int(maximum[row, cell]) - 1023, 0)
                magnitude = lower + (values & 127) + 1
                if np.any(magnitude > upper):
                    raise ValueError("continuation outside its reserved word interval")
                words[row, cell, selected] = (
                    magnitude | ((values & 128) << 8)
                ).astype(np.uint16)
                read_bytes += 2 + mask_bytes + len(selected)
        return words, read_bytes

    def integer_query(self, scales, bits=8):
        """Route admitted FP32 divided queries without consulting source values.

        The two floors belong to the tested division/RNE contract. A request
        below the fine floor explicitly requires a raw-source fallback. This
        method does not choose a precision/scale or certify an arbitrary observer.
        """
        if (
            not isinstance(scales, np.ndarray)
            or scales.dtype != np.float32
            or scales.shape != self.headers.shape
            or not np.isfinite(scales).all()
            or np.any(scales < 0)
        ):
            raise ValueError("finite FP32 query scales must match stored cells")
        maximum = as_float32(self.headers & np.uint16(0x7FFF))
        base_floor = np.float32(maximum / np.float32(127))
        fine_floor = np.float32(np.float32(0.5) * maximum / np.float32(127))
        if np.any(scales < fine_floor):
            raise ValueError("query below retained range requires raw-source fallback")
        words, read_bytes = self.decode(fine_cells=scales < base_floor)
        return divided_integer_codes(words, scales, bits), read_bytes


def encode(words):
    if not isinstance(words, np.ndarray) or words.ndim != 3:
        raise ValueError("BF16 words with row, cell and lane dimensions required")
    base = encode_base(words)
    decoded = base.decode_words()
    magnitude = words & 0x7FFF
    upper = np.maximum(base.maximum_words.astype(np.int32) - 1023, 0)
    lower = np.maximum(base.maximum_words.astype(np.int32) - 1151, 0)
    extra = (magnitude > lower[..., None]) & (magnitude <= upper[..., None])
    headers = base.maximum_words.copy()
    offsets = np.zeros(headers.shape, dtype=np.uint16)
    row_bases = np.zeros(headers.shape[0], dtype=np.uint32)
    stream = bytearray()
    for row in range(len(words)):
        if len(stream) >= 1 << 32:
            raise ValueError("continuation stream exceeds uint32 addressing")
        row_bases[row] = len(stream)
        for cell in range(words.shape[1]):
            position = len(stream) - int(row_bases[row])
            if position > 65535:
                raise ValueError("continuation row exceeds uint16 addressing")
            offsets[row, cell] = position
            if not np.any(extra[row, cell]):
                continue
            headers[row, cell] |= np.uint16(0x8000)
            zero = np.flatnonzero(decoded[row, cell] == 0)
            mask = extra[row, cell, zero].astype(np.uint8)
            stream.extend(np.packbits(mask, bitorder="little").tobytes())
            source = words[row, cell, extra[row, cell]]
            position_code = (source & 0x7FFF).astype(np.int32) - lower[row, cell] - 1
            assert np.all((position_code >= 0) & (position_code <= 127))
            values = (((source & 0x8000) >> 8) | position_code).astype(np.uint8)
            stream.extend(values.tobytes())
            if len(stream) - int(row_bases[row]) > 65535:
                raise ValueError("continuation row exceeds uint16 addressing")
    return ContinuedWindow(base.payload, headers, offsets, row_bases,
                           np.frombuffer(bytes(stream), dtype=np.uint8), words.shape[-1])
