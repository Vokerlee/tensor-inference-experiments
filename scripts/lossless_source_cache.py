"""Classical lossless word codecs as a strong source/query control.

Frame size selection minimizes bytes only. Random access records touched byte
offsets, not physical transactions. A query may announce its error budget after
preparation; no original tensor or persistent source-valued memo is retained.
"""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction as F
import struct

from finite_native_cache import PARAMETERS, book, source_value, words
from floating_observations import power
from safe_retargeting import Refused

RAW, PREFIX, PALETTE = range(3)


@dataclass(frozen=True)
class WordCache:
    source_id: str
    epoch: int
    frame: bytes


def _pack(values, width):
    packed = 0
    for i, v in enumerate(values):
        packed |= v << (i * width)
    return packed.to_bytes((len(values) * width + 7) // 8, 'little')


def frames(source_words):
    ws = tuple(source_words)
    if not 1 <= len(ws) <= 65535:
        raise ValueError('the frame length must be in 1..65535')
    for w in ws:
        if type(w) is not int or not 0 <= w < 65536 or (w >> 7) & 255 == 255:
            raise ValueError('raw finite BF16 words are required')
    def header(mode):
        return struct.pack('<BH', mode, len(ws))
    raw = header(RAW) + struct.pack('<' + 'H' * len(ws), *ws)
    different = 0
    for w in ws:
        different |= w ^ ws[0]
    width = different.bit_length()
    base = ws[0] & ~((1 << width) - 1)
    prefix = header(PREFIX) + struct.pack('<BH', width, base)
    prefix += _pack(tuple(w - base for w in ws), width)
    palette = sorted(set(ws))
    indices = {w: i for i, w in enumerate(palette)}
    packed = _pack(tuple(indices[w] for w in ws), (len(palette) - 1).bit_length())
    dictionary = struct.pack('<H' + 'H' * len(palette), len(palette), *palette)
    return raw, prefix, header(PALETTE) + dictionary + packed


def prepare(source_words, *, source_id, epoch=0):
    if not source_id or type(epoch) is not int or epoch < 0:
        raise ValueError('source identity and nonnegative epoch are required')
    options = frames(source_words)
    selected = min(range(3), key=lambda mode: (len(options[mode]), mode))
    return WordCache(source_id, epoch, options[selected])


class Reader:
    """One query-local reader; offsets account for metadata and repeated reuse."""
    def __init__(self, cache):
        self.frame = cache.frame
        self.offsets = set()
        self.mode = self.integer(0, 1)
        self.length = self.integer(1, 2)
        if not self.length:
            raise Refused('empty source frame')
        if self.mode == RAW:
            expected = 3 + 2 * self.length
        elif self.mode == PREFIX:
            self.width = self.integer(3, 1)
            self.base = self.integer(4, 2)
            if self.width > 16:
                raise Refused('invalid prefix width')
            expected = 6 + (self.length * self.width + 7) // 8
        elif self.mode == PALETTE:
            self.count = self.integer(3, 2)
            if not self.count:
                raise Refused('empty source palette')
            self.width = (self.count - 1).bit_length()
            expected = 5 + 2 * self.count + (self.length * self.width + 7) // 8
        else:
            raise Refused('unknown source codec')
        if len(self.frame) != expected:
            raise Refused('source frame length mismatch')

    def integer(self, offset, length):
        if offset < 0 or offset + length > len(self.frame):
            raise Refused('source access outside its frame')
        self.offsets.update(range(offset, offset + length))
        return int.from_bytes(self.frame[offset:offset + length], 'little')

    def bits(self, offset, index, width):
        if not width:
            return 0
        bit = index * width
        start, shift = divmod(bit, 8)
        length = (shift + width + 7) // 8
        return (self.integer(offset + start, length) >> shift) & ((1 << width) - 1)

    def word(self, index):
        if type(index) is not int or not 0 <= index < self.length:
            raise Refused('source coordinate outside its frame')
        if self.mode == RAW:
            return self.integer(3 + 2 * index, 2)
        if self.mode == PREFIX:
            return self.base + self.bits(6, index, self.width)
        j = self.bits(5 + 2 * self.count, index, self.width)
        if j >= self.count:
            raise Refused('invalid source palette index')
        return self.integer(5 + 2 * j, 2)


@dataclass(frozen=True)
class Trace:
    accesses: tuple
    decoded_words: int
    decisions: int


@dataclass(frozen=True)
class Answer:
    payload: bytes
    trace: Trace


class QueryRefused(Refused):
    def __init__(self, trace):
        super().__init__('finite source distance exceeds the requested tolerance')
        self.trace = trace


def _inputs(groups, coordinates, expected_bindings):
    groups, coordinates = tuple(groups), tuple(coordinates)
    if not groups or not coordinates:
        raise Refused('nonempty retained parents and coordinates are required')
    if tuple((g.source_id, g.epoch) for g in groups) != tuple(expected_bindings):
        raise Refused('source/version bindings do not match')
    readers = tuple(Reader(g) for g in groups)
    for g, i in coordinates:
        if (type(g) is not int or not 0 <= g < len(readers)
                or type(i) is not int or not 0 <= i < readers[g].length):
            raise Refused('source coordinate outside its frame')
    return readers, coordinates


def _trace(readers, decoded=0, decisions=0):
    return Trace(tuple(tuple(sorted(r.offsets)) for r in readers), decoded, decisions)


def materialize(groups, coordinates, *, expected_bindings):
    """Reconstruct original words, including signed zeros, without source replay."""
    readers, coordinates = _inputs(groups, coordinates, expected_bindings)
    ws = tuple(readers[g].word(i) for g, i in coordinates)
    return Answer(struct.pack('<' + 'H' * len(ws), *ws), _trace(readers))


def query(groups, coordinates, name, scale, *, epsilon, expected_bindings):
    if (name not in PARAMETERS or type(scale) is not int
            or not isinstance(epsilon, F) or epsilon < 0):
        raise Refused('a supported target, integer scale and nonnegative exact budget are required')
    readers, coordinates = _inputs(groups, coordinates, expected_bindings)
    ordered, table, step = book(name), words(name), power(scale)
    memo, output = {}, []
    for g, i in coordinates:
        raw = readers[g].word(i)
        if raw not in memo:
            x = source_value(raw)
            normalized = x / step
            j = bisect_left(ordered, normalized)
            near = ordered[max(0, j - 1):min(len(ordered), j + 1)]
            y = min(near, key=lambda v: (abs(v - normalized), table[v] & 1, table[v]))
            if abs(y * step - x) > epsilon:
                raise QueryRefused(_trace(readers, len(memo) + 1, len(memo) + 1))
            memo[raw] = table[y]
        output.append(memo[raw])
    return Answer(bytes(output), _trace(readers, len(memo), len(memo)))
