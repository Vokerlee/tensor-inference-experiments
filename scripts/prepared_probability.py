"""Prepared fixed-codebook responses under a declared multiplicative envelope.

Exact rational arithmetic is for falsification, not a deployed hardware observer.
The profile abstains outside its one-crossing region and preserves tie owners.
"""

from bisect import bisect_left
from collections import Counter
from fractions import Fraction as F
from functools import cmp_to_key
from hashlib import sha256
import json
import struct


def fraction(value):
    return value if isinstance(value, F) else F(value)


def encode(value):
    if isinstance(value, F):
        return str(value)
    if isinstance(value, dict):
        return {str(k): encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    return value


class Codebook:
    def __init__(self, values, owners):
        self.values = tuple(map(fraction, values))
        self.owners = tuple(owners)
        if len(self.values) < 3 or self.values[0] != 0 or any(a >= b for a, b in zip(self.values, self.values[1:])):
            raise ValueError('Strict nonnegative codebook beginning at zero required')
        if len(self.owners) != len(self.values) - 1 or any(type(x) is not bool for x in self.owners):
            raise ValueError('One upper-tie-owner Boolean per boundary required')
        self.midpoints = tuple((a + b) / 2 for a, b in zip(self.values, self.values[1:]))
        self.cap = min(b / a for a, b in zip(self.midpoints, self.midpoints[1:]))
        self.identity = sha256(json.dumps(encode([self.values, self.owners]), separators=(',', ':')).encode()).hexdigest()

    def index(self, value):
        value = fraction(value)
        if value < 0:
            raise ValueError('Nonnegative source required')
        k = bisect_left(self.midpoints, value)
        if k < len(self.midpoints) and value == self.midpoints[k] and self.owners[k]:
            k += 1
        return k

    def quantize(self, value):
        return self.values[self.index(value)]


def e4m3_book():
    values = []
    for bits in range(121):
        exponent, mantissa = divmod(bits, 8)
        value = F(mantissa, 512) if exponent == 0 else F(8 + mantissa, 8) * F(2) ** (exponent - 7)
        values.append(value / 256)
    return Codebook(values, [(k + 1) % 2 == 0 for k in range(120)])


class Profile:
    def __init__(self, book, weights, upper=F(1), buckets=32):
        self.book, self.upper = book, fraction(upper)
        self.weights = tuple(map(fraction, weights))
        if not self.weights or self.upper <= 0 or any(w < 0 or w > self.upper for w in self.weights):
            raise ValueError('Nonempty in-domain anchor required')
        if type(buckets) is not int or buckets < 1:
            raise ValueError('Positive bucket count required')
        self.codes = tuple(map(book.quantize, self.weights))
        self.comparisons = 0
        self.events, self.coordinate_events = [], []
        for i, (w, code) in enumerate(zip(self.weights, self.codes, strict=True)):
            raw = []
            if w:
                k = book.index(w)
                if k < len(book.midpoints):
                    boundary = book.midpoints[k]
                    if boundary < self.upper or (boundary == self.upper and book.owners[k]):
                        raw.append((boundary / w, not not book.owners[k], book.values[k + 1] - code))
                if k > 0:
                    raw.append((w / book.midpoints[k - 1], not book.owners[k - 1], code - book.values[k - 1]))
            raw = sorted((t, closed, delta) for t, closed, delta in raw if t < book.cap)
            raw.sort(key=lambda e: (e[0], not e[1]))
            amplitude, emitted = F(0), []
            for threshold, closed, delta in raw:
                increment = max(amplitude, delta) - amplitude
                if increment:
                    event = (threshold, 0 if closed else 1, increment, i)
                    self.events.append(event)
                    emitted.append(event)
                    amplitude += increment
            self.coordinate_events.append(emitted)
        def compare(a, b):
            self.comparisons += 1
            return (a[:2] > b[:2]) - (a[:2] < b[:2])
        self.events.sort(key=cmp_to_key(compare))
        self.prefix = [F(0)]
        for event in self.events:
            self.prefix.append(self.prefix[-1] + event[2])
        bucket_totals = [F(0)] * buckets
        self.bucket_width = (book.cap - 1) / buckets
        for threshold, _, increment, _ in self.events:
            index = min(buckets - 1, int((threshold - 1) // self.bucket_width))
            bucket_totals[index] += increment
        self.bucket_prefix = []
        total = F(0)
        for value in bucket_totals:
            total += value
            self.bucket_prefix.append(total)

    def query(self, multiplier, identity=None, bucketed=False):
        k = fraction(multiplier)
        if identity is not None and identity != self.book.identity:
            raise ValueError('Codebook/scale identity changed')
        if k < 1 or k >= self.book.cap:
            return None
        if bucketed:
            index = min(len(self.bucket_prefix) - 1, int((k - 1) // self.bucket_width))
            return self.bucket_prefix[index], 1
        low, high, comparisons = 0, len(self.events), 0
        while low < high:
            middle = (low + high) // 2
            comparisons += 1
            if self.events[middle][:2] <= (k, 0):
                low = middle + 1
            else:
                high = middle
        return self.prefix[low], comparisons

    def direct(self, multiplier):
        k = fraction(multiplier)
        if k < 1:
            raise ValueError('Multiplier below one')
        return sum((max(abs(self.book.quantize(w / k) - q),
                        abs(self.book.quantize(min(self.upper, w * k)) - q))
                    for w, q in zip(self.weights, self.codes, strict=True)), F(0))

    def packet_bounds(self, multiplier, packet=128):
        if len(self.weights) % packet or packet < 1:
            raise ValueError('Full physical source packets required')
        k = fraction(multiplier)
        if k < 1:
            raise ValueError('Multiplier below one')
        maxima = [max(self.weights[i:i + packet]) for i in range(0, len(self.weights), packet)]
        lower = sum(self.book.quantize(w / k) > 0 for w in maxima)
        upper = sum(self.book.quantize(min(self.upper, k * w)) > 0 for w in maxima)
        return dict(maxima=maxima, interval=[lower, upper], packet=packet)

    def record(self):
        return dict(identity=self.book.identity, upper=self.upper, weights=self.weights, codes=self.codes,
                    cap=self.book.cap, events=self.events, coordinate_events=self.coordinate_events,
                    prefix=self.prefix, sort_comparisons=self.comparisons,
                    bucket_width=self.bucket_width, bucket_prefix=self.bucket_prefix)


def gamma(depth):
    u = F(1, 2**24)
    if depth < 0 or depth * u >= 1:
        raise ValueError('Unsafe reduction depth')
    return depth * u / (1 - depth * u)


def accumulation_allowance(numerator_depth=8, denominator_depth=8):
    g_n, g_d = gamma(numerator_depth), gamma(denominator_depth)
    if g_d >= 1:
        raise ValueError('Denominator allowance reaches one')
    return (1 + F(1, 2**24)) * (1 + g_n) / (1 - g_d) - 1


def source_multiplier(query, anchor, maxabs, ranges, scale):
    if not (len(query) == len(anchor) == len(maxabs) == len(ranges)):
        raise ValueError('Source statistic extents differ')
    u, eta = F(1, 2**24), F(1, 2**150)
    query, anchor, maxabs, ranges = [list(map(fraction, xs)) for xs in (query, anchor, maxabs, ranges)]
    scale = fraction(scale)
    def row(q):
        amplitude = sum((abs(x) * a for x, a in zip(q, maxabs, strict=True)), F(0))
        c = scale * (gamma(7) + u * (1 + gamma(7))) * amplitude
        width = scale * sum((abs(x) * r for x, r in zip(q, ranges, strict=True)), F(0)) + 2 * c
        return c, width
    c, width = row(query)
    c0, width0 = row(anchor)
    key_difference = scale * sum((abs(x - y) * r for x, y, r in zip(query, anchor, ranges, strict=True)), F(0))
    radius = key_difference + 2 * (c + c0) + u * (width + width0) + 2 * eta
    valid = scale > 0 and radius < 1 and (1 + u) * max(width, width0) + eta <= 64
    return dict(radius=radius, score_error=c, anchor_score_error=c0, score_width=width,
                anchor_score_width=width0, domain=valid,
                multiplier=(1 + u) / ((1 - u) * (1 - radius)) if valid else None)


def bf16_fraction(value):
    """Use an approximate seed, then exact rational midpoint ownership."""
    value = fraction(value)
    negative = value < 0
    magnitude = abs(value)
    if not magnitude:
        return 0
    bits = struct.unpack('<I', struct.pack('<f', float(magnitude)))[0]
    code = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
    def val(k):
        return F(struct.unpack('<f', struct.pack('<I', k << 16))[0])
    while True:
        if code > 0:
            middle = (val(code - 1) + val(code)) / 2
            if magnitude < middle or (magnitude == middle and code % 2):
                code -= 1
                continue
        middle = (val(code) + val(code + 1)) / 2
        if magnitude > middle or (magnitude == middle and code % 2):
            code += 1
            continue
        return code | (0x8000 if negative else 0)


def quotient_certificate(multiplier, response, anchor_words, anchor_codes, native_anchor,
                         value_min, value_max, mode):
    if mode not in ('raw', 'matched'):
        raise ValueError('Declared normalizer required')
    k, b = fraction(multiplier), fraction(response)
    d0, s0 = sum(map(fraction, anchor_words), F(0)), sum(map(fraction, anchor_codes), F(0))
    if d0 <= 0 or s0 <= 0:
        raise ValueError('Positive source and stored masses required')
    eps = accumulation_allowance()
    result = []
    for center, low, high in zip(native_anchor, value_min, value_max, strict=True):
        center, low, high = map(fraction, (center, low, high))
        amplitude = max(abs(low), abs(high))
        if mode == 'matched':
            radius = (high - low) * min(F(1), b / s0) + 2 * amplitude * eps
        else:
            e0 = s0 * amplitude * eps / d0
            et = k * (s0 + b) * amplitude * eps / d0
            radius = k * amplitude * b / d0 + abs(center) * (k - 1) + k * e0 + et
        interval = [center - radius, center + radius]
        images = list(map(bf16_fraction, interval))
        anchor = bf16_fraction(center)
        result.append(dict(interval=interval, rounded=images, anchor=anchor,
                           accepted=images[0] == images[1] == anchor))
    exact_codes = mode == 'matched' and b == 0
    return dict(coordinates=result, accepted=exact_codes or all(r['accepted'] for r in result),
                exact_codes=exact_codes, mass_raw=d0, mass_stored=s0)
