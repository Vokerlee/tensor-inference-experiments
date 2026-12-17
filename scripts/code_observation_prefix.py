"""Encode position-indexed prefixes of the actual finite packet code."""

from math import ceil

import numpy as np

from contrast_operand_lowering import INPUT, cover, quantize, transform
from dyadic_activation_codebook import E2M1, E4M3FN


def symbols(raw, route, fmt, unit, packet_width):
    terms = transform(INPUT, raw) if route == 'temporal-winograd' else raw
    spans = tuple((start, min(start + packet_width, len(terms[0])))
                  for start in range(0, len(terms[0]), packet_width))
    decoded, packed = [], []
    if fmt.startswith('int'):
        magnitude_bits = int(fmt[3:]) - 1
        for row in terms:
            codes = []
            reconstruction = []
            for start, stop in spans:
                packet = row[start:stop]
                stride = cover(packet, magnitude_bits + 1)
                represented = quantize(packet, magnitude_bits + 1)
                codes.extend((int(v < 0) << magnitude_bits) | (abs(v) >> stride) for v in represented)
                reconstruction.extend(represented)
            decoded.append(np.asarray(reconstruction, dtype=float)/unit)
            packed.append(codes)
    else:
        book = {'e2m1': E2M1, 'e4m3': E4M3FN}[fmt]
        lookup = {value: index for index, value in enumerate(book.codes)}
        magnitude_bits = len(lookup).bit_length() - int(len(lookup) & (len(lookup)-1) == 0)
        for row in terms:
            represented, exponent, scales = book.packet_row(row, spans)
            codes = []
            for (start, stop), scale in zip(spans, scales, strict=True):
                shift = scale - book.fraction_bits + exponent
                # The decoded equivalent code identifies both signed zeros.
                codes.extend((int(x < 0) << magnitude_bits) | lookup[abs(x) >> shift]
                             for x in represented[start:stop])
            packed.append(codes)
            decoded.append(np.ldexp(np.asarray(represented, dtype=float), -exponent)/unit)
    return np.asarray(packed, dtype=np.int16), 1 + magnitude_bits, np.asarray(decoded)


def arrival(streams, tag_bits, width, port_bytes, word_lanes=32):
    """One ready word/tick, with packed sideband shared across all streams."""
    ready = 0
    max_pending = 0
    # At tick i expose one word from each stream, then send sideband bits.
    for first in range(0, width, word_lanes):
        ready += streams * tag_bits * min(word_lanes, width-first)
        max_pending = max(max_pending, ready)
        ready = max(0, ready - 8 * port_bytes)
    return dict(payload_bits=streams*tag_bits*width, peak_pending_bits=max_pending,
                extra_ticks=ceil(ready/(8*port_bytes)), words=ceil(width/word_lanes))


def credited_arrival(streams, tag_bits, width, port_bytes, credit_bytes, word_lanes=32):
    """Earliest source completion when an atomic tag word needs FIFO credit."""
    per_tick, capacity = 8*port_bytes, 8*credit_bytes
    pending = slots = stalled = 0
    for start in range(0,width,word_lanes):
        amount = streams*tag_bits*min(word_lanes,width-start)
        if amount > capacity:
            return None
        idle = max(0, -(-(amount+pending-capacity)//per_tick))
        stalled += idle
        slots += idle + 1
        pending = max(0, pending - idle*per_tick) + amount
        assert pending <= capacity
        pending = max(0,pending-per_tick)
    return dict(last_source_tick=slots, source_stalls=stalled, last_tag_tick=slots-(-pending//per_tick))


def service_controls():
    from itertools import product

    checked = 0
    for words, bits, service, credit in product(range(1,7),(1,4,8,12,16,24,32,64,80),(1,2,4),(1,2,4,8)):
        ready = 0
        state = [(0,0)]
        if bits > 8*credit:
            assert credited_arrival(1,bits,words,service,credit,1) is None
            checked += 1
            continue
        while min(index for index,_ in state)<words:
            assert ready < 100
            current = set()
            for index, remaining in state:
                current.add((index,max(0,remaining-8*service)))
                if index<words and remaining+bits<=8*credit:
                    current.add((index+1,max(0,remaining+bits-8*service)))
            ready += 1
            ends = [remaining for index,remaining in current if index==words]
            if ends:
                expected = ready, ready + ceil(min(ends)/(8*service))
                break
            state = list(current)
        traced=credited_arrival(1,bits,words,service,credit,1)
        assert (traced['last_source_tick'],traced['last_tag_tick'])==expected
        checked += 1
    return checked


def allocate_prefixes(energy, capacity, budget):
    """Minimize a prepared geometric score at a common bit budget."""
    streams, packets = energy.shape
    if not 0 <= budget <= streams*capacity:
        raise ValueError('bit budget outside code dimensions')
    assigned = np.zeros_like(energy,dtype=int)
    columns = np.arange(packets)
    for _ in range(budget):
        gain = np.where(assigned<capacity, energy*np.exp2(-2*assigned), -1.)
        selected = np.argmax(gain, axis=0)
        assigned[selected,columns] += 1
    return assigned


def allocation_controls():
    from itertools import product

    checked = 0
    for energy in product(range(4),repeat=3):
        values = np.asarray(energy,dtype=float)
        for budget in range(10):
            plan = allocate_prefixes(values[:,None],3,budget)[:,0]
            cost = float(values @ np.exp2(-2*plan))
            assert sum(plan)==budget
            for options in product(range(4),repeat=3):
                if sum(options)==budget:
                    assert cost <= values @ np.exp2(-2*np.asarray(options))
                    checked += 1
    return checked
