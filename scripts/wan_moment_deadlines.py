"""Finite observation classes with an explicit BF16 source arrival calendar."""

from collections import defaultdict
from itertools import product


WIDTH = 256
INGRESS = 128
TICKS = (0, 9, 18, 36, 54, 72)
VIEWS = (
    ('none', 256, ()),
    ('sum256', 256, ('sum',)),
    ('sum32', 32, ('sum',)),
    ('sign32', 32, ('sign',)),
    ('alternating32', 32, ('alternating',)),
    ('sum-alternating32', 32, ('sum', 'alternating')),
    ('sum-ramp256', 256, ('sum', 'ramp')),
    ('sum-ramp32', 32, ('sum', 'ramp')),
    ('energy256', 256, ('energy',)),
)


def moment(values, feature):
    if feature == 'energy':
        return sum(x * x for x in values)
    if feature == 'alternating':
        return sum(values[::2]) - sum(values[1::2])
    if feature == 'ramp':
        running, weighted = 0, 0
        for x in values:
            weighted += running
            running += x
        return weighted
    total = sum(values)
    return (total > 0) - (total < 0) if feature == 'sign' else total


def signature(rows, grain, features):
    return tuple(moment(row[start:start + grain], field) for row in rows
                 for start in range(0, len(row), grain) for field in features)


def calendar(rows, grain, features, order):
    frames, width = len(rows), len(rows[0])
    packets = width // WIDTH
    blocks = width // grain
    assert width == packets * WIDTH and WIDTH % grain == 0
    events = []
    for frame, group in product(range(frames), range(blocks)):
        start = group * grain
        packet, first = divmod(start, WIDTH)
        seq = frame * packets + packet if order == 'frame' else packet * frames + frame
        tick = (seq * WIDTH + first + grain + INGRESS - 1) // INGRESS
        packet_start = packet * WIDTH
        peak = max(map(abs, rows[frame][packet_start:packet_start + WIDTH]))
        for field in features:
            if field == 'sign':
                bits = 2
            elif field == 'energy':
                bits = max(1, (grain * peak**2).bit_length())
            elif field == 'ramp':
                bits = 1 + (peak * grain * (grain - 1) // 2).bit_length()
            else:
                bits = 1 + (grain * peak).bit_length()
            events.append((tick, bits))
    return events


def snapshot(menus, keys):
    classes = defaultdict(list)
    for value, key in zip(menus, keys, strict=True):
        classes[key].append(value)
    cover = direct_winograd = conflicts = with_fallback = safe_both = 0
    for values in classes.values():
        observed = set(values)
        available = 3
        for mask in observed:
            available &= mask
        cover += len(values) if available else 0
        safe_both += len(values) if available == 3 else 0
        ambiguous = 1 in observed and 2 in observed
        unresolved = not available and any(observed)
        direct_winograd += int(ambiguous)
        conflicts += len(values) if unresolved else 0
        with_fallback += int(0 in observed and any(observed))
    return dict(classes=len(classes), safe=cover, safe_both=safe_both, unresolved=conflicts,
                disjoint_low_menus=direct_winograd, mixed_fallback=with_fallback)


def views(rows, states, budgets):
    result = {}
    for name, grain, features in VIEWS:
        messages = [signature(source, grain, features) for source, _ in states]
        by_order = {}
        for order in ('frame', 'packet'):
            events = calendar(rows, grain, features, order)
            counts = {}
            for tick in TICKS:
                ids = [i for i, (release, _) in enumerate(events) if release <= tick]
                keys = [tuple(message[i] for i in ids) for message in messages]
                totals = {k: snapshot([labels[k] for _, labels in states], keys) for k in budgets}
                counts[tick] = dict(bits=sum(events[i][1] for i in ids), summaries=len(ids), budgets=totals)
            by_order[order] = counts
        result[name] = by_order
    return result


def controls():
    assert snapshot([1, 2, 0, 3], [0, 0, 0, 0]) == dict(classes=1, safe=0, safe_both=0, unresolved=4,
                                                         disjoint_low_menus=1, mixed_fallback=1)
    assert snapshot([1, 2, 0, 3], [0, 1, 2, 0]) == dict(classes=3, safe=3, safe_both=0, unresolved=0,
                                                         disjoint_low_menus=0, mixed_fallback=0)
    rows = ((1,) * 512,) * 4
    frame = calendar(rows, 128, ('sum',), 'frame')
    packet = calendar(rows, 128, ('sum',), 'packet')
    assert [tick for tick, _ in frame] == list(range(1, 17))
    assert [tick for tick, _ in packet][:4] == [1, 2, 9, 10]
    assert sum(bits for _, bits in frame) == 16 * 9
    assert moment((2, 3, 5, 7), 'alternating') == -3
    assert moment((2, 3, 5, 7), 'ramp') == 17
    return 7
