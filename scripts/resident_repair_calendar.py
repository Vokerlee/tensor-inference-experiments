"""Replay source, array and observer service with bounded live row records."""

from itertools import product


SOURCE_WIDE = 774
SOURCE_BASE = 390
SOURCE_CORRECTION = 259


def schedule(recipes, records):
    free = {'source': 0, 'array': 0, 'observer': 0}
    live = {index: (0, 0) for index in range(min(records, len(recipes)))}
    next_row = len(live)
    completion = 0
    while live:
        eligible = ((max(now, free[recipes[index][stage][0]]), index)
                    for index, (stage, now) in live.items())
        tick, row = min(eligible)
        stage, _ = live[row]
        resource, duration = recipes[row][stage]
        free[resource] = tick+duration
        if stage+1 < len(recipes[row]):
            live[row] = (stage+1, free[resource])
        else:
            completion = max(completion, free[resource])
            del live[row]
            if next_row < len(recipes):
                live[next_row] = (0, free[resource])
                next_row += 1
    return completion


def study(rows):
    results = []
    for bandwidth, pitch, capacity, observer in product((16, 32, 64, 128, 256), (1, 4), (1, 2, 4, 8), (1, 8)):
        def link(payload):
            return ('source', (payload+bandwidth-1)//bandwidth)

        wide = (link(SOURCE_WIDE), ('array', 3*pitch))
        repaired = (link(SOURCE_BASE+SOURCE_CORRECTION), ('array', 4*pitch))
        prefix = (link(SOURCE_BASE), ('array', 3*pitch), ('observer', observer))
        accepted = prefix + (link(SOURCE_CORRECTION), ('array', pitch))
        fallback = prefix + wide
        paths = {
            'wide': schedule([wide]*len(rows), capacity),
            'oracle_early': schedule([repaired if row['measured'] else wide for row in rows], capacity),
            'oracle_after_base': schedule([accepted if row['measured'] else fallback for row in rows], capacity),
            'speculative': schedule([accepted if row['certified'] else fallback for row in rows], capacity),
        }
        results.append(dict(bandwidth=bandwidth, issue=pitch, capacity=capacity,
                            observer=observer, cycles=paths))
    return results


def controls():
    single = [('source', 3), ('array', 5)]
    assert schedule([single]*3, 1) == 24
    assert schedule([single]*3, 2) == 18
    assert schedule([single]*3, 3) == 18
    assert schedule([[('source', 2), ('observer', 3), ('source', 2), ('array', 1)]], 1) == 8
    return 4
