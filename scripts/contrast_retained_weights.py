"""Steady-state RHS cache and resource-cap controls for horizontal contrast."""

from collections import Counter
from itertools import product

from contrast_feeder_schedule import Grid, Pipe, array_schedule, compile_tiles, schedule
from contrast_operand_lowering import MODES


def winner(modes, memory, temporary):
    choices = [(data["finish"], name, order) for name, options in modes.items()
               for order, data in options.items()
               if data["feasible"] and data["source_cache_bytes"] <= memory and data["result_bytes"] <= temporary]
    if not choices:
        return None
    earliest = min(time for time, _, _ in choices)
    return dict(finish=earliest, modes=sorted({name for time, name, _ in choices if time == earliest}),
                orders=sorted({(name, order) for time, name, order in choices if time == earliest}))


def lru_trace(keys, slots, caches):
    cache = list(caches)
    misses = []
    for key in keys:
        if key in cache:
            cache.remove(key)
        else:
            misses.append(key)
            if len(cache) == slots:
                cache.pop(0)
        cache.append(key)
    return cache, misses


def audit_lru():
    checks = 0
    for shape, route, cap, order in product(
            ((32, 128), (64, 256), (128, 128), (256, 256)), MODES, (1, 2, 8, 64),
            ("output-major", "rhs-major")):
        packets, _ = compile_tiles(Grid(*shape), route)
        keys = [packet.rhs for packet in packets]
        if order == "rhs-major":
            keys.sort()
        recent, empty_misses = lru_trace(keys, cap, [])
        steady, second_misses = lru_trace(keys, cap, recent)
        assert recent == steady
        pipe = Pipe(8, 1, cap)
        first = array_schedule(packets, pipe, order)
        second = array_schedule(packets, pipe, order, warm=True)
        assert list(keys) == [pkt.rhs for pkt, _ in first[0]] == [pkt.rhs for pkt, _ in second[0]]
        assert (first[2], second[2]) == (len(empty_misses), len(second_misses))
        checks += 1
    return checks


def study(cold):
    records = []
    totals = Counter()
    for entry in cold:
        grid, pipe = Grid(**entry["grid"]), Pipe(**entry["pipe"])
        if pipe.prep == 2:
            continue
        warm = {name: {order: schedule(grid, pipe, name, order, warm=True)
                       for order in ("output-major", "rhs-major")} for name in MODES}
        for name in MODES:
            for order, row in warm[name].items():
                base = entry["modes"][name][order]
                assert row["weight_loads"] <= base["weight_loads"]
                assert all(row[field] == base[field] for field in ("issues", "raw_read_words", "preparation_vectors"))
        comparison = []
        for raw, result in ((2**30, 2**30), (8 * 1024, 8 * 1024), (12 * 1024, 4 * 1024)):
            first = winner(entry["modes"], raw, result)
            second = winner(warm, raw, result)
            transition = (
                ("absent" if first is None else ",".join(first["modes"])),
                ("absent" if second is None else ",".join(second["modes"])),
            )
            totals[str(raw), str(result), *transition] += 1
            comparison.append(dict(source_bytes=raw, result_bytes=result, cold=first, warm=second))
        records.append(dict(grid=entry["grid"], pipe=entry["pipe"], modes=warm, capacities=comparison))
    return dict(audit=audit_lru(), cases=records,
                transitions=[[*key, value] for key, value in sorted(totals.items())])
