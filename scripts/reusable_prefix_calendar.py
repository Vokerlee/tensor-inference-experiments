"""Price narrow, continuation and restart paths at a common accumulation cut."""

from itertools import product

from resident_repair_calendar import schedule


def study(rows, packets, width):
    results = []
    for bandwidth, pitch, capacity, observer in product((16, 32, 64, 128, 256), (1, 4), (2048, 8192, 32768), (1, 8)):
        def link(payload):
            return ('source', (payload+bandwidth-1)//bandwidth)

        prefix_bytes = width*32
        suffix_bytes = 256-prefix_bytes
        payload = (prefix_bytes+2)*packets
        wide = (link(258*packets), ('array', packets*pitch))
        prefix = (link(payload), ('array', packets*pitch), ('observer', observer))
        one = prefix + (link(suffix_bytes+1), ('array', pitch), ('observer', observer))
        continued = one + (link(suffix_bytes*(packets-1)), ('array', (packets-1)*pitch))
        restarted = one + wide
        live_prefix = capacity//(512*(packets+1))
        live_wide = capacity//512
        if not live_prefix:
            continue
        options = {
            'wide': schedule([wide]*len(rows), live_wide),
            'fixed_narrow': schedule([(link(payload), ('array', packets*pitch))]*len(rows), live_wide),
            'oracle_early': schedule([
                (link(payload), ('array', packets*pitch)) if row['measured']==0
                else (link(payload+suffix_bytes+1), ('array', (packets+1)*pitch)) if row['measured']==1
                else wide for row in rows
            ], live_wide),
            'oracle_continue': schedule([
                prefix if row['measured']==0 else one if row['measured']==1
                else continued for row in rows
            ], live_prefix),
            'certified_continue': schedule([
                prefix if row['certified']==0 else one if row['certified']==1
                else continued for row in rows
            ], live_prefix),
            'certified_restart': schedule([
                prefix if row['certified']==0 else one if row['certified']==1
                else restarted for row in rows
            ], live_prefix),
        }
        results.append(dict(bandwidth=bandwidth, issue=pitch, capacity=capacity,
                            observer=observer, cycles=options))
    return results
