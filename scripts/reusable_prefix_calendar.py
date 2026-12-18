"""Price narrow, continuation and restart paths at a common accumulation cut."""

from itertools import product

from resident_repair_calendar import schedule


def study(rows, packets):
    results = []
    for bandwidth, pitch, capacity, observer in product((16, 32, 64, 128, 256), (1, 4), (2048, 8192, 32768), (1, 8)):
        def link(payload):
            return ('source', (payload+bandwidth-1)//bandwidth)

        payload = 130*packets
        wide = (link(258*packets), ('array', packets*pitch))
        prefix = (link(payload), ('array', packets*pitch), ('observer', observer))
        one = prefix + (link(129), ('array', pitch), ('observer', observer))
        continued = one + (link(128*(packets-1)), ('array', (packets-1)*pitch))
        restarted = one + wide
        live_prefix = capacity//(512*(packets+1))
        live_wide = capacity//512
        if not live_prefix:
            continue
        options = {
            'wide': schedule([wide]*len(rows), live_wide),
            'oracle_early': schedule([
                (link(payload), ('array', packets*pitch)) if row['measured']==0
                else (link(payload+129), ('array', (packets+1)*pitch)) if row['measured']==1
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
