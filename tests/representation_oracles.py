"""Independent source/header state replay and aligned-layout checks."""

from itertools import product

from raw_winograd_retention import axis_parts


def loaded_source_and_headers(shape, tile, policy):
    cohorts = list(
        product(axis_parts(shape.height, tile[0]), axis_parts(shape.width, tile[1]))
    )
    panels = shape.outputs // 128
    order = (
        list(product(range(len(cohorts)), range(panels)))
        if policy.loop == "cohort"
        else [(c, n) for n, c in product(range(panels), range(len(cohorts)))]
    )
    source_tag, header_tags = None, set()
    ingress = code_writes = header_writes = scans = comparisons = 0
    for c, n in order:
        y, x = cohorts[c]
        windows, pixels = (
            y["windows"] * x["windows"],
            y["source_pixels"] * x["source_pixels"],
        )
        for start in range(0, shape.channels, 256):
            k = min(256, shape.channels - start)
            tag = c if policy.source == "retained" else (c, start)
            if tag != source_tag:
                live = shape.channels if policy.source == "retained" else k
                stored = (
                    live
                    if policy.source_layout == "compact"
                    else (live + 127) // 128 * 128
                )
                ingress += 2 * pixels * live
                code_writes += pixels * stored
                header_writes += 2 * pixels * ((live + 127) // 128)
                source_tag, header_tags = tag, set()
            key = c, start
            if key not in header_tags:
                scans += 16 * windows * k
                comparisons += 32 * windows * ((k + 127) // 128)
                if policy.headers == "current":
                    header_tags.clear()
                header_tags.add(key)
    return ingress, code_writes, header_writes, scans, comparisons


def check_arena(layout):
    end = 0
    for buffer in layout.values():
        assert buffer["offset"] % 64 == 0 and buffer["offset"] >= end
        end = buffer["offset"] + buffer["bytes"]
    return (end + 63) // 64 * 64
