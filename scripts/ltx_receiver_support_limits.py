"""Measure necessary conditions for early ReLU support removal on LTX."""

from collections import Counter
from itertools import product

from ltx_partial_tile_accuracy import POINTS
from spatial_receiver_issue_floor import ceil_ratio, dependencies


GROUPS = (16, 32, 64, 128)
SCALED_MARGINS = (0, 1, 5, 10)


def point_support(reference, channels):
    """Read oracle reference signs only, at progressively stricter headroom."""
    width = len(reference[POINTS[0]])
    assert all(len(vector) == width for vector in reference.values())
    top = max(abs(x) for vector in reference.values() for x in vector)
    peak = {site: max(values) for site, values in reference.items()}
    counters = Counter()
    retired = {}
    for group, margin in product(GROUPS, SCALED_MARGINS):
        lanes = range(0, width, group)
        removed_groups = 0
        for site in POINTS:
            removed_groups += sum(max(reference[site][lo:lo + group]) <= -(margin * top / 100)
                                  for lo in lanes)
        counters[f"group/{group}/{margin}/slots"] += len(lanes) * len(POINTS)
        counters[f"group/{group}/{margin}/removed"] += removed_groups
    direct_per_site = ceil_ratio(27 * channels, 256)
    transformed_per_plane = ceil_ratio(3 * channels, 256)
    for margin in SCALED_MARGINS:
        live = tuple(site for site in POINTS if peak[site] > -(margin * top / 100))
        removed = len(POINTS) - len(live)
        retired[margin] = sum((site in live) << index for index, site in enumerate(POINTS))
        counters[f"panel/{margin}/dead"] += removed
        counters[f"panel/{margin}/tiles"] += int(bool(removed))
        counters[f"panel/{margin}/fully-dead"] += int(not live)
        counters[f"panel/{margin}/saved-direct-issues"] += direct_per_site * removed
        counters[f"panel/{margin}/saved-f2-issues"] += transformed_per_plane * (16 - len(dependencies(live)))
        counters[f"panel/{margin}/possible-direct-issues"] += direct_per_site * 4
        counters[f"panel/{margin}/possible-f2-issues"] += transformed_per_plane * 16
    return counters, retired


def controls():
    direct, masks = point_support({site: (5.0, -4.0) if site[1] == 0 else (-2.0, -3.0)
                                   for site in POINTS}, 256)
    assert masks[0] == 5
    assert direct["panel/0/saved-f2-issues"] == 12
    assert direct["panel/0/saved-direct-issues"] == 54
    relu, masks = point_support(dict.fromkeys(POINTS, (0.0, -4.0)), 128)
    assert masks == {0: 0, 1: 15, 5: 15, 10: 15}
    assert relu["panel/0/fully-dead"] == 1
