"""Count plane-local compaction and the traffic of restoring the channel order."""

from collections import Counter
from itertools import product

from receiver_panel_support import bit_union, costs, lower_count, panels, winograd_bits


def role_groups(readouts, order, width, channels, k_width):
    """Prepare a separate packing for each live plane, in a stable channel order."""
    fragments = -(-channels // k_width)
    supports = tuple(winograd_bits(mask) for mask in readouts)
    before = {lane: index for index, lane in enumerate(order)}
    packed = []
    moved = []
    for plane in range(16):
        active = [lane for lane in order if supports[lane] >> plane & 1]
        packed.append(-(-len(active) // width))
        moved.append(sum(index != before[lane] for index, lane in enumerate(active)))
    count = sum(packed)
    assert count == lower_count(supports, width)
    original = costs(readouts, order, width, channels, k_width)
    saved = original["winograd_issues"] - count * fragments
    assert saved >= 0
    traffic = sum(moved)
    return dict(panels=count, issues=count * fragments, saved_issues=saved,
                moved_output_lanes=traffic, scatter_bytes=4 * traffic,
                index_bytes=2 * traffic, gather_payload_bytes=256 * fragments * traffic)


def common_layout_cost(readouts, order, width, channels, k_width):
    """Count RHS columns with changed panel slots under a common permutation."""
    fragments = -(-channels // k_width)
    moved = 0
    for group_index, pane in enumerate(panels(order, width)):
        support = bit_union(winograd_bits(readouts[lane]) for lane in pane)
        moved += sum(lane != group_index * width + index for index, lane in enumerate(pane)) * support.bit_count()
    return dict(gather_payload_bytes=256 * fragments * moved, moved_weight_columns=moved)


def readout_compaction(readouts, order, width, channels):
    values = Counter()
    for tile in readouts:
        values.update(role_groups(tile, order, width, channels, 256))
    for value, number in common_layout_cost(readouts[0], order, width, channels, 256).items():
        values[f"first_tile_common_{value}"] = number
    return dict(values)


def controls():
    checked = 0
    for rows, width, channels in product(
            (((1, 0), (2, 0), (4, 0), (0, 0)), ((4, 4), (1, 0), (6, 4), (1, 7)),
             ((1, 0), (4, 0), (0, 1), (2, 4))), (2, 3, 4), (128, 256, 384)):
        for order in (tuple(range(len(rows))), tuple(reversed(range(len(rows))))):
            shape = role_groups(rows, order, width, channels, 256)
            assert shape["moved_output_lanes"] <= sum(winograd_bits(row).bit_count() for row in rows)
            assert shape["gather_payload_bytes"] == 256 * -(-channels // 256) * shape["moved_output_lanes"]
            checked += 1
    return checked
