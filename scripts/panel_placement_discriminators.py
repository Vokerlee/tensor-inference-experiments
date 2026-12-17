"""Static fan-out packing witnesses and serialized compaction costs."""

from itertools import product

from receiver_panel_support import costs, demand, layout


def placement_witness():
    lanes, width, channels, k_width = 256, 128, 128, 128
    signs = (True,) * 4
    first = tuple(demand(signs, 5 if i in (0, 128) else 0) for i in range(lanes))
    second = tuple(demand(signs, 5 if i in (0, 1) else 0) for i in range(lanes))
    route = tuple(range(lanes))
    scattered = costs(first, route, width, channels, k_width)
    packed = costs(second, route, width, channels, k_width)
    reorder = costs(first, layout((first,)), width, channels, k_width)
    assert scattered["winograd_planes"] == 32 and packed["winograd_planes"] == 28
    assert scattered["im2col_vectors"] == 8 and packed["im2col_vectors"] == 6
    assert reorder == packed
    return dict(lanes=lanes, width=width, native_sibling_lanes=2,
                scattered=scattered, packed=packed, reorder=reorder)


def serial_tradeoff(records):
    """Charge moved RHS words on one declared, non-overlapped gather path."""
    result = []
    for row in records:
        fragments = -(-row["channels"] // 256)
        cases = []
        for config in row["cases"]:
            baseline = config["layouts"]["native"]["winograd_issues"]
            graph = config["layouts"]["graph"]["winograd_issues"]
            compact = config["compaction"]["native"]
            assert baseline - compact["issues"] == compact["saved_issues"]
            latency = []
            for issue_ticks, bandwidth in product((1, 4), (512, 4096)):
                metadata = compact["index_bytes"]
                weights = compact["gather_payload_bytes"]
                returns = compact["scatter_bytes"]
                model = issue_ticks * compact["issues"] + -(-(metadata + weights + returns) // bandwidth)
                latency.append(dict(issue_ticks=issue_ticks, gather_bytes_per_tick=bandwidth,
                                    native=issue_ticks * baseline, graph=issue_ticks * graph,
                                    compact_serial=model,
                                    compact_free_gather=issue_ticks * compact["issues"]))
            cases.append(dict(mode=config["mode"], nonlinearity=config["nonlinearity"],
                              fragments=fragments, trials=latency))
        result.append(dict(operator=row["operator"], region=row["region"], cases=cases))
    return dict(witness=placement_witness(), results=result)
