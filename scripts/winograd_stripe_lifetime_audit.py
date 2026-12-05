"""Independent arena, version, coverage and semantic dependency checks.

No producer/schedule module is imported. This is serialized lifetime checking,
not an independent implementation of a bank, timing or numerical matrix model.
"""

from collections import Counter


def audit(g, record):
    m = 4 * g["region_rows"] * g["region_columns"]
    pixels = (4 * g["region_rows"] + 2) * (4 * g["region_columns"] + 2)
    groups, panels = (g["channels"] + 255) // 256, (g["outputs"] + 127) // 128
    retained, early = (
        g["schedule"] == "retained-late",
        g["schedule"] == "stripe-scatter",
    )
    local_c = (
        ((g["channels"] if retained else min(g["channels"], 256)) + 127) // 128 * 128
    )
    expected_argument = dict(
        source=pixels * local_c,
        headers=pixels * (local_c // 128) * 2,
        ranges=m * (groups if retained else 1) * 2,
        normalization_exponents=m * 2,
        first_stage=4 * m * 256 * g["transform_bytes"],
        coordinate=m * 256 * g["transform_bytes"],
        weights=32768,
        weight_steps=512,
        codec_rows=1024,
        argument_scratch=g["argument_scratch"],
    )
    p = m * 128 * 4
    expected_result = dict(current_column=4 * p, digit_retirement=2 * p)
    if early:
        expected_result.update(spatial=4 * p, vertical_scratch=2 * p)
    else:
        expected_result["vertical"] = 8 * p
    expected_result["result_scratch"] = g["result_scratch"]
    for domain, expected in (
        ("argument", expected_argument),
        ("result", expected_result),
    ):
        assert set(record[domain]) == set(expected)
        intervals = []
        for name, size in expected.items():
            slot = record[domain][name]
            assert (
                slot["bytes"] == size
                and slot["offset"] >= 0
                and slot["offset"] % 64 == 0
            )
            intervals.append((slot["offset"], slot["offset"] + size))
        intervals.sort()
        assert all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:]))
        peak = (max(b for _, b in intervals) + 63) // 64 * 64
        assert record[domain + "_reserved_bytes"] == peak
    feasible = (
        record["argument_reserved_bytes"] <= g["argument_budget"]
        and record["result_reserved_bytes"] <= g["result_budget"]
    )
    assert record["feasible"] == feasible
    assert (
        record["windows"],
        record["source_pixels"],
        record["groups"],
        record["panels"],
    ) == (m, pixels, groups, panels)
    if not feasible:
        assert not record["trace"] and not record["counters"]
        return dict(feasible=False)
    coordinates = [
        (n, k, j, i)
        for n in range(panels)
        for k, j in (
            [(k, j) for k in range(groups) for j in range(4)]
            if early
            else [(k, j) for j in range(4) for k in range(groups)]
        )
        for i in range(4)
    ]
    versions = {"general_source": 0, "general_weights": 0}
    source = ranges = first_stage = weights = coefficient = product = column = (
        temporary
    ) = None
    completed_products, outputs = [], []
    loads, stages, inverse, receivers = set(), set(), set(), set()
    counters = Counter()
    for event in record["trace"]:
        kind, tag = event["kind"], tuple(event["tag"])
        for name, version in event["reads"]:
            assert versions.get(name) == version
        for name, version in event["writes"]:
            assert name in record["argument"] or name in record["result"]
            assert version == versions.get(name, 0) + 1
            versions[name] = version
        n, k, j = (tag + (-1, -1))[:3]
        actions = {}
        if kind == "load-source":
            assert tag not in loads and (
                tag == (-1, -1, -1)
                if retained
                else 0 <= n < panels
                and 0 <= k < groups
                and (j == 0 if early else 0 <= j < 4)
            )
            loads.add(tag)
            source = tag
            c = g["channels"] if retained else min(256, g["channels"] - k * 256)
            c = (c + 127) // 128 * 128
            actions = dict(
                logical_general_source_bytes=pixels * (c + c // 128 * 2),
                source_load_events=1,
            )
        elif kind == "range-ready":
            assert source == tag
            ranges = tag
            actions = dict(common_window_range_groups=m * (groups if retained else 1))
        elif kind == "first-stage":
            assert source == ranges and (
                source == (-1, -1, -1) if retained else source[:2] == tag[:2]
            )
            assert tag not in stages
            stages.add(tag)
            first_stage = tag
            live = min(256, g["channels"] - k * 256)
            actions = dict(
                input_transform_scalar_additions=4 * m * live,
                source_transform_value_reads=8 * m * live,
            )
        elif kind == "load-weights":
            assert tag[:3] == first_stage
            weights = tag
            actions = dict(logical_general_weight_bytes=33280, weight_contexts=1)
        elif kind == "coordinate-ready":
            assert tag[:3] == first_stage and source == ranges
            coefficient = tag
            actions = dict(
                input_transform_scalar_additions=m * min(256, g["channels"] - k * 256)
            )
        elif kind == "coordinate-product":
            assert tag == weights == coefficient == coordinates[len(completed_products)]
            completed_products.append(tag)
            product = tag
            actions = dict(post_digit_coordinate_vectors=m)
        elif kind == "receive":
            assert product == tag and tag not in receivers
            receivers.add(tag)
            column = tag
            actions = dict(
                fp32_inverse_accum_vector_additions=m if not early and k else 0
            )
        elif kind == "inverse-vertical":
            assert early and column == (*tag, 3)
            temporary = tag
            actions = dict(fp32_inverse_accum_vector_additions=4 * m)
        elif kind == "scatter":
            assert early and temporary == tag and tag not in inverse
            inverse.add(tag)
            h = (2, 4, 4, 2)[j] - (2 if k == 0 and j in (0, 1) else 0)
            actions = dict(fp32_inverse_accum_vector_additions=h * m)
        elif kind == "inverse-column":
            assert (
                not early
                and k == groups - 1
                and column == (*tag, 3)
                and tag not in inverse
            )
            inverse.add(tag)
            actions = dict(fp32_inverse_accum_vector_additions=4 * m)
        elif kind == "output":
            assert tag == (len(outputs),)
            expected = {
                (n, k, j)
                for k in (range(groups) if early else (groups - 1,))
                for j in range(4)
            }
            assert expected.issubset(inverse)
            outputs.append(n)
            actions = dict(
                fp32_inverse_accum_vector_additions=0 if early else 8 * m,
                final_physical_scalar_lanes=4 * m * 128,
                final_valid_scalar_values=4 * m * min(128, g["outputs"] - n * 128),
            )
        else:
            raise AssertionError("unknown lifetime event")
        interfaces = {
            "load-source": (("general_source",), ("source", "headers")),
            "range-ready": (("source", "headers"), ("ranges",)),
            "first-stage": (("source", "ranges"), ("first_stage",)),
            "load-weights": (("general_weights",), ("weights", "weight_steps")),
            "coordinate-ready": (
                ("first_stage", "ranges"),
                ("coordinate", "normalization_exponents", "codec_rows"),
            ),
            "coordinate-product": (
                (
                    "coordinate",
                    "normalization_exponents",
                    "codec_rows",
                    "weights",
                    "weight_steps",
                ),
                ("digit_retirement",),
            ),
            "receive": (
                ("digit_retirement",)
                + (("current_column",) if tag[-1] or (not early and k) else ()),
                ("current_column",),
            ),
            "inverse-vertical": (("current_column",), ("vertical_scratch",)),
            "scatter": (
                ("vertical_scratch",) + (("spatial",) if k or j else ()),
                ("spatial",),
            ),
            "inverse-column": (
                ("current_column",) + (("vertical",) if j else ()),
                ("vertical",),
            ),
            "output": (("spatial" if early else "vertical",), ()),
        }
        read_names, write_names = interfaces[kind]
        assert tuple(name for name, _ in event["reads"]) == read_names
        assert tuple(name for name, _ in event["writes"]) == write_names
        assert event["actions"] == actions
        counters.update(actions)
    assert completed_products == coordinates and receivers == set(coordinates)
    assert len(stages) == panels * groups * 4 and len(outputs) == panels
    assert len(loads) == (1 if retained else panels * groups * (1 if early else 4))
    assert counters["weight_contexts"] == 16 * groups * panels
    assert dict(counters) == record["counters"]
    return dict(feasible=True, events_checked=len(record["trace"]), **dict(counters))
