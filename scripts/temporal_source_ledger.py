"""Independent geometry-derived source/counter contracts for video evidence."""

from math import ceil, gcd


def expected_counts(original, settings):
    batch, channels, _, _, _ = original["input_shape"]
    _, outputs, time, height, width = original["output_shape"]
    groups = batch * height * width * ceil(9 * channels / 256)
    frames = 4 * (time // 2) + 3 * (time % 2)
    minimum = settings.get("headroom_minimum")
    candidates = 9 - minimum if minimum is not None else 1
    requested = groups * (4 * (time // 2) * candidates + 3 * (time % 2))
    header_source = settings.get("header_source_spread")
    if header_source is not None:
        if header_source not in (0, 1, 2):
            raise ValueError("supported header-source spread required")
        requested = groups * (4 * (time // 2) * ceil(outputs / 128) + 3 * (time % 2))
    codec = settings.get("source_codec", "bf16")
    placement = settings.get("source_placement", "window")
    header = settings.get("source_header_format", "bf16")
    shared = settings.get("share_source_ranges", False)
    receiver = settings.get("source_receiver_backend", "torch")
    if receiver not in ("torch", "engine") or (receiver == "engine" and (
            codec != "continuation9" or placement != "producer" or header_source is not None)):
        raise ValueError("native receiving requires ordinary producer continuation grids")
    expected = {"receiver_raw_groups_quantized": requested if codec == "bf16" else 0}
    if header_source is not None or settings.get("temporal_algorithm") in ("two-tap", "hybrid"):
        expected["source_header_plan_groups" if header_source is not None else "source_plan_row_k_groups"] = groups * (time // 2)
    if codec == "bf16":
        observed = frames * groups if shared else requested
        expected.update(activation_groups_observed=observed, source_values_max_observed=observed * 256)
    elif placement == "window":
        observed = frames * groups * 8
        side = 32 if codec == "continuation9" else 0
        header_bytes = 12 if header == "class12" else 16
        expected.update(activation_groups_observed=observed, source_cell_groups_observed=observed,
                        source_values_max_observed=frames * groups * 256,
                        source_payload_bytes=frames * groups * (256 + side + header_bytes),
                        source_bf16_bytes_equivalent=frames * groups * 512,
                        receiver_groups_from_headers=requested, receiver_values_recoded=requested * 256)
    elif placement == "producer":
        if header != "class12" or settings.get("k_order") != "tap-major" or channels % 16:
            raise ValueError("producer ledger requires complete tap-major class12 cells")
        source_values = batch * channels * (time + 2) * (height + 2) * (width + 2)
        maximum_group = settings.get("producer_maximum_group", 32)
        if maximum_group not in (16, 32, 64, 128, 256):
            raise ValueError("supported producer channel group required")
        cell_width = gcd(maximum_group, channels)
        cells = source_values // cell_width
        side = source_values // 8 if codec == "continuation9" else 0
        header_bytes = 3 * ceil(cells / 2)
        payload = source_values + side + header_bytes
        expected.update(activation_groups_observed=cells, source_cell_groups_observed=cells,
                        source_values_max_observed=source_values, producer_source_values=source_values,
                        producer_observed_cells=cells, producer_cell_channels=cell_width,
                        producer_code_bytes=source_values, producer_continuation_bytes=side,
                        producer_header_bytes=header_bytes, producer_payload_bytes=payload,
                        producer_bf16_bytes_equivalent=2 * source_values,
                        source_payload_bytes=payload, source_bf16_bytes_equivalent=2 * source_values,
                        receiver_groups_from_headers=requested, receiver_values_recoded=requested * 256,
                        receiver_source_cells_requested=frames * batch * height * width * 9 * channels // cell_width)
        if receiver == "engine":
            expected["receiver_cell_index_bytes_materialized"] = frames * groups * (256 // cell_width) * 8
    else:
        raise ValueError("unsupported source placement")
    return expected


def audit_case(report, case, capture):
    settings = report["settings"]
    header_source = settings.get("header_source_spread")
    paired_bits = (8 if settings.get("headroom_minimum") is not None or header_source is not None
                   else int(case["case"].split("-")[0][1:]))
    if header_source is not None and (settings.get("source_placement") != "producer"
            or settings.get("source_codec") not in ("cells8", "continuation9")):
        raise ValueError("header-only plans require an encoded producer source")
    if (settings.get("source_codec", "bf16") not in ("bf16", "cells8", "continuation9")
            or settings.get("source_header_format", "bf16") not in ("bf16", "class12")
            or not settings["zero_aware"]):
        raise ValueError("supported source representation and zero-aware products required")
    originals = [row for row in capture["calls"] if row["temporal_candidate"]]
    if len(case["calls"]) != len(originals):
        raise ValueError("full native call scope required")
    ledgers = []
    for row, original in zip(case["calls"], originals):
        if any(row[key] != original[key] for key in ("layer", "input_shape", "cache_shape", "output_shape")):
            raise ValueError("native graph geometry changed")
        if (row["K"] != 256 or row["N"] != 128 or row["reference_zero_products_not_elided"]
                or row["activation_bits"] != paired_bits
                or row["force_direct"] != settings["force_direct"]
                or row.get("k_order", "channel-major") != settings.get("k_order", "channel-major")
                or row.get("source_codec", "bf16") != settings.get("source_codec", "bf16")
                or (settings.get("source_placement") == "producer"
                    and (row.get("producer_encoder_backend", "torch") != settings.get("source_encoder_backend", "torch")
                         or row.get("producer_receiver_backend", "torch") != settings.get("source_receiver_backend", "torch")))
                or row.get("temporal_algorithm", "full-f2") != settings.get("temporal_algorithm", "full-f2")
                or row.get("source_header_format", "bf16") != settings.get("source_header_format", "bf16")
                or row.get("source_encoding_placement", "window") != settings.get("source_placement", "window")):
            raise ValueError("source interface or placement differs from policy")
        expected = expected_counts(original, settings)
        modern = "source_placement" in settings
        for key, value in expected.items():
            if (modern or key in row) and row.get(key) != value:
                raise ValueError(f"source ledger mismatch: {key}")
        batch, channels, _, _, _ = original["input_shape"]
        _, outputs, time, height, width = original["output_shape"]
        groups = batch * height * width * ceil(9 * channels / 256) * ceil(outputs / 128)
        all_groups = ceil(time / 2) * groups
        fast, direct = row["fast_rows_k_n_groups"], row["direct_rows_k_n_groups"]
        if (fast + direct != all_groups or not 0 <= fast <= time // 2 * groups
                or not 0 <= row["integer_partial_vectors"] <= 3 * time * groups
                or (settings["force_direct"] and fast)):
            raise ValueError("physical product/path counts changed")
        if settings.get("headroom_minimum") is not None:
            counts = row["selected_precision_row_k_n_groups"]
            if (sum(counts.values()) != all_groups or min(counts.values()) < 0
                    or (time == 1 and counts["8-direct"] != all_groups)
                    or (settings.get("temporal_algorithm") != "hybrid" and not settings["force_direct"]
                        and fast != all_groups - counts["8-direct"])):
                raise ValueError("dynamic precision/path coverage changed")
            if settings.get("temporal_algorithm") == "hybrid":
                algorithms = row["algorithm_row_k_n_groups"]
                if (set(algorithms) != {"four", "five", "direct"} or min(algorithms.values()) < 0
                        or sum(algorithms.values()) != all_groups
                        or fast != algorithms["four"] + algorithms["five"]
                        or direct != algorithms["direct"]
                        or (not settings["force_direct"] and algorithms["four"] != all_groups - counts["8-direct"])
                        or (settings["force_direct"] and algorithms["direct"] != all_groups)
                        or not row["direct_equal_code_reuse"]
                        or not 0 <= row["direct_reuse_partial_vectors"] <= 3 * time * groups):
                    raise ValueError("hybrid precision/algorithm coverage changed")
        if header_source is not None:
            counts = row["selected_precision_row_k_n_groups"]
            if (row["header_source_spread"] != header_source
                    or set(counts) != {"8-direct", "header7-fast"}
                    or sum(counts.values()) != all_groups or min(counts.values()) < 0
                    or (time == 1 and counts["8-direct"] != all_groups)
                    or (not settings["force_direct"] and fast != counts["header7-fast"])):
                raise ValueError("header source precision/path coverage changed")
        if settings.get("temporal_algorithm") == "two-tap":
            if (row["temporal_algorithm"] != "two-tap" or not row["direct_equal_code_reuse"]
                    or not row["integer_partial_vectors"] <= row["direct_reuse_partial_vectors"] <= 3 * time * groups
                    or (settings["force_direct"] and row["integer_partial_vectors"] != row["direct_reuse_partial_vectors"])):
                raise ValueError("five-product direct reuse contract changed")
            if "five_setup_budget_vectors" in settings:
                budget = settings["five_setup_budget_vectors"]
                planes = row["selected_shared_weight_planes"]
                rejected = row["setup_rejected_k_n_groups"]
                potential = row["candidate_saved_vectors_before_setup"]
                saved = row["direct_reuse_partial_vectors"] - row["integer_partial_vectors"]
                tiles = (time // 2 * ceil(batch * height * width / settings["tile_batch"])
                         * ceil(9 * channels / 256) * ceil(outputs / 128))
                if (row["five_setup_budget_vectors"] != budget or min(budget, planes, rejected, potential) < 0
                        or planes + rejected > tiles or fast > planes * settings["tile_batch"]
                        or (settings["force_direct"] and (planes or rejected or saved))
                        or (not settings["force_direct"] and (
                            saved > potential or potential - saved > budget * rejected
                            or (planes and saved <= budget * planes) or (not planes and saved)))):
                    raise ValueError("five-product setup saving/selection contract changed")
        ledgers.append({"layer": row["layer"], "output_frames": time,
                        "input_channels": channels, "output_height": height, "output_width": width,
                        "raw_padded_source_bytes": 2 * batch * channels * (time + 2) * (height + 2) * (width + 2),
                        "source_byte_scope": ("one padded native-call source" if settings.get("source_placement") == "producer"
                                              else "sum of lowered batches before N reuse"),
                        **expected})
    return ledgers
