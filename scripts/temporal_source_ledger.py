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
    codec = settings.get("source_codec", "bf16")
    placement = settings.get("source_placement", "window")
    header = settings.get("source_header_format", "bf16")
    shared = settings.get("share_source_ranges", False)
    expected = {"receiver_raw_groups_quantized": requested if codec == "bf16" else 0}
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
        cell_width = gcd(settings.get("producer_maximum_group", 32), channels)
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
    else:
        raise ValueError("unsupported source placement")
    return expected


def audit_case(report, case, capture):
    settings = report["settings"]
    paired_bits = 8 if settings.get("headroom_minimum") is not None else int(case["case"].split("-")[0][1:])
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
                    or (not settings["force_direct"] and fast != all_groups - counts["8-direct"])):
                raise ValueError("dynamic precision/path coverage changed")
        ledgers.append({"layer": row["layer"], "output_frames": time,
                        "input_channels": channels, "output_height": height, "output_width": width,
                        "raw_padded_source_bytes": 2 * batch * channels * (time + 2) * (height + 2) * (width + 2),
                        "source_byte_scope": ("one padded native-call source" if settings.get("source_placement") == "producer"
                                              else "sum of lowered batches before N reuse"),
                        **expected})
    return ledgers
