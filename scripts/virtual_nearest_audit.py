"""Independent address-set audit and expanded-shadow schedule validation.

No virtual enumerator is imported. A shadow expands only source ownership and
the corresponding argument budget; it is an audit device, never physical SRAM.
All actual reservations must first fit the original2MiB arena.
"""

from copy import deepcopy

from audit_joint_raw_winograd import axis
from supported_winograd_audit import audit_row as supported_audit, layout


def footprint(pixels, tile):
    assert pixels % 2 == 0 and 1 <= tile <= pixels // 2
    counts = []
    for window in range(0, pixels // 2, tile):
        used = set()
        for output in range(2 * window, min(2 * (window + tile), pixels)):
            for tap in (-1, 0, 1):
                index = output + tap
                if 0 <= index < pixels:
                    used.add(index >> 1)
        counts.append(len(used))
    return len(counts), max(counts), sum(counts)


def audit_row(profile, row):
    assert profile["source_projection"] == "nearest2-virtual"
    assert profile["active_planes"] == [
        i != 2 and j != 2 for i in range(4) for j in range(4)
    ]
    assert profile["elide_inactive_frontend"] is True
    assert profile["argument_budget"] == profile["result_budget"] == 2 * 1024**2
    s, p = profile["shape"], profile["policy"]
    h, w, c = (s[k] for k in ("height", "width", "channels"))
    ty, tx = row["tile_windows"]
    y, x = footprint(h, ty), footprint(w, tx)
    fy, fx = axis(h, ty), axis(w, tx)
    pixels, expanded_pixels = y[1] * x[1], fy[1] * fx[1]
    assert row["source_pixels"] == pixels
    assert row["cohorts"] == y[0] * x[0]
    assert row["virtual_source_control_bytes"] == 64
    assert row["arguments"]["frontend_control"]["bytes"] == 4096
    producer = profile["mode"].startswith("producer-")
    resident = c if p["source"] == "retained" else min(c, 256)
    total = y[2] * x[2] * row["source_passes"]
    full_total = fy[2] * fx[2] * row["source_passes"]
    shadow = deepcopy(row)
    expanded_profile = deepcopy(profile)
    fixed = {
        name: allocation["bytes"]
        for name, allocation in row["arguments"].items()
        if name
        not in ("cached_weight_codes", "cached_weight_steps", "weight_slot_directory")
    }
    slots = row["cache_slots"]
    assert slots >= 1
    code = row["arguments"]["cached_weight_codes"]["bytes"] // slots
    actual_layout, actual_size = layout(fixed, code, slots)
    assert actual_layout == row["arguments"]
    assert actual_size == row["argument_reserved_bytes"]
    shadow["source_pixels"] = expanded_pixels
    if producer:
        stored = ((c + 127) // 128 * 128) if profile["padded_source"] else c
        resident_stored = (
            (resident + 127) // 128 * 128 if profile["padded_source"] else resident
        )
        expected = dict(
            general_source_code_bytes=total * stored,
            general_source_header_bytes=2 * total * ((c + 127) // 128),
        )
        expected["general_source_bytes"] = sum(expected.values())
        whole_raw = h * w * c // 2
        whole_encoded = h * w // 4 * (stored + 2 * ((c + 127) // 128))
        expected.update(
            source_bf16_whole_layer_payload_bytes=whole_raw,
            source_encoded_whole_layer_payload_bytes=whole_encoded,
            upstream_producer_quantized_values=h * w * c // 4,
            upstream_producer_scale_cells=h * w // 4 * ((c + 127) // 128),
            fused_arrival_source_write_bytes=whole_encoded,
            prepass_original_source_write_bytes=whole_raw,
            prepass_quantizer_source_read_bytes=whole_raw,
            prepass_encoded_source_write_bytes=whole_encoded,
            fused_arrival_general_source_io_bytes=whole_encoded
            + expected["general_source_bytes"],
            prepass_general_source_io_bytes=2 * whole_raw
            + whole_encoded
            + expected["general_source_bytes"],
            encoded_source_payload_fits_64mib=whole_encoded <= 64 * 1024**2,
            bf16_source_payload_fits_64mib=whole_raw <= 64 * 1024**2,
        )
        for key, value in expected.items():
            assert row[key] == value, key
        for key in (
            "source_bf16_whole_layer_payload_bytes",
            "source_encoded_whole_layer_payload_bytes",
            "upstream_producer_quantized_values",
            "upstream_producer_scale_cells",
            "fused_arrival_source_write_bytes",
            "prepass_original_source_write_bytes",
            "prepass_quantizer_source_read_bytes",
            "prepass_encoded_source_write_bytes",
        ):
            shadow[key] *= 4
        shadow.update(
            general_source_code_bytes=full_total * stored,
            general_source_header_bytes=2 * full_total * ((c + 127) // 128),
        )
        shadow["general_source_bytes"] = (
            shadow["general_source_code_bytes"] + shadow["general_source_header_bytes"]
        )
        shadow["fused_arrival_general_source_io_bytes"] = (
            4 * whole_encoded + shadow["general_source_bytes"]
        )
        shadow["prepass_general_source_io_bytes"] = (
            8 * whole_raw + 4 * whole_encoded + shadow["general_source_bytes"]
        )
        shadow["encoded_source_payload_fits_64mib"] = 4 * whole_encoded <= 64 * 1024**2
        shadow["bf16_source_payload_fits_64mib"] = 4 * whole_raw <= 64 * 1024**2
        assert fixed["producer_source_codes"] == pixels * resident_stored
        assert fixed["producer_source_exponents"] == 2 * pixels * (
            (resident + 127) // 128
        )
        fixed["producer_source_codes"] = expanded_pixels * resident_stored
        fixed["producer_source_exponents"] = (
            2 * expanded_pixels * ((resident + 127) // 128)
        )
    else:
        assert row["general_source_bytes"] == 2 * total * c
        shadow["general_source_bytes"] = 2 * full_total * c
        assert fixed["raw_bf16_source"] == 2 * pixels * resident
        fixed["raw_bf16_source"] = 2 * expanded_pixels * resident
    shadow["arguments"], shadow["argument_reserved_bytes"] = layout(fixed, code, slots)
    delta = shadow["argument_reserved_bytes"] - row["argument_reserved_bytes"]
    assert delta >= 0 and row["argument_reserved_bytes"] <= profile["argument_budget"]
    expanded_profile["argument_budget"] += delta
    return supported_audit(expanded_profile, shadow)
