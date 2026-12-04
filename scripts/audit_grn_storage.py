"""Inventory and normalization-state audit for the GRN storage oracle.

Actual spatial norms and GRN model computation are inherited. Stored state,
normalization ratios, sample shapes and conditional storage bytes are checked;
this is not an independent full-model replay or a memory schedule certificate.
"""

import math

import numpy as np

from array_evidence_audit import array_identity
from audit_integer_precision_family import decode_bits, family_states, sample_query
from audit_packet_source import check_source as check_packet_source


def require(value, message):
    if not value:
        raise ValueError(message)


def check_source(record, values):
    source = record.get("source_record")
    if source is None:
        require(
            not any(k.startswith("source_") for k in values), "unexpected source masks"
        )
        return
    batch, height, width, channels = record["shape"]
    rows = batch * height * width
    group = record.get("storage_group", 256)
    planes = (channels + group - 1) // group
    shape = (rows, planes)
    require(
        source["rows"] == rows
        and source["K"] == channels
        and source["group_size"] == group
        and source["groups"] == rows * planes
        and source["source_values"] == rows * channels,
        "source geometry differs",
    )
    data = {
        k.removeprefix("source_"): v
        for k, v in values.items()
        if k.startswith("source_")
    }
    if source.get("schema") == "shared-scale-packet-v1":
        check_packet_source(record, values, data)
        check_source_layout(
            record, source, rows, channels, group, record["storage_policy"]
        )
        return
    if "schema" in source:
        raise ValueError("unknown source schema")
    coarse, prune = (decode_bits(data[k], shape) for k in ("coarse", "prune"))
    require(not (coarse & prune).any(), "overlapping source actions")
    policy = record.get("storage_policy", "fine8")
    six = (
        decode_bits(data["coarse6"], shape)
        if "coarse6" in data
        else (
            coarse
            if policy.startswith(
                ("uniform6", "direct6", "budget6", "phase6", "periodic6")
            )
            else np.zeros(shape, bool)
        )
    )
    require(not (six & ~coarse).any(), "six-bit mask is not coarse")
    lengths = np.minimum(group, channels - group * np.arange(planes))
    masks = {"4": coarse & ~six, "6": six, "8": ~coarse}
    require(
        source["selected_width_groups"] == {k: int(v.sum()) for k, v in masks.items()}
        and source["selected_width_values"]
        == {k: int((v * lengths).sum()) for k, v in masks.items()}
        and source["coarse_groups"] == int(coarse.sum())
        and source["prune_groups"] == int(prune.sum())
        and source["coarse_logical_reduction_values"] == int((coarse * lengths).sum()),
        "source width counters differ",
    )
    states = family_states(source, data) if "budget_family" in data else None
    if states is not None:
        require(
            policy.startswith(source["family_mapping"] + "468-t")
            and int(policy.rsplit("t", 1)[1]) == source["family_tolerance_bits"],
            "family policy binding differs",
        )
    sample_query(source, values, data, states, policy_name=policy)
    check_source_layout(record, source, rows, channels, group, policy)


def check_source_layout(record, source, rows, channels, group, policy):
    planes = (channels + group - 1) // group
    groups = source["selected_width_groups"]
    counts = source["selected_width_values"]
    tags = (
        rows * planes
        if policy.startswith(
            ("linear468", "shift468", "budget", "hybrid", "packet468", "cell468")
        )
        else 0
    )
    offsets = 4 * (planes + 1) if tags else 0
    compact = (sum(int(k) * v for k, v in counts.items()) + 7) // 8
    padded = (
        sum(
            int(k) * v * source.get("precision_group_size", group)
            for k, v in groups.items()
        )
        + 7
    ) // 8
    scales = rows * planes * 4
    expected = {
        "compact_code_bytes": compact,
        "padded_code_bytes": padded,
        "scale_bytes": scales,
        "width_tag_bytes": tags,
        "plane_offset_bytes": offsets,
        "compact_total_bytes": compact + scales + tags + offsets,
        "padded_total_bytes": padded + scales + tags + offsets,
        "observer_summary_bytes_transient": source["summary_array_bytes"],
    }
    require(
        all(record["conditional_source_bytes"][k] == v for k, v in expected.items()),
        "mixed source byte ledger differs",
    )
    lossless = source["lossless_fine8_counts"]
    cells = rows * channels // 32
    for key, overhead, total in (
        ("signed_width_histogram", 1, "signed_width32_bytes"),
        ("delta_width_histogram", 2, "base_delta32_bytes"),
    ):
        histogram = lossless[key]
        require(
            len(histogram) == 9
            and all(isinstance(n, int) and n >= 0 for n in histogram)
            and sum(histogram) == cells
            and lossless[total]
            == sum(4 * b * n for b, n in enumerate(histogram))
            + overhead * cells
            + scales,
            "lossless source histogram ledger differs",
        )
    require(
        lossless["cells"] == cells
        and lossless["scale_bytes"] == scales
        and lossless["fine8_code_and_scale_bytes"] == rows * channels + scales,
        "lossless source geometry differs",
    )


def check_call(record, arrays):
    shape = record["shape"]
    require(len(shape) == 4 and min(shape) > 0, "invalid GRN source geometry")
    batch, height, width, channels = shape
    keys, identities = record["array_keys"], record["array_identities"]
    require(set(keys) == set(identities), "GRN array inventory differs")
    values = {}
    for name, key in keys.items():
        value = arrays[key]
        require(array_identity(value) == identities[name], "GRN array identity differs")
        require(np.isfinite(value).all(), "nonfinite GRN state")
        values[name] = value
    for name in ("original_g", "changed_g", "selected_n"):
        value = values[name]
        require(
            value.dtype == np.float32
            and value.shape == (batch, 1, 1, channels)
            and (value >= 0).all(),
            "invalid GRN channel state",
        )
    original = not record["mode"].endswith("recomputed")
    require(
        record["used_original_statistics"] == original, "wrong GRN statistic source"
    )
    g = values["original_g" if original else "changed_g"]
    expected_n = g.astype(np.float64) / (
        g.astype(np.float64).mean(-1, keepdims=True) + record["eps"]
    )
    # This tolerates ordinary reduction-order differences, not arbitrary state
    # changes. The individual norm calculations still inherit model execution.
    require(
        np.allclose(
            values["selected_n"],
            expected_n,
            rtol=16 * np.finfo(np.float32).eps,
            atol=np.finfo(np.float32).tiny,
        ),
        "GRN normalization ratio differs",
    )
    if "sample_indices" in values:
        indices = values["sample_indices"]
        rows = batch * height * width
        require(
            indices.dtype == np.int64
            and np.array_equal(
                indices, np.linspace(0, rows - 1, min(4, rows), dtype=np.int64)
            ),
            "GRN sample indices differ",
        )
        for name in ("source", "stored", "result", "reference"):
            value = values["sample_" + name]
            require(
                value.dtype == np.float32 and value.shape == (len(indices), channels),
                "GRN sample shape differs",
            )
    rows = batch * height * width
    group = record.get("storage_group", 256)
    require(group in (128, 256), "invalid GRN storage group")
    if record["mode"].startswith("bf16-"):
        packed = record["lossless_bf16_exponent32"]
        count = rows * channels
        require(
            packed["group"] == 32
            and packed["groups"] == count // 32
            and channels % 32 == 0
            and 0 <= packed["tails"] <= count
            and packed["encoded_bytes"]
            == 3 * count // 2 + 6 * (count // 32) + 4 + packed["tails"],
            "BF16 lossless byte ledger differs",
        )
        if "sample_stored" in values:
            require(
                not (values["sample_stored"].view(np.uint32) & 65535).any(),
                "stored BF16 sample contains extra fraction bits",
            )
    require(
        record["original_fp32_bytes"] == rows * channels * 4
        and record["hypothetical_compact_int8_scale_bytes"]
        == rows * (channels + 4 * ((channels + group - 1) // group))
        and record["hypothetical_padded_int8_scale_bytes"]
        == rows * ((channels + group - 1) // group) * (group + 4)
        and record["original_norm_state_bytes"] == batch * channels * 4,
        "GRN conditional byte count differs",
    )
    for name in ("grn_local_error_squared", "grn_reference_squared_norm"):
        require(
            math.isfinite(record[name]) and record[name] >= 0,
            "invalid inherited GRN diagnostic",
        )
    if "storage_policy" in record:
        check_source(record, values)
    return set(keys.values())


def audit_case(case, arrays, evidence):
    records = case.get("grn_calls", [])
    active = evidence["settings"].get("grn_storage", "none")
    enabled = active != "none" and case["case"] not in ("original", "weights8")
    layers = evidence.get("eligible_grns", [])
    images = len(evidence["dataset"]["manifest"])
    require(
        len(records) == images * len(layers) if enabled else not records,
        "GRN call inventory differs",
    )
    keys = set()
    for index, record in enumerate(records):
        require(
            record.get("storage_group", 256)
            == evidence["settings"].get("grn_storage_group", 256),
            "GRN storage group differs from campaign settings",
        )
        require(
            record["mode"] == active
            and record.get("storage_policy", "fine8")
            == evidence["settings"].get("grn_storage_policy", "fine8")
            and record["layer"] == layers[index % len(layers)]
            and record["input_index"] == index // len(layers),
            "GRN call sequence differs",
        )
        current = check_call(record, arrays)
        require(not keys.intersection(current), "duplicate GRN array key")
        keys.update(current)
    return keys
