"""Inventory and normalization-state audit for the GRN storage oracle.

Actual spatial norms and GRN model computation are inherited. Stored state,
normalization ratios, sample shapes and conditional storage bytes are checked;
this is not an independent full-model replay or a memory schedule certificate.
"""

import math

import numpy as np

from array_evidence_audit import array_identity


def require(value, message):
    if not value:
        raise ValueError(message)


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
            and record["layer"] == layers[index % len(layers)]
            and record["input_index"] == index // len(layers),
            "GRN call sequence differs",
        )
        current = check_call(record, arrays)
        require(not keys.intersection(current), "duplicate GRN array key")
        keys.update(current)
    return keys
