"""Independent integer-state/choice checks, with raw-source sample verification.

No producer, Torch or model library is imported. Full masks and decisions are
reconstructed from recorded summaries. Actual fine codes/statistics on rows
outside the saved raw samples remain inherited from model execution.
"""

import re

import numpy as np


def require(value, message):
    if not value:
        raise ValueError(message)


def decode_bits(value, shape):
    count = int(np.prod(shape))
    require(
        value.dtype == np.uint8 and value.ndim == 1 and len(value) == (count + 7) // 8,
        "source selection mask geometry differs",
    )
    bits = np.unpackbits(value, bitorder="little")
    require(not bits[count:].any(), "source selection padding differs")
    return bits[:count].reshape(shape).astype(bool)


def family_states(record, data):
    mapping = record["family_mapping"]
    require(mapping in ("linear", "shift"), "unknown source family")
    group = record["group_size"]
    rows, k = record["rows"], record["K"]
    shape = (rows, (k + group - 1) // group)
    fields = (20, 20, 22, 8) if mapping == "linear" else (16, 12, 22, 7)
    a, b, n, size = fields
    payload = data["budget_family"]
    require(
        payload.dtype == np.uint8 and payload.shape == (*shape, size),
        "family state shape differs",
    )
    word = np.sum(
        payload.astype(np.uint64) << (8 * np.arange(size, dtype=np.uint64)),
        axis=-1,
        dtype=np.uint64,
    )
    require(not (word >> (a + b + n)).any(), "family state padding differs")
    upper4, upper6 = word & ((1 << a) - 1), (word >> a) & ((1 << b) - 1)
    norm = (word >> (a + b)) & ((1 << n) - 1)
    require(
        (norm <= group * 127**2).all()
        and not ((norm == 0) & ((upper4 != 0) | (upper6 != 0))).any(),
        "family state norm domain differs",
    )
    if mapping == "shift":
        require(
            (upper4 <= group * 225).all() and (upper6 <= group * 9).all(),
            "shift residual domain differs",
        )
    exponent = record["family_tolerance_bits"]
    require(
        isinstance(exponent, int) and 2 <= exponent <= 8, "family tolerance differs"
    )
    expected = np.full(shape, 8, dtype=np.uint8)
    for bits, upper in ((6, upper6), (4, upper4)):
        limit = ((1 << (bits - 1)) - 1) if mapping == "linear" else 1
        budget = norm * limit**2
        budget -= (budget + 8191) // 8192
        expected[(upper << (2 * exponent)) <= budget] = bits
    coarse, six, prune = (
        decode_bits(data[key], shape) for key in ("coarse", "coarse6", "prune")
    )
    require(
        np.array_equal(coarse, expected < 8)
        and np.array_equal(six, expected == 6)
        and not prune.any(),
        "family selected widths differ from integer decision",
    )
    require(
        record["coarse4_groups"] == int((expected == 4).sum())
        and record["coarse6_groups"] == int(six.sum())
        and record["coarse6_logical_reduction_values"]
        == int((six * np.minimum(group, k - group * np.arange(shape[1]))).sum())
        and record["summary_array_bytes"] == payload.nbytes,
        "family counters differ",
    )
    return upper4, upper6, norm


def sample_query(record, values, source_data, states=None, *, policy_name="fine8"):
    if "sample_source" not in values:
        return
    source = values["sample_source"]
    group = record["group_size"]
    indices = values["sample_indices"]
    padded = np.pad(source, ((0, 0), (0, (-source.shape[-1]) % group))).reshape(
        len(source), -1, group
    )
    maximum = np.max(np.abs(padded), axis=-1)

    def step(limit):
        exact = np.where(maximum > 0, maximum.astype(np.float64) / limit, 1)
        rounded = exact.astype(np.float32)
        return np.where(
            rounded.astype(np.float64) < exact,
            np.nextafter(rounded, np.float32(np.inf)),
            rounded,
        )

    fine_step = step(127)
    fine = np.rint(padded / fine_step[..., None]).astype(np.int16)
    shape = (record["rows"], fine.shape[1])
    coarse = decode_bits(source_data["coarse"], shape)[indices]
    prune = decode_bits(source_data["prune"], shape)[indices]
    six = (
        decode_bits(source_data["coarse6"], shape)[indices]
        if "coarse6" in source_data
        else (coarse if record["selected_width_groups"]["6"] else np.zeros_like(coarse))
    )
    stored = fine.astype(np.float32) * fine_step[..., None]
    mapping = record.get("family_mapping", "linear")
    energies = []
    for bits in (4, 6):
        limit = (1 << (bits - 1)) - 1
        if mapping == "shift":
            codes = np.clip(
                np.rint(fine.astype(np.float64) / (1 << (8 - bits))),
                -(1 << (bits - 1)),
                limit,
            ).astype(np.int16)
            scale = np.ldexp(fine_step, 8 - bits)
            residual = codes.astype(np.int32) * (1 << (8 - bits)) - fine
            upper = np.square(residual).sum(-1, dtype=np.uint64)
        else:
            codes = np.rint(fine.astype(np.float64) * limit / 127).astype(np.int16)
            scale = step(limit)
            residual = codes.astype(np.int32) * 127 - fine * limit
            squared = np.square(residual).sum(-1, dtype=np.uint64)
            absolute = np.abs(residual).sum(-1, dtype=np.uint64)
            shift = 10 if bits == 4 else 8
            upper = squared + (absolute + (1 << shift) - 1) // (1 << shift) + 1
            upper = np.where(np.square(fine.astype(np.int32)).sum(-1) > 0, upper, 0)
        energies.append(upper)
        if policy_name in ("direct4", "direct6"):
            codes = np.rint(padded / scale[..., None]).astype(np.int16)
        chosen = six if bits == 6 else coarse & ~six
        stored = np.where(
            chosen[..., None], codes.astype(np.float32) * scale[..., None], stored
        )
    match = re.search(r"prune([0-7])", policy_name)
    if prune.any():
        require(match is not None, "pruning threshold missing from source policy")
        codes = np.where(np.abs(fine) <= int(match.group(1)), 0, fine)
        stored = np.where(
            prune[..., None], codes.astype(np.float32) * fine_step[..., None], stored
        )
    expected = stored.reshape(len(source), -1)[:, : source.shape[-1]].copy()
    require(
        expected.tobytes() == values["sample_stored"].tobytes(),
        "stored source sample differs from recorded query",
    )
    if states is not None:
        norm = np.square(fine.astype(np.int32)).sum(-1, dtype=np.uint64)
        for expected_state, actual in zip((*energies, norm), states, strict=True):
            require(
                np.array_equal(expected_state, actual[indices]),
                "sample integer statistics differ from raw source",
            )
