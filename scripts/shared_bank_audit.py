"""Independent NumPy checks of shared maps, cold requests and logical costs.

Static hashes/zero flags and selected-source flags are recorded evidence,
not recomputed from checkpoint tensors here. No hardware traffic is inferred.
"""

from math import ceil

import numpy as np

from paired_decoder_audit import audit_call
from paired_observer_policy_audit import match_fields


def bindings(bank):
    accepted = bank["accepted_aliases"]
    first, second = [], []
    used = set()
    extra = []
    for i, ok in enumerate(accepted):
        physical = bank["first_physical_planes"][i]
        if ok and physical not in used:
            first.append(i)
            second.append(physical)
            used.add(physical)
        else:
            extra.append(i)
    return [
        (first, second, second),
        (extra, [], [bank["first_physical_planes"][i] for i in extra]),
        (
            [],
            [i for i in range(46) if i not in used],
            [i for i in range(46) if i not in used],
        ),
    ]


def audit_bank(bank, preparation):
    logical = {row["family"]: row for row in preparation}
    if set(logical) != {"f2", "sfc46"}:
        raise ValueError("both logical preparation records required")
    f2, sfc = logical["f2"], logical["sfc46"]
    if (f2["channels"], f2["outputs"]) != (sfc["channels"], sfc["outputs"]):
        raise ValueError("logical bank geometry differs")
    channels, outputs = f2["channels"], f2["outputs"]
    k = ceil(channels / 256)
    grid = [
        (i, j) for i in range(7) for j in range(7) if not (2 <= i <= 4 and 2 <= j <= 4)
    ]
    mapping = [grid.index((i, j)) for i in (5, 0, 1, 6) for j in (5, 0, 1, 6)]
    exponents = [a + b for a in (0, 1, 1, 0) for b in (0, 1, 1, 0)]
    accepted = bank["accepted_aliases"]
    if len(accepted) != 16 or any(type(value) is not bool for value in accepted):
        raise ValueError("complete boolean alias decisions required")
    fallback = 46
    planes = []
    for ok, target in zip(accepted, mapping):
        planes.append(target if ok else fallback)
        fallback += not ok
    flags = np.asarray(bank["rhs_panel_nonzero"])
    if flags.dtype != np.bool_ or flags.shape != (fallback, k, ceil(outputs / 128)):
        raise ValueError("complete physical RHS zero flags required")
    groups = [job for job in bindings(bank) if job[2]]
    index_bytes = sum(len(a) + len(b) + len(c) for a, b, c in groups) * 8
    payload = fallback * k * 256 * outputs
    copied = payload + (fallback - 46) * k * 256 * outputs if fallback > 46 else 0
    match_fields(
        bank,
        {
            "candidate_second_planes": mapping,
            "candidate_proportional_exponents": exponents,
            "first_physical_planes": planes,
            "second_physical_planes": list(range(46)),
            "bank_code_shape": [fallback, k * 256, outputs],
            "bank_code_bytes": payload,
            "independent_code_bytes": 62 * k * 256 * outputs,
            "metadata_bytes_including_original_scales": 62 * 8
            + flags.size
            + 62 * k * outputs * 4,
            "receiver_plan_index_bytes": index_bytes,
            "preparation_new_code_copy_bytes": copied,
            "preparation_peak_code_bytes": 62 * k * 256 * outputs + copied,
        },
        "shared bank map or storage differs",
    )
    physical = bank["physical_weight_plane_sha256"]
    if len(physical) != fallback:
        raise ValueError("one hash per physical code plane required")
    for name, ids in (("f2", planes), ("sfc46", range(46))):
        hashes = logical[name]["logical_weight_plane_sha256"]
        if len(hashes) != len(ids) or any(
            value != physical[i] for value, i in zip(hashes, ids)
        ):
            raise ValueError("logical and physical code-plane hashes differ")
    return flags


def _equal(actual, expected):
    if (
        actual.dtype != expected.dtype
        or actual.shape != expected.shape
        or not np.array_equal(actual, expected)
    ):
        raise ValueError("shared request trace differs from independent flag union")


def audit_shared_call(
    row, arrays, bank, *, format, margin, tile_batch, reference_mask=None
):
    take = arrays["selected_sfc46"]
    outputs = row["output_shape"][1]
    groups = ceil(row["input_shape"][1] / 256)
    rhs = np.asarray(bank["rhs_panel_nonzero"])
    work = {}
    original_peak, shared_peak = 0, 0
    raw_peak = 0
    expected_keys = {"selected_sfc46", "estimated_f2", "estimated_sfc46"}
    if reference_mask is not None:
        expected_keys.add("live_selected_sfc46")

    def add(key, value):
        work[key] = work.get(key, 0) + int(value)

    for epoch, begin in enumerate(range(0, len(take), tile_batch)):
        current = take[begin : begin + tile_batch]
        counts = (4 * int((~current).sum()), int(current.sum()))
        original_peak = max(original_peak, 16 * counts[0], 46 * counts[1])
        shared_peak = max(shared_peak, 16 * counts[0] + 46 * counts[1])
        prefix = f"shared_epoch_{epoch:06d}_"

        def field(name):
            key = prefix + name
            expected_keys.add(key)
            return arrays[key]

        first = field("first_source_group_nonzero")
        second = field("second_source_group_nonzero")
        for flags, planes, count in zip((first, second), (16, 46), counts):
            if (
                flags.dtype != np.bool_
                or flags.shape != (planes, groups)
                or (not count and flags.any())
            ):
                raise ValueError("source flags do not match selected family geometry")
        a = first[..., None] & rhs[bank["first_physical_planes"]]
        b = second[..., None] & rhs[:46]
        merged, physical = [], []
        active_planes = 0
        calls = 0
        for aa, bb, pp in bindings(bank):
            if not pp:
                continue
            flags = np.zeros((len(pp), groups, ceil(outputs / 128)), dtype=np.bool_)
            if aa:
                flags |= a[aa]
            if bb:
                flags |= b[bb]
            merged.append(flags)
            physical.extend(pp)
            if (aa and counts[0]) or (bb and counts[1]):
                active_planes += len(pp)
                calls += groups
                raw_peak = max(
                    raw_peak,
                    len(pp) * ((counts[0] if aa else 0) + (counts[1] if bb else 0)),
                )
                if pp != list(range(len(pp))):
                    add(
                        "rhs_code_plane_gather_values", len(pp) * groups * 256 * outputs
                    )
            for ids, count in zip((aa, bb), counts):
                if count and ids and ids != list(range(len(ids))):
                    add(
                        "source_code_plane_gather_values",
                        len(ids) * count * groups * 256,
                    )
            if aa and bb and all(counts):
                add(
                    "source_code_concatenation_values",
                    len(pp) * sum(counts) * groups * 256,
                )
        fused = np.concatenate(merged)
        _equal(field("first_panel_requests"), a)
        _equal(field("second_panel_requests"), b)
        _equal(field("fused_panel_requests"), fused)
        _equal(field("fused_physical_planes"), np.asarray(physical, dtype=np.int64))
        independent, combined = int(a.sum() + b.sum()), int(fused.sum())
        widths = np.minimum(128, outputs - np.arange(0, outputs, 128))
        for label, amount in (("independent", independent), ("fused", combined)):
            add(f"conditional_{label}_panel_requests", amount)
            add(f"conditional_{label}_padded_code_bytes", amount * 256 * 128)
        add("conditional_saved_panel_requests", independent - combined)
        add(
            "conditional_independent_valid_code_bytes",
            ((a * widths).sum() + (b * widths).sum()) * 256,
        )
        add("conditional_fused_valid_code_bytes", (fused * widths).sum() * 256)
        cells = (16 * counts[0] + 46 * counts[1]) * groups
        add("source_code_values_scanned_for_program_flags", cells * 256)
        add("selected_source_materialization_bytes", cells * (256 + 4))
        add("lhs_bf16_conversion_values", cells * 256)
        add("rhs_bf16_conversion_values", active_planes * groups * 256 * outputs)
        add("logical_dot_scatter_values", cells * outputs)
        add("receiving_product_calls", calls)
        add(
            "program_request_flag_bytes",
            first.size + second.size + a.size + b.size + fused.size + len(physical) * 8,
        )
    if set(arrays) != expected_keys:
        raise ValueError("shared call decision/epoch fields differ")
    work.setdefault("source_code_concatenation_values", 0)
    work.setdefault("source_code_plane_gather_values", 0)
    work.setdefault("rhs_code_plane_gather_values", 0)
    work.update(
        maximum_raw_product_bytes=raw_peak * outputs * 4,
        maximum_logical_dot_buffer_bytes=shared_peak * outputs * 4,
        **{
            key: row[key]
            for key in (
                "activation_groups",
                "activation_scale_logical_bits",
                "integer_partial_vectors",
                "output_dequant_scalar_multiplications",
            )
        },
    )
    match_fields(row["shared_receiver"], work, "shared receiver cost differs")
    match_fields(
        row,
        {
            "prepared_weight_code_bytes": bank["bank_code_bytes"],
            "independent_weight_code_bytes": bank["independent_code_bytes"],
            "shared_bank_metadata_bytes": bank[
                "metadata_bytes_including_original_scales"
            ]
            - 62 * groups * outputs * 4
            + bank["receiver_plan_index_bytes"],
            "preparation_new_code_copy_bytes": bank["preparation_new_code_copy_bytes"],
            "preparation_peak_code_bytes": bank["preparation_peak_code_bytes"],
            "maximum_selected_product_bytes": shared_peak * outputs * 4,
        },
        "shared call storage differs",
    )
    # Reuse the established source/observer/selection audit with its original
    # independent-product materialization fields. Shared fields were checked above.
    original = dict(
        row,
        prepared_weight_code_bytes=62 * groups * 256 * outputs,
        maximum_selected_product_bytes=original_peak * outputs * 4,
    )
    base = {
        key: arrays[key]
        for key in (
            "selected_sfc46",
            "estimated_f2",
            "estimated_sfc46",
            *(("live_selected_sfc46",) if reference_mask is not None else ()),
        )
    }
    return audit_call(
        original,
        base,
        mode="auto",
        format=format,
        margin=margin,
        tile_batch=tile_batch,
        reference_mask=reference_mask,
    )
