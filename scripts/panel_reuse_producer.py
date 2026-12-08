"""Paid digit-row caches for producer-coded Winograd N-panel reuse.

Both digits have fixed slots; only present digit payloads are copied/read.
Parts=1/2 are dense conditional envelopes, not measured full-image digit rates.
The original digit staging and returned metadata remain distinct from the cache.
"""

from math import ceil

from joint_raw_winograd import weight_contract
from panel_reuse_counts import (
    EXTRA_ACTIONS,
    context_domains,
    place_arguments,
    result_bytes,
    validate,
    weight_counts,
)
from producer_stream_retention import ProducerPolicy, fixed_arguments, row_actions


def producer_point(
    shape, policy, layout, block, y, x, *, parts=1, fill="copy", budget=2 * 1024**2
):
    validate(shape, block, policy.loop)
    if not isinstance(policy, ProducerPolicy) or (
        policy.weights != "padded" or policy.cache != "mru"
    ):
        raise ValueError("a padded MRU producer contract is required")
    if layout not in ("stream", "coordinate") or (layout == "stream" and block != 1):
        raise ValueError("multiple panels require a retained digit-row cache")
    if parts not in (1, 2):
        raise ValueError("one/two-part conditional envelope required")
    if fill not in ("copy", "direct") or (fill == "direct" and layout != "coordinate"):
        raise ValueError("direct fill requires the retained coordinate cache")
    windows, pixels = y[0] * x[0], y[2] * x[2]
    reserved = result_bytes(windows, block, paired=True)
    if reserved > budget:
        return None
    fixed = fixed_arguments(shape, windows, pixels, policy, 0)
    if layout == "coordinate":
        fixed.update(
            prepared_digit_rows=2 * windows * 256,
            prepared_row_exponents=2 * windows,
            prepared_row_presence=ceil(windows / 4),
        )
    bank = weight_contract(shape, policy.base())
    placed = place_arguments(
        fixed, bank, context_domains(shape, policy.loop, block)[0], budget
    )
    if placed is None:
        return None
    slots, arguments, size = placed
    counts = weight_counts(shape, policy.loop, block, y[1] * x[1], slots, bank)

    # The legacy helper separates full-shape array work from preparation's
    # panel count. Supply the actual number of preparations, then restore the
    # explicitly per-N epilogue and returned-metadata edges below.
    preparation_counts = dict(counts, panels=counts["panels"] // block)
    actions = row_actions(shape, policy, preparation_counts, y, x, parts=parts)
    for name in (
        "fp32_epilogue_multiplications",
        "fp32_pot_shifts",
        "fp32_pair_additions",
        "rowmask_write_bits",
        "rowmask_read_bits",
        "operand_step_buffer_write_bytes",
        "operand_step_buffer_read_bytes",
    ):
        actions[name] *= block
    extra = dict.fromkeys(EXTRA_ACTIONS, 0)
    total_windows = ceil(shape.height / 2) * ceil(shape.width / 2)
    source_values = 16 * total_windows * shape.channels
    source_rows = 16 * total_windows * counts["groups"]
    extra["operand_code_buffer_read_bytes"] = parts * source_values * counts["panels"]
    if layout == "coordinate":
        prepared_rows = source_rows * preparation_counts["panels"]
        copied_codes = parts * source_values * preparation_counts["panels"]
        # Existing 2K staging writes both candidate digits. Charge an additional
        # present-digit copy into the retained cache, even at B1.
        if fill == "copy":
            actions["operand_code_buffer_write_bytes"] += copied_codes
            extra["operand_code_buffer_read_bytes"] += copied_codes
        # Direct fill routes the generated pair into fixed cache slots instead
        # of staging and copying it. Both slots are written, even with one
        # present part. Keep the staging reservation conservatively. This is a
        # declared bypass action graph, not a port/clock implementation.
        extra.update(
            prepared_exponent_write_bytes=2 * prepared_rows,
            prepared_exponent_read_bytes=2 * source_rows * counts["panels"],
            prepared_mask_write_bits=2 * prepared_rows,
            prepared_mask_read_bits=2 * source_rows * counts["panels"],
        )
    return dict(
        tile_windows=[y[0], x[0]],
        windows=windows,
        source_pixels=pixels,
        arguments=arguments,
        argument_reserved_bytes=size,
        result_reserved_bytes=reserved,
        **counts,
        actions=actions,
        extra_actions=extra,
    )
