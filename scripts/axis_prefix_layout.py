"""Pre-product byte-width plans from current code L1 norms and F2 liveness.

For native symmetric INT8, |dot_i|<=127*sum_c|a_i,c|. No receiving GEMM or
output-range observer is needed. Integer A keeps up to three dots, integer B
keeps up to two because its third term is forwarded without writeback. OFF
retains FP32. Byte arenas/counters here are plans, not an executed SRAM codec.
"""

import numpy as np


def signed_bits(bound):
    if type(bound) is not int or bound < 0:
        raise ValueError("nonnegative integer bound required")
    return bound.bit_length() + 1


def widths_from_geometry(k, maximum=127):
    if type(k) is not int or not 1 <= k <= 256 or maximum not in (127, 128):
        raise ValueError("K1..256 and explicit signed domain required")
    dot = k * maximum**2
    return dict(
        dot_bound=dot,
        stored_a_bits=signed_bits(3 * dot),
        stored_b_bits=signed_bits(2 * dot),
        native_fp32_vertical_exact=3 * dot < 2**24,
    )


def layout(l1, share, *, outputs=128, maximum_weight=127):
    if (
        l1.dtype.kind not in "iu"
        or l1.ndim != 2
        or l1.shape[0] != 4
        or np.any(l1 < 0)
        or np.any(l1 > 256 * 127)
        or share.dtype != bool
        or share.shape != (l1.shape[1],)
        or type(outputs) is not int
        or not 1 <= outputs <= 128
        or maximum_weight != 127
    ):
        raise ValueError(
            "current symmetric8 code L1[4,M], mode flags and N1..128 required"
        )
    bounds_a = maximum_weight * l1[:3].astype(np.int64).sum(0)
    bounds_b = maximum_weight * l1[1:3].astype(np.int64).sum(0)
    slots = []
    offset_a = offset_b = 0
    baseline = 0
    reads = writes = typed_traffic = baseline_traffic = 0
    on_inputs = on_outputs = 0
    for m in range(l1.shape[1]):
        s = l1[:, m] != 0

        def word_count(bound):
            if not bound:
                return 0
            width = 2 if bound <= 32767 else 3 if bound <= 8388607 else 4
            return (outputs * (width if share[m] else 4) + 3) // 4

        wa, wb = word_count(int(bounds_a[m])), word_count(int(bounds_b[m]))
        da, db = int(bounds_a[m] > 0) * outputs, int(bounds_b[m] > 0) * outputs
        ra = int(s[0] and s[1]) + int((s[0] or s[1]) and s[2]) + int(s[:3].any())
        rb = int(s[1] and s[2]) + int(s[1:3].any())
        na = int(s[:3].sum())
        nb = int(s[1:3].sum())
        reads += ra + rb
        writes += na + nb
        typed_traffic += 4 * ((ra + na) * wa + (rb + nb) * wb)
        baseline_traffic += 4 * ((ra + na) * da + (rb + nb) * db)
        slots.append(
            dict(
                row=m,
                a_word_offset=offset_a,
                b_word_offset=offset_b,
                a_words=wa,
                b_words=wb,
                a_bound=int(bounds_a[m]),
                b_bound=int(bounds_b[m]),
                shared=bool(share[m]),
            )
        )
        offset_a += wa
        offset_b += wb
        baseline += 4 * (da + db)
        if share[m]:
            on_inputs += int(s.sum())
            on_outputs += int(s[:3].any()) + int(s[1:].any())
    return dict(
        slots=slots,
        typed_vertical_bytes=4 * (offset_a + offset_b),
        zero_gated_fp32_vertical_bytes=baseline,
        retained_fp32_output_bytes=4 * l1.shape[1] * outputs * 4,
        vertical_reads=reads,
        vertical_writes=writes,
        typed_vertical_payload_traffic=typed_traffic,
        zero_gated_fp32_payload_traffic=baseline_traffic,
        strict_fp32_return_extra_conversion_vectors=on_inputs + on_outputs,
        typed_return_saved_conversion_vectors=on_inputs - on_outputs,
        source_and_mode_bits=9 * l1.shape[1],
        offset_table_bytes_required_by_sequential_counters=0,
        scope="Predetermined byte widths from current source sums; scalar127 multiplication is shift-minus. Strong source-zero/liveness gating applies to both plans. Pointerless offsets follow the same row order on each pass. No allocated/executed arena, bank service, codec or energy proof. Strict FP32 return needs extra conversions; typed32-bit return is a separate ISA/path proposal.",
    )
