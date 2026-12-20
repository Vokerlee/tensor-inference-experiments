"""Audit reusable N128 feedback records on archived ConvNeXt GRN to FC2 inputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from archived_grn_fc2_credit import K, N, SPATIAL, load, operands
from array_evidence_audit import round_bf16


BLOCKS = (0, 1, 2)
POSITIONS = tuple(range(0, SPATIAL, 49))
PATTERNS = ((128,), (256,), (128, 256), (64, 128, 192, 256, 320))
DIVISORS = (128, 256)
FORMATS = ("fp32", "bf16", "fp16", "int8")
PAYLOAD = {"fp32": 512, "bf16": 256, "fp16": 256, "int8": 130}
LINE = 256
U32 = 2.0**-24
U16 = 2.0**-8
FLOOR = 2.0**-120


def restore_units(values, exponent):
    return np.ldexp(np.asarray(values, dtype=np.float64), exponent).astype(np.float32)


def dot_segment(x, w, start, stop, state):
    value = state.copy()
    for k in range(start, stop):
        value = (value.astype(np.float64) + x[:, k, None] * w[None, :, k]).astype(np.float32)
    return value


def convert(value, mode):
    if mode == "fp32":
        return value
    if mode == "bf16":
        return round_bf16(value)
    if mode == "fp16":
        if np.max(abs(value)) > np.finfo(np.float16).max:
            return None
        return value.astype(np.float16).astype(np.float32)
    upper = float(np.max(abs(value)))
    step = 2.0 ** np.ceil(np.log2(max(upper, FLOOR) / 127))
    codes = np.rint(value.astype(np.float64) / step).clip(-127, 127).astype(np.int8)
    return (codes.astype(np.float64) * step).astype(np.float32)


def outward(x):
    return np.nextafter(x * (1 + 2.0**-34) + FLOOR, np.inf)


def gamma(length):
    base = length * U32
    return base / (1 - base)


def carry_bound(previous, current, absolute_dot, width):
    if previous == 0:
        return 0.0
    worst = np.max(abs(current.astype(np.float64)) + absolute_dot)
    return float(outward(previous + gamma(width) * (2 * worst + previous)))


def bound_after_cast(state, bias, tail, remaining, error, finite):
    state = state.astype(np.float64)
    center = abs(state + bias)
    run = gamma(remaining + 1)
    margin = outward(run * (abs(state) + tail + abs(bias)))
    inherited = error
    if error:
        inherited = outward(error + run * (2 * (abs(state) + tail + abs(bias)) + error))
    ref_low = np.maximum(0, center - tail - margin - inherited) * (1 - 2.0**-34)
    if finite:
        high = outward(center + tail + margin + inherited)
        inherited = outward(inherited + U16 * (2 * high + inherited))
        ref_low = np.maximum(0, ref_low * (1 - U16) - FLOOR)
    ref_norm = np.linalg.norm(ref_low) * (1 - 2.0**-34)
    error_norm = np.linalg.norm(np.broadcast_to(inherited, state.shape)) * (1 + 2.0**-34)
    return error_norm / ref_norm if ref_norm else float("inf")


def absolute_bounds(x, w):
    # This experiment grants a group absmax on the already available LHS.
    # Within each 64-wide group it bounds every term by absmax times |weight|.
    upper = np.max(abs(x.reshape(len(x), K // 64, 64)), axis=2).astype(np.float64)
    blocks = abs(w.astype(np.float64)).reshape(N, K // 64, 64).sum(axis=2)
    return outward(upper[:, :, None] * blocks.T[None, :, :])


def relative(row, ref):
    ref = ref.astype(np.float64)
    return float(np.linalg.norm(row.astype(np.float64) - ref) / np.linalg.norm(ref))


def evaluate_row(lhs, weights, bias, groups, cuts, style, divisor, wide):
    state = np.zeros((1, N), dtype=np.float32)
    error = 0.0
    record = []
    end = 0
    for stop in (*cuts, K):
        part_begin = state[0].copy()
        state = dot_segment(lhs[None, :], weights, end, stop, state)
        error = carry_bound(error, part_begin, groups[end // 64:stop // 64].sum(axis=0), stop - end)
        end = stop
        if stop == K:
            break

        prior = state[0]
        if style in FORMATS:
            names = (style,)
        else:
            names = ("int8", "fp16", "bf16")
        chosen = None
        for mode in names:
            narrow = convert(prior, mode)
            if narrow is None:
                continue
            delta = float(np.max(abs(narrow.astype(np.float64) - prior)))
            charge = float(outward(error + delta)) if error or delta else 0
            if style not in FORMATS and charge:
                tail = groups[stop // 64:].sum(axis=0)
                guard = bound_after_cast(narrow, bias, tail, K - stop, charge, style == "guard_bf16")
                if guard > 1 / divisor:
                    continue
            chosen = mode, narrow, charge
            break
        if chosen is None:
            chosen = "fp32", prior, error
        mode, value, error = chosen
        state[0] = value
        extra = 4 if style not in FORMATS and stop != cuts[-1] and error else 0
        size = LINE * ((PAYLOAD[mode] + extra + LINE - 1) // LINE)
        tag = int(style not in FORMATS)
        inline = LINE * ((PAYLOAD[mode] + extra + tag + LINE - 1) // LINE)
        record.append(dict(mode=mode, saved=PAYLOAD[mode], charged=size, guard_bytes=extra,
                           tag_bytes=tag, inline=inline))

    projection = (state[0].astype(np.float64) + bias).astype(np.float32)
    error32 = relative(projection, wide)
    error16 = relative(round_bf16(projection), round_bf16(wide))
    if style == "fp32":
        assert np.array_equal(projection.view(np.uint32), wide.view(np.uint32))
    if style == "guard_bf16":
        assert error16 <= 1 / divisor + 2.0**-30
    if style == "guard_fp32":
        assert error32 <= 1 / divisor + 2.0**-30
    return dict(fp32_error=error32, bf16_error=error16, feedback=record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = []
    for block in BLOCKS:
        archive = load(block, POSITIONS)
        weights, x, intercept = operands(archive)
        w, lhs = restore_units(weights, -149), restore_units(x, -149)
        bias = np.ldexp(np.asarray(intercept, dtype=np.float64), -298)
        initial = np.zeros((len(lhs), N), dtype=np.float32)
        wide = (dot_segment(lhs, w.astype(np.float64), 0, K, initial).astype(np.float64) + bias).astype(np.float32)
        groups = absolute_bounds(lhs, w)
        weights64 = w.astype(np.float64)
        rows = []
        for i, position in enumerate(POSITIONS):
            for cuts in PATTERNS:
                for divisor in DIVISORS:
                    results = {style: evaluate_row(lhs[i], weights64, bias, groups[i], cuts, style, divisor, wide[i])
                               for style in (*FORMATS, "guard_fp32", "guard_bf16")}
                    rows.append(dict(position=position, cuts=cuts, divisor=divisor, modes=results))
        evidence.append(dict(block=block, hashes=archive[-1], rows=rows))
        print(block, len(lhs), len(rows), flush=True)
    data = dict(status="complete", script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                k=K, outputs=N, charged_lanes=128, beat_bytes=LINE, positions=POSITIONS, results=evidence)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(data, indent=2) + chr(10))


if __name__ == "__main__":
    main()
