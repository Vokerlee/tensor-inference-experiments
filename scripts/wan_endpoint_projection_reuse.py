"""Audit reusable endpoint projections under explicit Winograd arithmetic contracts."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_convolution_overlap_error import (
    BITS, DIRECT, FILTER, PROTOCOL, RETURN, SOURCE_UNIT, TILES,
    TRANSFORM, direct_output, files, fixed_padding, forward, get_weights,
    metrics, normed, quantize, wan_sources,
)
from learned_wan_receiver_admission import wan_weights
from wan_window_reader_calendar import Job, Model, VECTOR, graph


PANEL = 128
WIDTHS = (128, 256)
WINDOW_PROFILES = ((12 * 1024, 640, 32), (16 * 1024, 384, 128))


def window_inputs():
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    frozen = files(spec)
    capture_bytes = gzip.decompress(frozen[spec["capture"] + "/report.json.gz"])
    capture = json.loads(capture_bytes)["calls"]
    manifest = json.loads(gzip.decompress(frozen[spec["weights"] + "/report.json.gz"]))
    if manifest["capture_sha256"] != sha256(capture_bytes).hexdigest():
        raise ValueError("unmatched weight and input capture")
    for layer, call_number in spec["pairs"]:
        call = capture[call_number]
        weight = manifest["layers"][layer]
        if weight["layer"] != call["layer"]:
            raise ValueError("unmatched Wan layer")
        packed_weights = frozen[spec["weights"] + "/" + weight["file"]]
        if sha256(packed_weights).hexdigest() != weight["sha256"]:
            raise ValueError("weight bank mismatch")
        captured = frozen[spec["capture"] + "/" + call["arrays"]]
        if sha256(captured).hexdigest() != call["arrays_sha256"]:
            raise ValueError("source windows mismatch")
        regions = tuple(wan_sources(captured, spec["positions"]))
        count = len(spec["positions"])
        for (pair_a, pos, a), (pair_b, pos_b, b) in zip(regions[:count], regions[count:], strict=True):
            if (pair_a, pair_b) != (0, 1) or pos != pos_b or a[2:] != b[:2]:
                raise ValueError("the archived adjacent tiles no longer share frames")
            raw = np.ldexp(np.asarray(a + b[2:], dtype=np.float64), SOURCE_UNIT)
            if np.any(raw[~fixed_padding(call, pos)]):
                raise ValueError("changed zero padding")
            yield call_number, pos, raw, packed_weights


def scale_for(values, cap):
    peak = np.max(np.abs(values), axis=(0, 2))
    _, exponent = np.frexp(peak / (cap + 0.5))
    return np.ldexp(np.ones_like(peak), exponent), exponent


def integer_products(codes, weights):
    limit = (int(np.abs(codes).max()) * int(np.abs(weights).max())
             * codes.shape[-1])
    if limit >= 1 << 62:
        raise ValueError("integer dot outside the test oracle")
    return np.einsum("fkc,knc->fkn", codes, weights, dtype=np.int64, optimize=False)


def signed_width(array):
    high, low = int(array.max()), int(array.min())
    return 1 + max(high, -low - 1, 0).bit_length()


def align_taps(parts, exponents):
    distance = exponents.astype(np.int64) - int(exponents.min())
    bound = sum(int(np.abs(parts[:, tap]).max()) << int(shift)
                for tap, shift in enumerate(distance))
    if bound >= 1 << 62:
        raise ValueError("aligned tap sum outside the test oracle")
    return np.sum(parts << distance[None, :, None], axis=1, dtype=np.int64)


def float_taps(parts, exponents):
    terms = np.ldexp(parts.astype(np.float64), exponents[None, :, None])
    total = np.zeros((terms.shape[0], terms.shape[2]), dtype=np.float32)
    for tap in range(terms.shape[1]):
        total += terms[:, tap].astype(np.float32)
    return total


def common_contract(raw_even, weight_codes, weight_exponent, bits, causal):
    cap = (1 << (bits - 1)) - 1
    scale, exponent = scale_for(raw_even[:1] if causal else raw_even, cap)
    uncapped = np.rint(raw_even / scale[None, :, None]).astype(np.int64)
    clipped = int(np.count_nonzero(np.abs(uncapped) > cap))
    codes = np.clip(uncapped, -cap, cap)
    differences = codes[:-1] - codes[1:]
    endpoints = integer_products(codes, weight_codes)
    plane = integer_products(differences, weight_codes)
    np.testing.assert_array_equal(endpoints[:-1] - endpoints[1:], plane)
    exp = exponent + weight_exponent
    endpoint_state = align_taps(endpoints, exp)
    planes_exact = align_taps(plane, exp)
    np.testing.assert_array_equal(endpoint_state[:-1] - endpoint_state[1:], planes_exact)
    baseline = float_taps(plane, exp)
    stored = float_taps(endpoints, exp)
    split = stored[:-1] - stored[1:]
    exact_then_round = np.ldexp(planes_exact.astype(np.float64), int(exp.min())).astype(np.float32)
    return dict(clipped_source_lanes=clipped, plane_lanes_over_int_limit=int(
                np.count_nonzero(np.abs(differences) > cap)),
                endpoint_state_bits=signed_width(endpoint_state),
                plane_state_bits=signed_width(planes_exact),
                fp32_order_changes=int(np.count_nonzero(baseline.view(np.uint32) != split.view(np.uint32))),
                rounded_once_versus_tapwise_changes=int(np.count_nonzero(exact_then_round.view(np.uint32) != baseline.view(np.uint32))),
                compared=split.size), split.astype(np.float64), baseline.astype(np.float64)


def receiver(outputs, replacement, target):
    products = outputs.copy()
    products[:, 0] = replacement
    restored = np.einsum("jp,bpn->bjn", RETURN, products, optimize=True).reshape(4, -1)
    result = metrics(restored, target, normed(target))
    original = np.einsum("jp,bpn->bjn", RETURN, outputs, optimize=True).reshape(4, -1)
    delta = normed(restored) - normed(original)
    result["rms_relative_to_standard"] = float(np.linalg.norm(delta) / np.linalg.norm(normed(original)))
    return dict(**result, changed_plane_outputs=int(np.count_nonzero(replacement != outputs[:, 0])))


def equal_code_witness(raw, weight):
    """Check if early endpoint codes determine ordinary late plane codes."""
    first, future = raw[0], raw[2]
    endpoint_scale, _ = scale_for(first[None], 127)
    plane_scale, _ = scale_for((first - future)[None], 127)
    endpoint_scale = endpoint_scale[:, None]
    plane_scale = plane_scale[:, None]
    early = np.rint(first / endpoint_scale)
    given = np.rint((first - future) / plane_scale)
    endpoint_peak = np.max(np.abs(first), axis=-1, keepdims=True)
    plane_peak = np.max(np.abs(first - future), axis=-1, keepdims=True)
    codes = first.astype(np.float32).view(np.uint32) >> 16
    count = 0
    chosen = None
    for direction in (-1, 1):
        next_codes = (codes.astype(np.int64) + direction) & 0xFFFF
        neighbor = (next_codes.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        candidate = (np.isfinite(neighbor)
                     & (np.abs(first) < endpoint_peak)
                     & (np.abs(neighbor) < endpoint_peak)
                     & (np.abs(first - future) < plane_peak)
                     & (np.abs(neighbor - future) < plane_peak)
                     & (np.rint(neighbor / endpoint_scale) == early)
                     & (np.rint((neighbor - future) / plane_scale) != given))
        count += int(np.count_nonzero(candidate))
        if chosen is None and np.any(candidate):
            tap, lane = (int(i) for i in np.argwhere(candidate)[0])
            changed = first.copy()
            changed[tap, lane] = neighbor[tap, lane]
            np.testing.assert_array_equal(scale_for(changed[None], 127)[0],
                                          endpoint_scale[:, 0])
            np.testing.assert_array_equal(scale_for((changed-future)[None], 127)[0],
                                          plane_scale[:, 0])
            np.testing.assert_array_equal(quantize(changed[None], 8), quantize(first[None], 8))
            delta = quantize((changed-future)[None], 8) - quantize((first-future)[None], 8)
            if np.count_nonzero(delta) != 1:
                raise ValueError("the witness must change one late operand code")
            effect = np.einsum("tkc,knc->tn", delta, weight, optimize=True)
            chosen = dict(tap=tap, lane=lane, raw=float(first[tap, lane]),
                          alternative=float(changed[tap, lane]),
                          late_product_difference=float(np.linalg.norm(effect)))
    return dict(local_alternatives=count, witness=chosen)


def numerics(raw, packed, width):
    weights = get_weights(packed, width)
    integers, unit = wan_weights(packed, width)
    weight_codes = np.asarray(integers, dtype=np.int64).reshape(3, 9, width, 256)[0]
    weight_exponent = unit - SOURCE_UNIT
    transformed = np.einsum("pd,dknc->pknc", FILTER, weights, optimize=True)
    target = direct_output(raw[DIRECT], weights)
    raw_planes = forward(raw[TILES], TRANSFORM)
    even = raw[::2]
    endpoint = np.einsum("tkc,knc->tn", even, weights[0], optimize=True)
    exact_reference = np.einsum("tkc,knc->tn", raw_planes[:, 0], weights[0], optimize=True)
    np.testing.assert_allclose(endpoint[:-1] - endpoint[1:], exact_reference, rtol=2e-10, atol=2e-10)
    # Literal BF16 activations remove the future-scale dependency. Price the
    # two K128 issues per endpoint packet separately in the calendar.
    bf16_projection = np.einsum("tkc,knc->tn", even.astype(np.float32),
                                weights[0].astype(np.float32), optimize=True)
    literal_endpoint = (bf16_projection[:-1] - bf16_projection[1:]).astype(np.float64)
    results = {}
    for bits in BITS:
        planes = quantize(raw_planes, bits)
        baseline = np.einsum("bpkc,pknc->bpn", planes, transformed, optimize=True)
        a = np.einsum("tkc,knc->tn", quantize(even, bits), weights[0], optimize=True)
        independent = a[:-1] - a[1:]
        common, split, whole = common_contract(even, weight_codes, weight_exponent, bits, False)
        causal, guarded, _ = common_contract(even, weight_codes, weight_exponent, bits, True)
        def measure(replacement):
            return receiver(baseline, replacement, target)

        results[bits] = dict(
            standard=measure(baseline[:, 0]), independent=measure(independent),
            literal_bf16_endpoint=measure(literal_endpoint),
            shared_grid=dict(**common, receiver=measure(split), whole_receiver=measure(whole)),
            first_frame_grid=dict(**causal, receiver=measure(guarded)),
        )
    return dict(widths=results, equal_code_witness=equal_code_witness(raw, weights[0]))


def split_graph(state_bytes, issue_ticks=9):
    """Replace only plane zero; preserve each inverse's parenthesization."""
    original = graph("winograd", atomic=False)
    rewritten = [Job(f"endpoint-{frame}", (frame,), (), frame + 1,
                     issue_ticks, state_bytes) for frame in (0, 2, 4)]
    replacements = {}
    for old, job in enumerate(original):
        parents = tuple(replacements[p] for p in job.parents)
        if job.name in ("plane-0-0", "plane-1-0"):
            tile = int(job.name[6])
            parents = (tile, tile + 1)
            job = Job(job.name, (), (), 0, 1, VECTOR)
        replacements[old] = len(rewritten)
        rewritten.append(Job(job.name, job.frames, parents, job.released,
                             job.math_ticks, job.bytes_out, job.receiver))
    return rewritten


def timing():
    rows = []
    for capacity, pitch, read_port in WINDOW_PROFILES:
        for route, jobs in (("direct", graph("direct", False)),
                            ("stock", graph("winograd", False)),
                            ("split32", split_graph(512)), ("split64", split_graph(1024)),
                            ("literal_bf16", split_graph(512, 18))):
            for policy in ("lifetime", "backing"):
                replay = Model(jobs, pitch, capacity, (4608,) * 6, policy, read_port).solve()
                rows.append(dict(cap=capacity, pitch=pitch, read_port=read_port,
                                 route=route, policy=policy, **replay))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = [dict(call=call, position=position, outputs=width,
                    **numerics(raw, weights, width))
               for call, position, raw, weights in window_inputs() for width in WIDTHS]
    if len(records) != 24:
        raise ValueError("unexpected archive coverage")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status="complete", protocol_sha256=sha256(PROTOCOL.read_bytes()).hexdigest(),
                  source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  records=records, timing=timing(),
                  issues=[dict(tiles=t, standard=4*t, reused=4*t+1)
                          for t in (1, 2, 8, 32)])
    (args.output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
