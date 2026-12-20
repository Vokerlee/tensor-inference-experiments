"""Price a finite pre-issue E4M3 menu through paired Wan receivers."""

import argparse
from hashlib import sha256
import json
from math import ldexp
from pathlib import Path

import numpy as np

from attention_packet_operands import bf16, e4_encode
from conv_finite_format import rn
from conv_receiver_energy import dot
from learned_wan_receiver_admission import PROTOCOL, ROOT, files, wan_sources, wan_weights
from residual_k_service_calendar import Calendar, ceil_div


PANELS = 27
LANES = 256
OUTPUTS = 128
ISSUE = 4
SCAN = 32
ALIGN = 32
RAW = LANES * 2
NARROW = ceil_div(LANES + 4, ALIGN) * ALIGN
ARGUMENT_CAP = 2 * 1024**2
SOURCE_CAP = 32 * 1024
EPSILON = 1e-8
PROFILES = {
    # cold, charge preparation, charge partial rescale, compact RHS
    "warm_free": (False, False, False, False),
    "warm_prepare_only": (False, True, False, False),
    "warm_rescale_only": (False, False, True, False),
    "warm_paid": (False, True, True, False),
    "cold_paid": (True, True, True, False),
    "cold_compact_rhs_paid": (True, True, True, True),
}



def menu():
    # A finite compiler menu: spatial tap sets, temporal plane sets,
    # and irreversible K-order frontiers. The pair shares the mask.
    result = {tuple(bool(bits >> (i % 9) & 1) for i in range(PANELS)) for bits in range(512)}
    result.update(tuple(bool(bits >> (i // 9) & 1) for i in range(PANELS)) for bits in range(8))
    result.update(tuple(i >= cut for i in range(PANELS)) for cut in range(28))
    return sorted(result)


def fp8_weights(weights, unit):
    # Widen the integer representation before using the exact E4M3
    # table. Then wide and narrow use identical fixed decoded values.
    extra = 16
    weights = [tuple(tuple(e4_encode([word << extra for word in col])) for col in block)
               for block in weights]
    assert all(bf16(value, unit + 133 - extra) == value
               for block in weights for col in block for value in col)
    return weights, unit - extra


def products(source, weights, unit):
    coded = [[e4_encode(block) for block in frame] for frame in source]
    wide = np.empty((2, PANELS, 2, OUTPUTS), dtype=np.float32)
    narrow = np.empty((2, PANELS, OUTPUTS), dtype=np.float32)

    def decode(value):
        return ldexp(rn(value, 24, -149, unit), unit)

    for t in (0, 1):
        for i, block in enumerate(weights):
            frame, tap = divmod(i, 9)
            x, q = source[t + frame][tap], coded[t + frame][tap]
            left, right = x[:128], x[128:]
            for j, w in enumerate(block):
                wide[t, i, 0, j] = decode(dot(left, w[:128]))
                wide[t, i, 1, j] = decode(dot(right, w[128:]))
                narrow[t, i, j] = decode(dot(q, w))
    return wide, narrow


def normalized(values):
    precise = values.astype(np.float64)
    return precise / np.sqrt(np.mean(precise**2, axis=-1, keepdims=True) + EPSILON)


def inherited_w8(source, weights, unit):
    output = np.zeros((2, OUTPUTS), dtype=np.float32)
    for t in (0, 1):
        for i, block in enumerate(weights):
            frame, tap = divmod(i, 9)
            x = source[t + frame][tap]
            for j, w in enumerate(block):
                for left in (0, 128):
                    end = left + 128
                    term = dot(x[left:end], w[left:end])
                    output[t, j] += np.float32(ldexp(rn(term, 24, -149, unit), unit))
    return normalized(output)


def relative(values, reference):
    diff = np.linalg.norm(values - reference, axis=-1)
    scale = np.linalg.norm(reference, axis=-1)
    result = np.where(diff == 0, 0.0, np.inf)
    return np.divide(diff, scale, out=result, where=scale > 0)


def error_table(wide, narrow, choices, w8):
    state = np.zeros((len(choices), 2, OUTPUTS), dtype=np.float32)
    for i in range(PANELS):
        w = (state + wide[None, :, i, 0]) + wide[None, :, i, 1]
        q = state + narrow[None, :, i]
        state = np.where(choices[:, i, None, None], q, w)
    full_index = next(i for i, row in enumerate(choices) if not row.any())
    actual = normalized(state)
    ref = actual[full_index]
    primary = relative(actual, ref)
    reference = ref[1] - ref[0]
    temporal = relative(actual[:, 1] - actual[:, 0], reference)
    assert np.isfinite(actual).all()
    return dict(rms=np.max(primary, axis=1), contrast=temporal,
                acceptable_w8_rms=np.max(relative(actual, w8), axis=1) <= 1 / 128,
                acceptable_w8_contrast=relative(actual[:, 1] - actual[:, 0], w8[1] - w8[0]) <= 1 / 16,
                inherited_rms=float(np.max(relative(ref, w8))),
                inherited_contrast=float(relative(reference, w8[1] - w8[0])))



def flow(mask, cold, prepare, rescale, compact_rhs, cached, slots):
    """Match raw preservation, physical issue width and prepared RHS service."""
    cal = Calendar(256, 256, 256)
    cal.rates.update(argument=256, normalize=128)
    source_bytes = 36 * RAW
    weights_bytes = sum(OUTPUTS * (LANES + 2 if use else 2 * LANES) for use in mask)
    slot_bytes = slots * (RAW + 512)
    # Cache only the 4-frame/tap packets which actually use a narrow
    # route. The raw source and both output rows remain available.
    cache_keys = {(t + i // 9, i % 9) for t in (0, 1) for i, use in enumerate(mask) if use}
    cache_bytes = len(cache_keys) * NARROW if cached else 0
    source_peak = source_bytes + cache_bytes + slot_bytes
    if source_peak > SOURCE_CAP or weights_bytes + slot_bytes > ARGUMENT_CAP:
        return None

    # The compact-RHS control grants free unpacking into the same
    # declared resident bank. Its input payload is independent of LHS.
    transferred_rhs = PANELS * (LANES + 2) * OUTPUTS if compact_rhs else weights_bytes
    rhs = cal.add("dma", transferred_rhs, "prepared_rhs", ticks=ceil_div(transferred_rhs, 256) if cold else 0)
    # All four original raw frame portions are retained before a
    # possible format decision. This common transfer is priced.
    source = cal.add("dma", source_bytes, "raw_source")
    slots_ready = [None] * slots
    matrix = rhs
    encodings = {}
    outputs = []
    scans = 0
    for t in (0, 1):
        for i, use in enumerate(mask):
            slot = i % slots
            key = t + i // 9, i % 9
            offered = source
            if use:
                previous = encodings.get(key) if cached else None
                if previous is None:
                    if prepare:
                        scans += 1
                        read = cal.add("result", RAW, "source_scan", source, slots_ready[slot] if not cached else None)
                        coded = cal.add("vector", 0, "fp8_prepare", read, ticks=2 * LANES // SCAN)
                        previous = cal.add("result", NARROW, "fp8_write", coded)
                    else:
                        previous = source
                    if cached:
                        encodings[key] = previous
                offered = previous
            operand = cal.add("argument", NARROW if use else RAW, "lhs_issue",
                              offered, slots_ready[slot])
            issued = cal.add("matrix", 0, "k256" if use else "k128_pair",
                             operand, matrix, ticks=ISSUE if use else 2 * ISSUE)
            matrix = issued
            if use and rescale:
                matrix = cal.add("vector", 0, "rescale_partial", issued, ticks=OUTPUTS // SCAN)
            slots_ready[slot] = issued
        read = cal.add("result", OUTPUTS * 4, "fp32_return", matrix)
        outputs.append(cal.add("normalize", 0, "rmsnorm", read, ticks=3))
    cal.add("normalize", 0, "row_ready", *outputs, ticks=1)
    result = cal.simulate("fifo")
    return dict(ticks=result["finish"], peak=source_peak, rhs=weights_bytes,
                prepared=scans, cache=cached, slots=slots, rhs_load=transferred_rhs if cold else 0)


def schedules(choices):
    result = {}
    for name, (cold, prepare, rescale, compact_rhs) in PROFILES.items():
        rows = []
        for mask in choices:
            alternatives = [flow(mask, cold, prepare, rescale, compact_rhs, cached, slots)
                            for cached in (False, True) for slots in (1, 2)]
            rows.append(min((r for r in alternatives if r is not None),
                            key=lambda r: (r["ticks"], r["peak"], r["rhs"])))
        result[name] = rows
    return result


def compare(rows, timing, masks, contract):
    valid = np.stack([r["error"]["rms"] <= 1 / 128 for r in rows])
    if contract == "contrast":
        valid &= np.stack([r["error"]["contrast"] <= 1 / 16 for r in rows])
    calls = [r["call"] for r in rows]
    held = np.array([call != min(calls) for call in calls])
    choices = sorted(range(len(masks)), key=lambda i: (timing[i]["ticks"], timing[i]["peak"], timing[i]["rhs"], i))
    common = next(i for i in choices if valid[:, i].all())
    frozen = next(i for i in choices if valid[~held, i].all())
    oracle = [next(i for i in choices if acceptable[i]) for acceptable in valid]
    # The oracle and fixed controls use the same physical format and
    # layout menu. No capture label enters timed preparation itself.
    return dict(common=common, frozen=frozen, frozen_held_failed=int(np.count_nonzero(~valid[held, frozen])),
                fixed=timing[common], all_wide=timing[next(i for i, mask in enumerate(masks) if not any(mask))],
                frozen_service=timing[frozen],
                oracle=[dict(mask=i, call=call, **timing[i]) for i, call in zip(oracle, calls, strict=True)],
                eligible=valid.sum(axis=1).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    payloads = files(spec)
    masks = menu()
    choices = np.array(masks, dtype=np.bool_)
    profiles = schedules(masks)
    layers = {}
    static_weights = {}
    for layer, call in spec["pairs"]:
        if layer not in static_weights:
            raw_weights, raw_unit = wan_weights(payloads[f"{spec['weights']}/layer{layer:03d}-weights.npz"], OUTPUTS)
            static_weights[layer] = raw_weights, raw_unit, fp8_weights(raw_weights, raw_unit)
        raw_weights, raw_unit, (weights, unit) = static_weights[layer]
        for pair, location, source in wan_sources(payloads[f"{spec['capture']}/samples/call-{call:04d}.npz"], spec["positions"]):
            error = error_table(*products(source, weights, unit), choices, inherited_w8(source, raw_weights, raw_unit))
            layers.setdefault(layer, []).append(dict(call=call, pair=pair, location=location, error=error))
    results = {}
    for layer, rows in layers.items():
        results[layer] = {profile: {c: compare(rows, service, masks, c)
                                    for c in ("rms", "contrast")} for profile, service in profiles.items()}
    args.output.write_text(json.dumps(dict(protocol_sha256=sha256(protocol).hexdigest(),
                                          masks=masks, layers=results,
                                          weight_checks=[dict(layer=layer, call=row["call"], pair=row["pair"],
                                                              location=row["location"],
                                                              rms=row["error"]["inherited_rms"],
                                                              contrast=row["error"]["inherited_contrast"],
                                                              any_candidate_rms=bool(row["error"]["acceptable_w8_rms"].any()),
                                                              any_candidate_joint=bool((row["error"]["acceptable_w8_rms"]
                                                                                        & row["error"]["acceptable_w8_contrast"]).any()))
                                                         for layer, cases in layers.items() for row in cases]),
                                      separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
