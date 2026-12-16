"""Match a fused direct stencil and pruned Winograd at one observed output."""

import argparse
from fractions import Fraction
import gzip
from itertools import product
import json
from pathlib import Path

from conv_budgeted_issues import G2, matrix_transform, round_group, weights
from conv_credit_cycle_bound import encode, solve
from conv_fused_contrast import PROTOCOL as FUSED_PROTOCOL
from conv_fused_contrast import READOUTS, emit_contrast, fp32, inputs as fused_inputs
from conv_fused_contrast import live_planes, projection
from conv_lattice_promotion import raw_integer, source_arrays
from conv_lend_link_slots import evaluate
from conv_lend_period_witness import find
from conv_link_event_program import Program, WinogradTail, compile_tile
from conv_receiver_schedule import ROOT, frozen, inputs as schedule_inputs
from conv_supported_release_service import plane_order
from lowbit_convolution_vector_contract import BT


PROTOCOL = ROOT / "data/conv-matched-fusion-20261216/protocol.json"


def cases():
    study = json.loads(PROTOCOL.read_bytes())
    frozen(FUSED_PROTOCOL.relative_to(ROOT), study["fused_protocol_sha256"])
    spec, link, rates, _ = schedule_inputs()
    raw = [(label, saved, outputs) for label, _, saved, _, outputs, _, _, _, _ in fused_inputs()]
    return study, spec, link, rates, raw


def exact_spatial(activations, filters, outputs):
    channels = len(activations)
    return [[sum(activations[c][(y + i) * 4 + x + j] * filters[o * channels + c][3 * i + j]
                 for c, i, j in product(range(channels), range(3), range(3)))
             for y, x in product(range(2), repeat=2)] for o in range(outputs)]


def stencil_row(w):
    return w[0], w[1] - w[0], w[2] - w[1], -w[2]


def fused_stencil(activations, filters, outputs):
    channels = len(activations)
    return [[sum(activations[c][(y + i) * 4 + j] * stencil_row(filters[o * channels + c][3 * i:3 * i + 3])[j]
                 for c, i, j in product(range(channels), range(3), range(4)))
             for y in range(2)] for o in range(outputs)]


def winograd_contrast(activations, filters, outputs):
    channels = len(activations)
    prepared = [matrix_transform(BT, [tile[j:j + 4] for j in range(0, 16, 4)]) for tile in activations]
    kernels = [matrix_transform(G2, [f[j:j + 3] for j in range(0, 9, 3)]) for f in filters]
    query = projection(READOUTS["horizontal"])
    live = live_planes(READOUTS["horizontal"])
    needed = {p: [tile[p // 4][p % 4] for tile in prepared] for p in live}
    result = []
    for o in range(outputs):
        accum = {p: sum(q * kernels[o * channels + c][p // 4][p % 4]
                        for c, q in enumerate(needed[p])) for p in live}
        x = [sum(row[p] * accum[p] for p in live) for row in query]
        assert all(value % 4 == 0 for value in x)
        result.append([value // 4 for value in x])
    return result, needed


def common_quantize(activations, bits, unit):
    pooled = [v for tile in activations for v in tile]
    header, residual = round_group(pooled, bits)
    step = 1 << (header - unit)
    codes = [(a + e) // step for a, e in zip(pooled, residual, strict=True)]
    assert all(a + e == c * step for a, e, c in zip(pooled, residual, codes, strict=True))
    return [codes[i:i + 16] for i in range(0, len(codes), 16)], step


def bf16_integer(value):
    x = abs(value)
    return x % (1 << max(0, x.bit_length() - 8)) == 0


def compare_values(raw, prior, outputs, channels, study):
    inputs = [[raw_integer(word) << 15 for word in tile] for tile in source_arrays(raw[:8 * channels])]
    filters = weights(channels, outputs, prior["family"])
    spatial = exact_spatial(inputs, filters, outputs)
    original = [[row[0] - row[1], row[2] - row[3]] for row in spatial]
    direct = fused_stencil(inputs, filters, outputs)
    wino, _ = winograd_contrast(inputs, filters, outputs)
    assert original == direct == wino
    codes, step = common_quantize(inputs, study["common_source_bits"], study["unit_exponent"])
    q_direct = fused_stencil(codes, filters, outputs)
    q_wino, prepared = winograd_contrast(codes, filters, outputs)
    assert q_direct == q_wino
    stats = dict(peak={i: max(map(abs, values)) for i, values in prepared.items()},
                 bf16_exact={i: all(map(bf16_integer, values)) for i, values in prepared.items()})
    amplitude = max(1 << -study["unit_exponent"], *(abs(v) for row in spatial for v in row))
    error = max(abs(q * step - x) for a, b in zip(q_direct, original, strict=True)
                for q, x in zip(a, b, strict=True))
    unit = study["unit_exponent"]
    full_float = [[fp32(fp32(row[i], unit) - fp32(row[i + 1], unit), unit) for i in (0, 2)] for row in spatial]
    fused_float = [[fp32(value, unit) for value in row] for row in direct]
    return dict(key=prior["key"], family=prior["family"], channels=channels, exact=original,
                narrow_coefficients=q_direct, step=step, amplitude=amplitude, error=error,
                full_float=full_float, fused_float=fused_float, **stats)


def shape_plan(channels, mode):
    if mode == "direct":
        remaining = 12 * channels
        chunks = [min(256, remaining - offset) for offset in range(0, remaining, 256)]
        durations = [(size + 127) // 128 for size in chunks]
        n = len(durations)
        return {"plans": {"joint": {"duration": durations * 2, "jobs": [], "targets": [n - 1, 2 * n - 1]}}}
    return {"plans": {"winograd": {"duration": [(channels + 127) // 128] * 16,
                                    "jobs": [], "targets": list(range(16))}}}


def compiled(setup, spec, link):
    mode = setup["mode"]
    tail = None
    if mode != "direct":
        live = set(live_planes(READOUTS["horizontal"]))
        order = tuple(p for p in plane_order("site_first") if p in live)
        tail = WinogradTail(order=order, slots=14, output_count=2, emit=emit_contrast)
    row = shape_plan(setup["channels"], mode)
    program = Program()
    for _ in range(spec["tile_count"]):
        compile_tile(program, row, mode, setup["result_bytes"] // 512, setup["rate"], link,
                     winograd_tail=tail, direct_outputs=2)
        program.tile_boundaries.append(len(program.events))
    return program


def settings(study, rates, link):
    for channels, mode, rate, capacity in product(study["channels"], study["paths"], study["rate_ids"], link["result_bytes"]):
        yield dict(channels=channels, mode=mode, rate=rates[rate], rate_id=rate, result_bytes=capacity)


def schedule(setup, spec, link):
    p = compiled(setup, spec, link)
    ticks = spec["token_ticks"]
    pattern = spec["tiles_per_input_pattern"]
    cycle = solve(p, pattern, ticks)
    lower = max(Fraction(*cycle["relaxed"]), cycle["shared_work"])
    schedules = {}
    for calendar in spec["calendars"]:
        ends, _, _ = evaluate(p, calendar, ticks, lending=True)
        witness = find(p, ends, spec, calendar)
        upper = Fraction(witness["period"], witness["patterns"]) if witness is not None else None
        assert upper is None or lower <= upper
        schedules[calendar] = dict(lower=encode(lower), upper=encode(upper) if upper is not None else None,
                                   witness=witness, final=ends[p.faces[-1][-1]])
    return dict(setup=setup, cycle=cycle, schedules=schedules)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arg = parser.parse_args()
    study, spec, link, rates, raw = cases()
    values = [compare_values(tile, prior, outputs, channels, study)
              for _, saved, outputs in raw for tile, prior in saved for channels in study["channels"]]
    timing = [schedule(setup, spec, link) for setup in settings(study, rates, link)]
    arg.output.mkdir(parents=True, exist_ok=False)
    (arg.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps({"values": values, "timing": timing}, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"numerical_cases": len(values), "timed_graphs": len(timing)}), flush=True)


if __name__ == "__main__":
    main()
