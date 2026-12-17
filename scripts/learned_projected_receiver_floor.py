"""Separate receiver denominator and numerator limitations on frozen learned data."""

from itertools import product
import json
from pathlib import Path

from learned_gemm_causal_scales import PROTOCOL, captured, compile_kernel, tail_kernel
from learned_paired_prefix import choose_lanes, sources
from ltx_resident_context_replay import parent
from paired_prefix_bound import pair_energy, scaled, subtract
from rank_one_receiver_error import comparison, compile_direction, preprocess, row_inputs
from projected_receiver_floor import (
    LEVELS, affine_floor, conditioned, loewner_upper, ratio, supports,
)


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-17-paired-prefix-bound"
COUNTS = (4, 8, 16)
SECTORS = ((-1, 0), (0, 1), (-1, -1))
RELATIVE = (32, 64, 128)
REFERENCE_COEFFICIENT = (4, 5)
KEYS = ("anchor", "reference", "tail", "errors")


def subset(values, lanes):
    return [values[index] for index in lanes]


def measured_pair(left, right, captured_pair, lanes):
    frame = captured_pair["energy"]
    raw = {name: pair_energy(left[name], right[name]) for name in KEYS}
    assert raw == {name: tuple(frame[key]) for name, key in
                   (("anchor", "anchor"), ("reference", "reference"),
                    ("tail", "exact_tail"), ("errors", "exact_error"))}
    error = tuple(frame["tight_error_bound"])
    tail = tuple(frame["tight_tail_bound"])
    assert loewner_upper(raw["errors"], error) and loewner_upper(raw["tail"], tail)
    probes = {}
    for count, positions in lanes.items():
        local = {name: pair_energy(subset(left[name], positions), subset(right[name], positions)) for name in KEYS}
        assert local["reference"] == tuple(frame["probes"][str(count)])
        assert all(loewner_upper(value, raw[name]) for name, value in local.items())
        probes[count] = local
    return dict(raw=raw, tail=tail, error=error, probes=probes)


def measured_source():
    saved, identity = parent(PARENT, "report.json.gz")
    weights, inputs, bias, _, source = captured(json.loads(PROTOCOL.read_bytes()))
    assert source["selected"] == saved["gemm"]["selected"]
    assert source["layer"] == saved["gemm"]["layer"] and len(inputs) == 48
    captured_case = next(row for row in saved["gemm"]["cases"] if row["prefix"] == 2)
    full = compile_kernel(weights, "lane")
    sliced = tail_kernel(full, 2)
    outputs = sources(inputs, bias, full, sliced, 2, captured_case["width"])
    lanes = {count: choose_lanes(full, count) for count in COUNTS}
    assert all(list(value) == saved["gemm"]["lanes"][str(count)] for count, value in lanes.items())
    assert set(lanes[4]) <= set(lanes[8]) <= set(lanes[16])
    measured = []
    for row in captured_case["pairs"]:
        left, right = (outputs[row[key]] for key in ("left", "right"))
        assert [list(item["exponents"]) for item in (left, right)] == row["exponents"]
        measured.append(dict(left=row["left"], right=row["right"], pairing=row["pairing"],
                             **measured_pair(left, right, row, lanes)))
    return identity, measured, sliced.matrix, outputs


def switch_mask(terms, mask):
    left, right = mask
    a, b, c = terms
    return a if right else 0, b if left and right else 0, c if left else 0


def combine(terms):
    return tuple(map(sum, zip(*terms, strict=True)))


def combine_pair(rows):
    assert set(rows[0]["probes"]) == set(rows[1]["probes"])
    return dict(raw={key: combine(item["raw"][key] for item in rows) for key in KEYS},
                tail=combine(item["tail"] for item in rows), error=combine(item["error"] for item in rows),
                probes={count: {key: combine(item["probes"][count][key] for item in rows) for key in KEYS}
                        for count in COUNTS})


def floors(case):
    a, u = case["raw"]["anchor"], case["tail"]
    base = affine_floor(a, u, REFERENCE_COEFFICIENT)
    results = dict(baseline=base, tail_oracle=affine_floor(a, case["raw"]["tail"], REFERENCE_COEFFICIENT),
                   reference_oracle=(case["raw"]["reference"], 1))
    records = {key: (value,) for key, value in results.items()}
    prev = base
    for n, probe in case["probes"].items():
        gate = conditioned(a, u, probe, REFERENCE_COEFFICIENT)
        assert prev[1] == gate[1] and loewner_upper(prev[0], gate[0])
        assert loewner_upper(gate[0], scaled(case["raw"]["reference"], gate[1]))
        records[f"probe{n}"] = ((probe["reference"], 1),)
        records[f"orthogonal{n}"] = (gate,)
        records[f"menu{n}"] = tuple(conditioned(a, u, probe, eta) for eta in LEVELS)
        prev = gate
    return records


def gate_table(records, errors, exact, divisor, sector):
    accepted = {name: any(supports(candidate, errors, divisor, sector, bits=30) for candidate in menu)
                for name, menu in records.items()}
    accepted["error_oracle"] = supports(records["baseline"][0], exact, divisor, sector, bits=30)
    truth = supports(records["reference_oracle"][0], exact, divisor, sector)
    assert truth or not any(accepted.values())
    return dict(truth=truth, **accepted)


def mask_rows(cases, raw, masked_error):
    reference = combine_pair(raw)
    certificates = floors(reference)
    exact = combine(switch_mask(item["raw"]["errors"], mask) for item, mask in zip(raw, masked_error, strict=True))
    error = combine(switch_mask(item["error"], mask) for item, mask in zip(raw, masked_error, strict=True))
    assert loewner_upper(exact, error)
    return [dict(sector=sector, divisor=divisor,
                 methods=gate_table(certificates, error, exact, divisor, sector))
            for sector, divisor in cases]


def study():
    identity, pairs, _, _ = measured_source()
    cases = tuple(product(SECTORS, RELATIVE))
    results = []
    for pair in pairs:
        methods = floors(pair)
        results.append(dict(left=pair["left"], right=pair["right"], pairing=pair["pairing"], decisions=[
            dict(sector=sector, divisor=divisor,
                 methods=gate_table(methods, pair["error"], pair["raw"]["errors"], divisor, sector))
            for sector, divisor in cases]))
    groups = []
    for pairing in ("adjacent", "halves"):
        matched = [item for item in pairs if item["pairing"] == pairing]
        for offset in range(0, len(matched), 2):
            rows = matched[offset:offset + 2]
            masks = [dict(mask=mask, decisions=mask_rows(cases, rows, (mask[:2], mask[2:])))
                     for mask in product((False, True), repeat=4)]
            groups.append(dict(pairing=pairing, sources=[(row["left"], row["right"]) for row in rows], masks=masks))
    cap = ratio(sum(p["raw"]["errors"][2] + p["raw"]["errors"][0] for p in pairs),
                 sum(p["error"][2] + p["error"][0] for p in pairs))
    return dict(source=identity, pairs=results, groups=groups, exact_to_spectral_trace=cap)



def rank_one_study():
    identity, pairs, weight, outputs = measured_source()
    profile = preprocess(weight, compile_direction(weight))
    rows = []
    for pair in pairs:
        residuals = [outputs[pair[key]]["residual"] for key in ("left", "right")]
        data = row_inputs(weight, residuals, profile)
        assert data["exact"] == pair["raw"]["errors"]
        prepared = floors(pair)
        results = []
        for sector, divisor in product(SECTORS, RELATIVE):
            bounds = ((pair["error"], 1), *data["bounds"])
            modes = {}
            for label in ("baseline", "reference_oracle", "probe4", "probe8", "probe16",
                          "menu4", "menu8", "menu16"):
                modes[label] = any(comparison(floor, error, divisor, sector)
                                   for floor, error in product(prepared[label], bounds))
            truth = supports((pair["raw"]["reference"], 1), data["exact"], divisor, sector)
            assert truth or not any(modes.values())
            results.append(dict(sector=sector, divisor=divisor, modes=modes, truth=truth))
        rows.append(dict(left=pair["left"], right=pair["right"], pairing=pair["pairing"],
                         projections=data["projections"], results=results))
    return dict(source=identity, profile=profile, rows=rows)
