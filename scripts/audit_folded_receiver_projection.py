"""Determine whether source-side receiver projections can commit by the wide deadline."""

import argparse
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

from audit_protected_metadata_link import calendar, commit, place
from folded_receiver_projection import (
    compile_probe, dot, fixed_coefficients, guard, one_ratio_guard, residual_weights,
)
from learned_gemm_causal_scales import PROTOCOL, captured, compile_kernel, gram, spectral_cap, tail_kernel
from learned_operand_link import decisions, feed_calendar, scheduled
from learned_paired_prefix import sources
from learned_protected_cohorts import releases
from ltx_resident_context_replay import ROOT, parent
from paired_convolution_lowering import im2col, transformed
from paired_prefix_bound import pair_energy, prefix_dyadic, prefix_encloses, scaled, subtract
from parametric_receiver_admission import budget_coefficients, covered
from protected_metadata_link import Phase
from receiver_spectral_information import spectral_window


REPORTS = ROOT / "reports/statistics"
PREFIX = 512
RANKS = (1, 2, 4, 8)
TOLERANCES = (32, 64, 128)


def dominates(upper, lower):
    a, b, c = subtract(upper, lower)
    return a >= 0 and c >= 0 and b * b <= 4 * a * c



def bounded_probes(full, bias, inputs, records):
    result = []
    for mode, rank in (("lane", 1), ("signed", 4), ("signed", 8)):
        exact = compile_probe(full, bias, rank, mode)
        exact_points = tuple(exact.observe_source(row) for row in inputs)
        for bits in (4, 8, 12, 16):
            probe, exponent, error = fixed_coefficients(exact, bits)
            scale = 1 << exponent
            points = tuple(probe.observe_source(x) for x in inputs)
            deviations = tuple(subtract(y, scaled(z, scale)) for y, z in zip(exact_points, points, strict=True))
            energy = tuple(dot(x, x) + 1 for x in inputs)
            peaks = tuple(sum(len(x[start:start + 128]) * max(map(abs, x[start:start + 128]))**2
                              for start in range(0, len(x), 128)) + 1 for x in inputs)
            amplitude = max(abs(b) + sum(abs(w * x) for w, x in zip(row, values, strict=True))
                            for row, b in zip(probe.folded, probe.offset, strict=True) for values in inputs)
            verdicts = []
            for record in records:
                left, right = record["left"], record["right"]
                floor = scaled(pair_energy(points[left], points[right]), scale**2)
                actual_projection_error = pair_energy(deviations[left], deviations[right])
                pressure = (probe.size * record["upper_error"], 0, 0)
                outcomes = {}
                for source, field in ((energy, "energy"), (peaks, "peaks")):
                    discrepancy = scaled((source[right], 0, source[left]), 2 * error)
                    assert dominates(discrepancy, actual_projection_error)
                    for divisor, sign in product(TOLERANCES, (-1, 1)):
                        low, high = min(0, sign), max(0, sign)
                        enclosure = prefix_encloses(floor, discrepancy, pressure, divisor, low, high)
                        integer = any(prefix_dyadic(floor, discrepancy, pressure, divisor, low, high, theta,
                                                   payload_bits=30) for theta in (4, 16, 64, 256))
                        direct = {str(ratio): one_ratio_guard(floor, discrepancy, pressure, divisor, sign,
                                                               ratio, 1)
                                  for ratio in (1, 4, 16)}
                        assert not integer or enclosure
                        assert not any(direct.values()) or enclosure
                        assert not enclosure or record["eligible"][f"{divisor}/{sign}"]["oracle"]
                        outcomes[f"{field}/{divisor}/{sign}"] = dict(exact=enclosure, fixed30=integer,
                                                                    single_ratio=direct)
                verdicts.append(outcomes)
            result.append(dict(mode=mode, rank=rank, bits=bits, shift=exponent,
                               accumulator_bits=1 + amplitude.bit_length(), residual_frobenius_squared=error,
                               rows=verdicts))
    return result


def cases():
    archived, parent_sha = parent(REPORTS / "2026-12-17-protected-cohort-schedule", "report.json.gz")
    protocol = PROTOCOL.read_bytes()
    assert archived["source"]["protocol"] == sha256(protocol).hexdigest()
    weights, inputs, bias, _, source = captured(json.loads(protocol))
    full = compile_kernel(weights, "lane")
    suffix = tail_kernel(full, 2)
    raw = sources(inputs, bias, full, suffix, 2, 22)
    prior = archived["source"]["pairs"]
    assert len(raw) == len(prior) == 48
    records = []
    for pair in prior:
        left, right = (raw[pair[key]] for key in ("left", "right"))
        refer = pair_energy(left["reference"], right["reference"])
        assert tuple(pair["reference"]) == refer
        error_energy = dot(right["errors"], right["errors"])
        assert pair["error_bound"][0] >= error_energy
        verdict = {}
        for divisor, side in product(TOLERANCES, (-1, 1)):
            low, high = min(0, side), max(0, side)
            old = next(v for v in pair["verdicts"]
                       if (v["low"], v["high"], v["divisor"]) == (low, high, divisor))
            oracle = covered((budget_coefficients(refer, (error_energy, 0, 0), divisor),), low, high)
            assert old["oracle"] == oracle
            verdict[f"{divisor}/{side}"] = dict(oracle=oracle, late=old["accepted"])
        records.append(dict(left=pair["left"], right=pair["right"], reference=refer, eligible=verdict,
                            actual_error=error_energy, upper_error=pair["error_bound"][0]))
    caps = {record["upper_error"] // dot(raw[record["right"]]["residual"], raw[record["right"]]["residual"])
            for record in records if any(raw[record["right"]]["residual"])}
    assert len(caps) == 1
    cap, = caps
    measurements = []
    for mode, rank in product(("lane", "signed"), RANKS):
        probe = compile_probe(full.matrix, bias, rank, mode)
        residual = residual_weights(full.matrix, probe, PREFIX)
        covariance = gram(tuple(zip(*residual, strict=True)))
        complement = spectral_window(covariance, spectral_cap(covariance))["upper"]
        decoded = tuple(probe.observe_source(x) for x in inputs)
        assert all(probe.observe_output(row["reference"]) == projected ==
                   probe.observe_source(row["input"], PREFIX, probe.observe_output(row["anchor"]))
                   for row, projected in zip(raw, decoded, strict=True))
        bounds = []
        runtime_signed_bits = 0
        coefficient_bits = 1 + max(abs(v).bit_length() for row in probe.folded for v in row)
        for record in records:
            right = raw[record["right"]]
            left_projection, right_projection = decoded[record["left"]], decoded[record["right"]]
            assert dominates(scaled(record["reference"], probe.size),
                             pair_energy(left_projection, right_projection))
            error = probe.observe_source(right["residual"], PREFIX, (0,) * rank)
            assert error == probe.observe_output(right["errors"])
            residual_energy = dot(right["residual"], right["residual"])
            verdicts = {}
            for divisor, side in product(TOLERANCES, (-1, 1)):
                label = f"{divisor}/{side}"
                baseline, _ = guard(left_projection, right_projection, error, residual_energy,
                                    cap, None, probe.size, divisor, side)
                improved, bound = guard(left_projection, right_projection, error, residual_energy,
                                        cap, complement, probe.size, divisor, side)
                assert bound >= probe.size**2 * record["actual_error"]
                assert not baseline or improved
                assert not improved or record["eligible"][label]["oracle"]
                verdicts[label] = dict(floor_only=baseline, complement=improved)
            for x in (inputs[record["left"]], inputs[record["right"]]):
                # Triangle bound on each ordered accumulation covers every partial.
                for row, b in zip(probe.folded, probe.offset, strict=True):
                    magnitude = abs(b) + sum(abs(a * c) for a, c in zip(row, x, strict=True))
                    runtime_signed_bits = max(runtime_signed_bits, 1 + magnitude.bit_length())
            bounds.append(dict(verdicts=verdicts, error=error, left=left_projection, right=right_projection))
        measurements.append(dict(mode=mode, rank=rank, size=probe.size, coefficient_bits=coefficient_bits,
                                 accumulator_bits=runtime_signed_bits, complement=complement, rows=bounds))
    return dict(parent=parent_sha, layer=source["layer"], records=records, measurements=measurements,
                bounded=bounded_probes(full.matrix, bias, inputs, records))


def source_tasks(cal, row, rank, hybrid, residual):
    """Release projection work as the source supplies original BF16 halves."""
    pending = []
    for target in (row - 1, row):
        blocks = range(2, 3) if hybrid else range(3)
        for block in blocks:
            pending.extend((stamp, rank * 128) for stamp in cal["release"][target, block])
        if hybrid:
            prefix_ready = cal["ready"][target, 1][1] + cal["matrix_ticks"] + 1
            pending.append((prefix_ready, 128))
    tail_ready = cal["release"][row, 2][1] + 2
    pending.append((tail_ready, 256 * (1 + rank * residual)))
    return pending


def ready(tasks, rate, cost):
    work = 0
    for stamp, length in sorted(tasks):
        work = max(work, stamp * rate) + length
    return -(-work // rate) + cost


def transport(numerical):
    profiles = []
    for arrival, bandwidth, matrix in product(("resident", "split"), (128, 256), (1, 4)):
        baseline = feed_calendar(releases(4, arrival), bandwidth, matrix, False)
        baseline["matrix_ticks"] = matrix
        old_stamps = decisions(baseline, 128, 4, 2, 1)
        operands, keys = scheduled(baseline, [False] * 4, old_stamps)
        spec = calendar(operands, bandwidth)

        @lru_cache(maxsize=None)
        def attempt(i, stamp):
            op = operands[i]
            schedule, _ = place(spec, (Phase(1, stamp, op.first_issue),))
            if schedule is None:
                return dict(report=None, packed=None)
            slots, wide = schedule
            arrived = slots[0][-1][0] + 1
            return dict(report=arrived, packed=commit(spec, wide, i, op, arrived))

        for i, operand in enumerate(operands):
            if not operand.eligible:
                continue
            row = keys[i][0]
            eligible = list(range(row // 2, 48, 4))
            original = attempt(i, old_stamps[row])
            old_count = sum(numerical["records"][j]["eligible"]["64/1"]["late"] for j in eligible)
            first_raw_tail = baseline["release"][row, 2][1]
            for measurement, (hybrid, residual, rate, cost) in product(
                    numerical["measurements"], product((False, True), (False, True), (128, 512), (1, 4))):
                rank = measurement["rank"]
                tasks = source_tasks(baseline, row, rank, hybrid, residual)
                arrive = ready(tasks, rate, cost)
                report = attempt(i, arrive)
                method = "complement" if residual else "floor_only"
                admitted = sum(measurement["rows"][j]["verdicts"]["64/1"][method] for j in eligible)
                new_only = sum(measurement["rows"][j]["verdicts"]["64/1"][method] and
                               not (original["packed"] and numerical["records"][j]["eligible"]["64/1"]["late"])
                               for j in eligible) if report["packed"] else 0
                profiles.append(dict(arrivals=arrival, bandwidth=bandwidth, matrix=matrix, row=row, hybrid=hybrid,
                                     residual=residual, rank=rank, mode=measurement["mode"], rate=rate, guard=cost,
                                     observed_at=arrive, raw_tail_ready=first_raw_tail, original_ready=old_stamps[row],
                                     deadline=operand.first_issue, observation_ops=sum(work for _, work in tasks),
                                     eligible=admitted, committed=admitted if report["packed"] else 0,
                                     old_committed=old_count if original["packed"] else 0,
                                     added=new_only, report=report))
            for measurement, (field, rate, cost, ratio) in product(
                    numerical["bounded"], product(("energy", "peaks"), (128, 512), (1, 4), (None, 4, 16))):
                rank = measurement["rank"]
                tasks = source_tasks(baseline, row, rank + 1, False, False)
                arrive = ready(tasks, rate, cost)
                report = attempt(i, arrive)
                method = f"{field}/64/1"
                decisions_by_pair = (measurement["rows"][j][method] for j in eligible)
                masks = tuple(row["fixed30"] if ratio is None else row["single_ratio"][str(ratio)]
                              for row in decisions_by_pair)
                admitted = sum(masks)
                new_only = sum(decision and
                               not (original["packed"] and numerical["records"][j]["eligible"]["64/1"]["late"])
                               for j, decision in zip(eligible, masks, strict=True)) if report["packed"] else 0
                profiles.append(dict(arrivals=arrival, bandwidth=bandwidth, matrix=matrix, row=row,
                                     bounded=measurement["bits"], field=field, rank=rank, ratio=ratio,
                                     mode=measurement["mode"], rate=rate, guard=cost, observed_at=arrive,
                                     raw_tail_ready=first_raw_tail, original_ready=old_stamps[row],
                                     deadline=operand.first_issue, observation_ops=sum(work for _, work in tasks),
                                     eligible=admitted, committed=admitted if report["packed"] else 0,
                                     old_committed=old_count if original["packed"] else 0,
                                     added=new_only, report=report))
        attempt.cache_clear()
    return profiles


def convolution_controls():
    rng = Random(35117)
    cases = []
    for _ in range(96):
        kernel = tuple(tuple(rng.randint(-5, 5) for _ in range(3)) for _ in range(3))
        samples = [tuple(rng.randint(-19, 19) for _ in range(16)) for _ in range(2)]

        def patch(values):
            return tuple(values[i:i + 4] for i in range(0, 16, 4))

        column = [im2col(patch(tuple(int(j == i) for j in range(16))), kernel) for i in range(16)]
        weights = tuple(zip(*column, strict=True))
        probe = compile_probe(weights, (0,) * 4, 2, "signed")
        for source in samples:
            assert probe.observe_source(source) == probe.observe_output(im2col(patch(source), kernel))
            assert probe.observe_source(source) == probe.observe_output(transformed(patch(source), kernel))
        early = [probe.observe_output(im2col(patch(source), kernel)) for source in samples]
        late = [probe.observe_output(transformed(patch(source), kernel, step=4)) for source in samples]
        cases.append(dict(early=early, transformed_rounding=late))
    assert any(row["early"] != row["transformed_rounding"] for row in cases)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    numerical = cases()
    report = dict(numerical=numerical, schedule=transport(numerical), convolution=convolution_controls())
    args.output.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(report, sort_keys=True, allow_nan=False).encode()
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(len(report["schedule"]), "ordered GEMM profiles and", len(report["convolution"]),
          "paired convolution operator controls.")


if __name__ == "__main__":
    main()
