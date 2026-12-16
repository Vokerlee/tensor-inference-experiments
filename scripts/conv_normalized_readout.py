"""Replay local convolution omissions with an inserted common RMS denominator."""

import argparse
from collections import Counter
from decimal import Decimal, localcontext
from functools import cache
import gzip
import io
from itertools import groupby
import json
from pathlib import Path
from zipfile import ZipFile

from audit_conv_budgeted_issues import block_inputs
from audit_conv_causal_omission import reduce_pair, round_p24
from conv_receiver_energy import ROOT, inputs, pinned


PROTOCOL = ROOT / "data/conv-normalized-readout-20261216/protocol.json"
REPORTS = Path("reports/statistics")


def records(name, digest):
    content = pinned(REPORTS / f"2026-12-16-conv-{name}" / "evidence.zip", digest)
    with ZipFile(io.BytesIO(content)) as archive:
        return json.loads(gzip.decompress(archive.read("summary.json.gz")))["cases"]


def capture_key(record):
    return tuple(record["key"]), record["family"]


def readout_key(record):
    return record["mode"], record["region"], record["join"]


def energy_test(reference, candidate, sign, epsilon, tolerances):
    numerator = reduce_pair(reference, sign)
    assert numerator == reduce_pair(candidate, sign)
    exact_mass = sum(x*x for x in reference) + epsilon
    approximate_mass = sum(x*x for x in candidate) + epsilon
    # Independently reconstruct the difference using only pair sums
    # in the subspace discarded by the linear numerator.
    ref_hidden = reduce_pair(reference, -sign)
    omitted_hidden = reduce_pair(candidate, -sign)
    assert 2*(exact_mass-approximate_mass) == sum(
        (a-b)*(a+b) for a, b in zip(ref_hidden, omitted_hidden, strict=True))
    with localcontext() as context:
        context.prec = 70
        numerator_is_zero = not any(numerator)
        ratio = (Decimal(exact_mass) / Decimal(approximate_mass)).sqrt()
        relative = Decimal(0) if numerator_is_zero else abs(ratio-1)
        passed = [k for k in tolerances if numerator_is_zero or
                  (k-1)**2 * approximate_mass <= k*k * exact_mass <= (k+1)**2 * approximate_mass]
        assert passed == [k for k in tolerances if relative <= Decimal(1)/k]
    return dict(exact=numerator_is_zero or exact_mass == approximate_mass,
                same_vector=reference == candidate, zero_numerator=numerator_is_zero,
                tolerance=passed, relative=float(relative))


def packets_for(raw, outputs, family, mode):
    packets = list(block_inputs(raw, outputs, family, mode))
    gains = [packet[2] for packet in packets]
    vectors = [[2*gain*sum(x*w for x, w in zip(row, kernel, strict=True))
                for kernel in weights for gain in sites] for row, weights, sites in packets]
    return gains, vectors


def local_replay(record, gains, allowed, sign):
    order = range(len(gains))
    if record["order"] == "defer":
        order = sorted(order, key=lambda i: -sum(abs(a+sign*b)
                       for a, b in zip(gains[i][::2], gains[i][1::2], strict=True)))
    time = end = record["start"]
    latency, gap = record["rate"]
    skipped = []
    for i in order:
        if i in allowed and all(not gain or ready <= time for gain, ready in
                                zip(gains[i], record["site_ready"], strict=True)):
            skipped.append(i)
            time += 1
            end = max(end, time)
        else:
            end = max(end, time+latency)
            time += gap
    return end, skipped


def control_checks():
    # A common-mode shift leaves the contrast unchanged and changes RMS.
    example = energy_test([3, 1], [2, 0], -1, 2, [32, 64, 256])
    assert not example["exact"] and example["relative"] > 0.4
    # Different vectors can also have the same energy under a reflection.
    reflection = energy_test([3, 1], [-1, -3], -1, 2, [32, 64, 256])
    assert reflection["exact"] and not reflection["same_vector"]
    zero = energy_test([3, 3], [1, 1], -1, 2, [32, 64, 256])
    assert zero["zero_numerator"] and zero["exact"]


def analyze(cfg):
    control_checks()
    _, native, old, raw = inputs()
    references = {capture_key(row): row["reference"] for row in old
                  if row["path"] == "im2col" and row["bits"] == 8}
    observed = {capture_key(row): row["observations"] for row in
                records("ingress-mass", cfg["observation_sha256"])}
    schedules = records("local-cutoff", cfg["schedule_sha256"])
    assert len(schedules) == cfg["expected_configurations"]
    counts, unique, samples = {}, {}, {}
    for key, group in groupby(schedules, capture_key):
        source, family = key
        reference = references[key]
        epsilon = len(reference) << (cfg["epsilon_exponent"] - 2*cfg["activation_unit_exponent"])
        packets = {mode: packets_for(raw[source], native["active_outputs"], family, mode)
                   for mode in ("im2col", "winograd")}
        for _, terms in packets.values():
            assert list(map(sum, zip(*terms, strict=True))) == reference
        views = {(o["bits"], readout_key(view)): view for o in observed[key]
                 if o["policy"] == "streamed" for view in o["views"]}

        @cache
        def replay(mode, region, join, cut, mask, dropped):
            bias = [0 if region == "relu" else -reference[4*(i//4)+1]
                    for i in range(len(reference))]
            terms = packets[mode][1]
            true = [max(0, x+b) for x, b in zip(reference, bias, strict=True)]
            difference = [sum(terms[j][i] for j in dropped) for i in range(len(reference))]
            partial = [x+b-d for x, b, d in zip(reference, bias, difference, strict=True)]
            touched = [any(packets[mode][0][j][i%4] for j in dropped)
                       for i in range(len(reference))]
            assert all(not flag or state in (0, 1) for flag, state in zip(touched, mask, strict=True))
            approx = [x*state if flag else max(0, x)
                      for x, flag, state in zip(partial, touched, mask, strict=True)]
            if cut == "per_coordinate":
                true = list(map(round_p24, true))
                approx = list(map(round_p24, approx))
            verdict = energy_test(true, approx, 1 if join == "sum" else -1, epsilon,
                                  cfg["relative_tolerance_denominators"])
            group = "/".join((mode, region, join, cut))
            if dropped:
                counters = unique.setdefault(group, Counter())
                counters["distinct_omissions"] += 1
                counters["exact"] += verdict["exact"]
                counters["same_vector"] += verdict["same_vector"]
            return verdict

        for record in group:
            mode, region, join = readout_key(record)
            cut = record["cut"]
            view = views[record["bits"], (mode, region, join)]
            mask = tuple(view["sealed"])
            gains = packets[mode][0]
            allowed = view["omissions"][cut]
            structural = {j for j in allowed
                          if all(not gains[j][i%4] or state == 0 for i, state in enumerate(mask))}
            sign = 1 if join == "sum" else -1
            timing = record["timings"]
            end, old_drops = local_replay(record, gains, allowed, sign)
            assert (end, old_drops) == (timing["local"]["done"], timing["local"]["skipped"])
            new_end, new_drops = local_replay(record, gains, structural, sign)
            group_name = "/".join((mode, region, join, cut))
            counters = counts.setdefault(group_name, Counter())
            counters["configurations"] += 1
            if not old_drops and not new_drops:
                continue
            new = replay(mode, region, join, cut, mask, tuple(sorted(new_drops)))
            assert new["same_vector"] and new["exact"]
            if new_drops:
                counters["structural_omits"] += 1
                counters["structural_time_win"] += new_end < timing["baseline"]
            if not old_drops:
                continue
            former = replay(mode, region, join, cut, mask, tuple(sorted(old_drops)))
            counters["legacy_omits"] += 1
            counters["legacy_exact"] += former["exact"]
            counters["legacy_same_vector"] += former["same_vector"]
            for k in former["tolerance"]:
                counters[f"legacy_within_1/{k}"] += 1
            if former["relative"] > samples.get(group_name, {}).get("relative", -1):
                samples[group_name] = dict(record=record, **former, structural_done=new_end,
                                           structural_skips=new_drops)
    assert sum(c["configurations"] for c in counts.values()) == cfg["expected_configurations"]
    return dict(counts=counts, unique=unique, examples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    target.mkdir(parents=True, exist_ok=True)
    result = analyze(json.loads(PROTOCOL.read_bytes()))
    (target / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ("counts", "unique")}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
