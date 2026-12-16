"""Compare paid reference-energy observations under a causal RMS guard."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from conv_budgeted_issues import weights
from conv_credit_cycle_bound import ROOT, encode
from conv_shared_join import cohort_inputs
from gemm_rms_periodic import numerics, schedule
from streamed_rms_receiver import certify, observed_moments


PROTOCOL = ROOT / "data/gemm-rms-wide-observation-20261216/protocol.json"
POLICIES = ("narrow_only", "prefix", "terminal")
PAIRS = [(narrow, observed) for narrow, observed in product(range(16), repeat=2) if observed & narrow == narrow]


def load_inputs(raw):
    spec = json.loads(raw)
    parent_input = (ROOT / spec["parent_protocol"]).read_bytes()
    assert sha256(parent_input).hexdigest() == spec["parent_protocol_sha256"]
    parent = json.loads(parent_input)
    evidence_path = ROOT / spec["parent_evidence"]
    assert sha256(evidence_path.read_bytes()).hexdigest() == spec["parent_evidence_sha256"]
    with ZipFile(evidence_path) as archive:
        old = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    assert old["protocol_sha256"] == spec["parent_protocol_sha256"]
    return spec, parent, old


def settings(spec, parent):
    for fee, frames in product(spec["observation_ticks"], parent["frame_slots"]):
        state = (spec["vector_ports"], spec["converter_slots"], frames)
        yield fee, state, dict(parent, service=dict(parent["service"], observation=fee))


def valid_sets(tiles, epsilon, k):
    moments = [observed_moments(tile) for tile in tiles]
    allowed = {policy: [] for policy in POLICIES}
    for number, (narrow, observed) in enumerate(PAIRS):
        energy, error = epsilon, 0
        prefix_ok = True
        for i, (reference, deltas) in enumerate(moments):
            bit = 1 << i
            if observed & bit:
                energy += reference
            if narrow & bit:
                error += deltas[-1][0]
                prefix_ok &= certify(error, 0, energy, k, False)
        terminal_ok = certify(error, 0, energy, k, False)
        if terminal_ok:
            allowed["terminal"].append(number)
        if prefix_ok:
            assert terminal_ok
            allowed["prefix"].append(number)
            if observed == narrow:
                allowed["narrow_only"].append(number)
    return allowed


def interval(rows, selection, calendar):
    lower = min(max(rows[i]["link"], Fraction(*rows[i]["ratio"])) for i in selection)
    options = []
    for i in selection:
        row = rows[i]
        witness = row["witness"][calendar]
        if witness is not None:
            period = Fraction(witness["period"], witness["patterns"])
            donors = (row["observed"] ^ row["mask"]).bit_count()
            options.append((period, donors, i))
    if not options:
        return dict(lower=encode(lower), attained=None, choice=None)
    best, _, choice = min(options)
    assert lower <= best
    return dict(lower=encode(lower), attained=encode(best), choice=choice)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    spec, parent, old = load_inputs(raw)
    numeric = json.loads((ROOT / parent["numerical_protocol"]).read_bytes())
    calendars = parent["replay"]["calendars"]
    hardware = []
    for fee, state, timing in settings(spec, parent):
        rows = [dict(schedule(narrow, state, timing, observed), observed=observed) for narrow, observed in PAIRS]
        hardware.append(dict(fee=fee, setting=state, rows=rows))
    counts = Counter()
    cohorts = []
    for (_, n, cohort, _, _, captures, _), prior in zip(cohort_inputs(numeric), old["cohorts"], strict=True):
        assert prior["keys"] == cohort["keys"] and prior["family"] == cohort["family"]
        source = dict(captures=captures, outputs=n["active_outputs"],
                      weights=weights(n["channels_per_band"], n["active_outputs"], cohort["family"]))
        cases = []
        for bits in parent["widths"]:
            tiles, epsilons = numerics(source, numeric, bits)
            allowed = valid_sets(tiles, sum(epsilons), parent["tolerance_denominator"])
            periods = [{calendar: {name: interval(a["rows"], ids, calendar) for name, ids in allowed.items()}
                        for calendar in calendars} for a in hardware]
            cases.append(dict(bits=bits, allowed=allowed, periods=periods))
            for name, mask_ids in allowed.items():
                counts[f"{bits}/{name}"] += len(mask_ids)
        cohorts.append(dict(keys=cohort["keys"], family=cohort["family"], cases=cases))
    result = dict(protocol_sha256=sha256(raw).hexdigest(), hardware=hardware, cohorts=cohorts, counts=counts)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"hardware_rows": sum(len(a["rows"]) for a in hardware), "counts": counts}, sort_keys=True),
          flush=True)


if __name__ == "__main__":
    main()
