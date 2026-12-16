"""Verify every distinct periodic path mixture by independent graph states."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

from audit_conv_cohort_service import frozen_root, rebuild_cohorts, reduced_modes
from audit_conv_periodic_cohort_service import cycle_verify, frozen


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-periodic-mode-optimum-20261216/protocol.json"


def audit(spec, report):
    prior = json.loads(frozen(spec, "periodic_protocol").read_text())
    source = json.loads(frozen(prior, "cohort_protocol").read_text())
    groups = rebuild_cohorts(frozen_root(source), source["cohort_size"])
    with zipfile.ZipFile(frozen(spec, "periodic_evidence")) as archive:
        baseline = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    assert baseline["protocol_sha256"] == spec["periodic_protocol_sha256"]
    modes = source["choices"]
    totals = Counter()
    witnesses = {}
    for audited, tiles, previous in zip(report["cohorts"], groups, baseline["cohorts"], strict=True):
        assert audited["keys"] == previous["keys"] == [tile["key"] for tile in tiles]
        assert audited["family"] == previous["family"] == tiles[0]["family"]
        for row, history in zip(audited["settings"], previous["rows"], strict=True):
            limits, rate = row["limits"], row["rate"]
            assert limits == history["limits"] and rate == history["rate"]
            available = [reduced_modes(tile, modes) for tile in tiles]
            expected = set(product(*available))
            optimum = row["optimum"]
            assert optimum in row["candidates"]
            scored = {}
            totals["settings"] += 1
            for record in row["candidates"]:
                sequence = tuple(record["modes"])
                expected.remove(sequence)
                plans = [(mode, tile["plans"][mode]) for tile, mode in zip(tiles, sequence, strict=True)]
                period = cycle_verify(plans, limits, rate, record)
                assert period is not None
                totals["periodic_sequences"] += 1
                totals["longer_cycles"] += record["end"] - record["start"] > 1
                totals["max_cohorts_to_verify"] = max(totals["max_cohorts_to_verify"], record["end"])
                scored[sequence] = (period, record["endpoints"][0])
            assert not expected
            period, first = scored[tuple(optimum["modes"])]
            assert (period, first) == min(scored.values())
            rates = {name: Fraction(item["drift"], item["end"] - item["start"])
                     for name, item in history["policies"].items()}
            assert period <= min(rates.values())
            pure = min(rates[mode] for mode in modes)
            totals["mixed_strictly_beats_pure"] += period < pure
            totals["new_improvement_over_six"] += period < min(rates.values())
            totals["first_cohort_worse"] += period < rates["finite"]
            totals["initial_latency_tradeoff"] += first > history["policies"]["finite"]["endpoints"][0]
            for key, gap in (("versus_pure", pure - period), ("versus_six", min(rates.values()) - period)):
                if gap > Fraction(witnesses.get(key, {}).get("gap", "0")):
                    witnesses[key] = dict(keys=audited["keys"], family=audited["family"], limits=limits,
                                          rate=rate, gap=str(gap), best=optimum, earlier={k: str(v)
                                                                                       for k, v in rates.items()})
    return dict(counts=dict(totals), witnesses=witnesses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    result = audit(json.loads(protocol), report)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
