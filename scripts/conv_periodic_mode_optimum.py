"""Optimize fixed recurring path mixtures with exact period certificates."""

import argparse
from fractions import Fraction
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import zipfile

from conv_cohort_service import cohorts, prepared_plan
from conv_format_lifetimes import frozen, records
from conv_periodic_cohort_service import cycle


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-periodic-mode-optimum-20261216/protocol.json"


def dependencies(spec):
    verified = json.loads(frozen(spec, "periodic_protocol"))
    cohort = json.loads(frozen(verified, "cohort_protocol"))
    old = records(frozen(cohort, "tile_evidence"))
    assert old["protocol_sha256"] == cohort["tile_protocol_sha256"]
    with zipfile.ZipFile(BytesIO(frozen(spec, "periodic_evidence"))) as box:
        previous = json.loads(gzip.decompress(box.read("summary.json.gz")))
    assert previous["protocol_sha256"] == spec["periodic_protocol_sha256"]
    return cohorts(old["cases"], cohort["cohort_size"]), previous["cohorts"], cohort["choices"], verified["max_periods"]


def choices_for(tile, modes):
    distinct = {}
    for mode in modes:
        plan = prepared_plan(tile, mode)
        distinct.setdefault((mode == "winograd", *plan[1:]), plan)
    return list(distinct.values())


def evaluate(group, history, modes, cap):
    assert [tile["key"] for tile in group] == history["keys"]
    candidates = [choices_for(tile, modes) for tile in group]
    settings = []
    for row in history["rows"]:
        limits, rate = row["limits"], row["rate"]
        evaluated = []
        best = None
        for seq in product(*candidates):
            chosen = [plan[0] for plan in seq]
            proof = cycle(seq, limits, rate, cap)
            assert proof["end"] is not None
            period = Fraction(proof["drift"], proof["end"] - proof["start"])
            record = dict(modes=chosen, **proof)
            evaluated.append(record)
            score = period, proof["endpoints"][0]
            if best is None or score < best[0]:
                best = score, record
        _, optimum = best
        settings.append(dict(limits=limits, rate=rate, optimum=optimum, candidates=evaluated))
    return dict(keys=history["keys"], family=history["family"], settings=settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    groups, prior, modes, cap = dependencies(spec)
    result = [evaluate(group, history, modes, cap) for group, history in zip(groups, prior, strict=True)]
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cohorts=result)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print("Optimized exact periodic mixtures in", len(result), "cohorts", flush=True)


if __name__ == "__main__":
    main()
