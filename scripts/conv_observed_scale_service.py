"""Price conservative reference-scale observations in a pooled convolution readout."""

import argparse
from fractions import Fraction
import gzip
from hashlib import sha256
from math import lcm
import json
from pathlib import Path
import zipfile

from conv_cohort_service import EMPTY
from conv_format_lifetimes import frozen, records
from conv_observed_error_scale import FLOOR, archive_inputs, observe
from conv_result_release_granularity import step


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-observed-error-scale-20261216/protocol.json"


def preload(state, limits, rate, count, stats):
    """Price observations before mode-dependency without changing the raw-read clock."""
    bank, transform, launch, commits, matrix, link, vector, inputs, results = state
    slots = limits[0]
    raw = max(bank, inputs[-slots] if len(inputs) >= slots else 0)+16
    done = raw+stats
    if count:
        done = max(done, matrix)+2*count*rate[3]
        matrix = done
    return (max(bank, done-16), transform, launch, commits, matrix, link, vector, inputs, results), raw


def cheapest(group, scale, amplitude, limits, rate, count, stats, denominator):
    normalized = [[Fraction(*item["bound"])*a/lower for item in menu]
                  for menu, a, lower in zip(group, amplitude, scale, strict=True)]
    scale_int = lcm(denominator, 32, *(error.denominator for row in normalized for error in row))
    weights = [[int(error*scale_int) for error in row] for row in normalized]
    limit = len(group)*scale_int//denominator
    cap = scale_int//32
    best = None
    leaves = 0

    def visit(i, state, selection, spent, last):
        nonlocal best, leaves
        if i == len(group):
            leaves += 1
            if best is None or last < best["last"]:
                best = dict(last=last, selection=selection)
            return
        before, raw = preload(state, limits, rate, count, stats)
        for j, action in enumerate(group[i]):
            metric = weights[i][j]
            if spent+metric > limit or metric > cap:
                continue
            updated, (_, end) = step(before, action["plan"], limits, rate)
            visit(i+1, (raw, *updated[1:]), (*selection, j), spent+metric, end)

    visit(0, EMPTY, (), 0, 0)
    assert best is not None
    return dict(best, leaves=leaves)


def metadata(spec, parent):
    numeric = json.loads(frozen(spec, "raw_protocol"))
    raw = archive_inputs(numeric)
    joint = json.loads(frozen(parent, "numeric_protocol"))
    box = json.loads(frozen(joint, "box_protocol"))
    proto = json.loads(frozen(box, "joint_protocol"))
    with zipfile.ZipFile(ROOT / proto["parent"]) as archive:
        frozen(proto, "parent")
        cases = json.loads(gzip.decompress(archive.read("cases.json.gz")))
    assert cases["protocol_sha256"] == spec["raw_protocol_sha256"]
    return numeric, raw, {(tuple(item["key"]), item["family"]): item["amplitude"] for item in cases["cases"]
                          if item["path"] == "im2col" and item["bits"] == 8}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    parent = json.loads(frozen(spec, "pooled_protocol"))
    source = records(frozen(spec, "pooled_evidence"))
    assert source["protocol_sha256"] == spec["pooled_protocol_sha256"]
    assert spec["weights"] == [1, 1, 1, 1] == parent["readout_weights"][0]
    numeric, raw, amplitudes = metadata(spec, parent)
    cohorts = []
    for group in source["cohorts"]:
        keys, family = [tuple(k) for k in group["keys"]], group["family"]
        amplitude = [amplitudes[key, family] for key in keys]
        observed = [observe(raw[key], family, numeric, spec["range_lanes"], spec["probes"]) for key in keys]
        assert all(FLOOR <= min(result["scale"].values()) <= max(result["scale"].values()) <= oracle
                   for result, oracle in zip(observed, amplitude, strict=True))
        scales = {"oracle": amplitude, "floor": [FLOOR]*len(keys)}
        scales.update({f"tap/{n}": [row["scale"][n] for row in observed] for n in spec["probes"]})
        settings = []
        limits = parent["input_slots"], parent["result_budget_bytes"], spec["layout"]
        for prior in (item for item in group["settings"] if item["layout"] == spec["layout"]):
            rate = prior["rate"]
            result = {}
            for method, scale in scales.items():
                free = cheapest(group["menu"], scale, amplitude, limits, rate, 0, 0,
                                parent["common_budget_denominator"])
                paid = cheapest(group["menu"], scale, amplitude, limits, rate, int(method.rsplit("/", 1)[1]),
                                spec["stats_slots"], parent["common_budget_denominator"]) if method.startswith("tap/") else free
                result[method] = dict(free=free, paid=paid)
            old = prior["result"]["by_readout"][0]["pooled"]
            assert min(x["last"] for x in old.values()) == result["oracle"]["free"]["last"]
            settings.append(dict(rate=rate, result=result))
        cohorts.append(dict(keys=group["keys"], family=family, amplitudes=amplitude,
                            observed=observed, settings=settings))
    args.output.mkdir(exist_ok=False, parents=True)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cohorts=cohorts)
    (args.output/"summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode()+b"\n", mtime=0))
    print("Computed service under observed scale bounds on", len(cohorts), "cohorts", flush=True)


if __name__ == "__main__":
    main()
