"""Optimize narrow-record residence over fixed convolution demand traces."""

import argparse
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-format-lifetimes-20261216/protocol.json"


def frozen(spec, name):
    payload = (ROOT / spec[name]).read_bytes()
    assert sha256(payload).hexdigest() == spec[f"{name}_sha256"]
    return payload


def records(payload):
    with zipfile.ZipFile(BytesIO(payload)) as archive:
        return json.loads(gzip.decompress(archive.read("summary.json.gz")))


def read_inputs(spec):
    window_protocol = json.loads(frozen(spec, "window_protocol"))
    windows = records(frozen(spec, "window_evidence"))
    assert windows["protocol_sha256"] == spec["window_protocol_sha256"]
    owners = records(frozen(window_protocol, "owner_evidence"))
    assert owners["protocol_sha256"] == window_protocol["owner_protocol_sha256"]
    return windows["cases"], owners["cases"]


def requests(order, choices, shared):
    placements = list(product(range(4), range(9)))
    if order == "tap-major":
        placements.sort(key=lambda copy: (copy[1], copy[0]))
    result = [[] for _ in range(16)]
    for cut, (site, tap) in enumerate(placements):
        y, x = divmod(site, 2)
        r, c = divmod(tap, 3)
        owner = 4 * (y + r) + x + c
        narrow = (shared >> owner) & 1 if shared is not None else (choices[site] >> tap) & 1
        result[owner].append((cut, narrow))
    return result


def lifetime(sequence, acquisition, wide_bytes, narrow_bytes):
    baseline = [0] * 37
    optional, conversions = [], 0
    mixed = 0

    def reserve(start, end, size):
        for cut in range(start, end):
            baseline[cut] += size

    for owner, uses in enumerate(sequence):
        release = 0 if acquisition == "eager" else uses[0][0]
        wide = [time for time, narrow in uses if not narrow]
        narrow = [time for time, compressed in uses if compressed]
        if not wide:
            reserve(release, narrow[-1] + 1, narrow_bytes)
            conversions += 1
            continue
        last_wide = wide[-1]
        reserve(release, last_wide + 1, wide_bytes)
        if not narrow:
            continue
        mixed += 1
        prior = [time + 1 for time in narrow if time < last_wide]
        runs = prior.copy()
        if narrow[-1] > last_wide:
            handoff = last_wide + 1
            reserve(handoff, narrow[-1] + 1, narrow_bytes)
            runs.append(handoff)
        conversions += len(runs)
        for start, end in zip(runs, runs[1:]):
            optional.append([start, end, owner])
    return dict(baseline=baseline, optional=optional, conversions=conversions,
                mixed=mixed, narrow_uses=sum(narrow for uses in sequence for _, narrow in uses))


def retain(intervals, capacity):
    """Sweep every capacity cut and discard the active interval ending last."""
    starting = [[] for _ in capacity]
    for index, (start, end, _) in enumerate(intervals):
        assert 0 <= start < end <= len(capacity)
        starting[start].append(index)
    retained = set()
    active = set()
    for cut, limit in enumerate(capacity):
        active = {index for index in active if intervals[index][1] > cut}
        active.update(starting[cut])
        retained.update(starting[cut])
        while len(active) > limit:
            drop = max(active, key=lambda index: (intervals[index][1], index))
            active.remove(drop)
            retained.remove(drop)
    return sorted(retained)


def evaluate(independent, owner, spec):
    fields = ("key", "path", "family", "bits")
    assert all(independent[key] == owner[key] for key in fields)
    narrow = independent["bits"] * 32 + spec["scale_bytes"]
    assert set(independent["choices"]) == set(owner["selected"])
    rows = []
    for scope, order, acquisition in product(independent["choices"], spec["copy_orders"],
                                             spec["source_acquisition"]):
        uncoupled = independent["choices"][scope]["safe"]
        shared = owner["selected"][scope]["safe"]
        sides = {
            "independent": lifetime(requests(order, uncoupled["masks"], None), acquisition,
                                    spec["wide_bytes"], narrow),
            "shared": lifetime(requests(order, None, shared["mask"]), acquisition,
                               spec["wide_bytes"], narrow),
        }
        floor = max(max(side["baseline"]) for side in sides.values())
        for name, side in sides.items():
            runs = []
            for extra in spec["common_peak_extra_narrow_records"]:
                peak = floor + extra * narrow
                limits = [(peak - value) // narrow for value in side["baseline"]]
                retained = retain(side["optional"], limits)
                runs.append(dict(cap=peak, ids=retained, conversions=side["conversions"] - len(retained)))
            side["runs"] = runs
        rows.append(dict(scope=scope, order=order, acquire=acquisition, policies=sides))
    return {**{field: independent[field] for field in fields}, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    independent, owners = read_inputs(spec)
    result = [evaluate(case, owner, spec)
              for case, owner in zip(independent, owners, strict=True)]
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cases=result)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print(f"Optimized feeder residence on {len(result)} archived cases", flush=True)


if __name__ == "__main__":
    main()
