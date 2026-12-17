"""Count fixed reference panels for conditional acquisition and fallback."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "reports/statistics/2026-12-17-ltx-coordinate-repair"
PROBES = ("first128", "energy128", "magnitude32", "cover32")


def archived_regions():
    index = json.loads((EVIDENCE/"index.json").read_bytes())
    path = EVIDENCE/"evidence.zip"
    checksum, = (entry["sha256"] for entry in index["files"] if entry["archive"] == path.name)
    assert sha256(path.read_bytes()).hexdigest() == checksum
    with ZipFile(path) as archive:
        return json.loads(gzip.decompress(archive.read("report.json.gz")))["records"]


def certify(record):
    return record[0] < -1e-9


def inventory(regions, route, divisor, probe):
    counts = Counter()
    for region in regions:
        record = region["routes"][route]
        if certify(record["metrics"][f"none/1.25/{divisor}"]["keep"]):
            continue
        channels = region["channels"]
        assert channels % 128 == 0
        full = 32 * (channels//128)
        acquired = record["fixed_panels"][probe]
        assert 32 <= acquired <= full
        admitted = certify(record["metrics"][f"{probe}/1.25/{divisor}"]["best"])
        if admitted:
            assert record["metrics"][f"{probe}/1.25/{divisor}"]["best"][1] <= 0
        counts.update(attempts=1, rescued=int(admitted), immediate_fallback=full, acquired=acquired,
                      reuse=acquired if admitted else full,
                      repeat=acquired+(0 if admitted else full))
    assert counts["acquired"] <= counts["reuse"] <= counts["immediate_fallback"]
    assert counts["reuse"] <= counts["repeat"]
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Record the full panel inventory as JSON.")
    args = parser.parse_args()
    regions = archived_regions()
    assert len(regions) == 105
    outcomes = [
        dict(route=route, tolerance_divisor=divisor, probe=probe,
             **inventory(regions, route, divisor, probe))
        for route, divisor, probe in product(("direct-im2col", "spatial-f2"), (128, 192, 256), PROBES)
    ]
    content = json.dumps(outcomes, indent=2) + "\n"
    if args.output is None:
        print(content, end="")
    else:
        args.output.write_text(content)


if __name__ == "__main__":
    main()
