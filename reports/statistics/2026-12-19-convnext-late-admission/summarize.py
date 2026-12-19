"""Summarize held-row tradeoffs from the recorded ConvNeXt admission replay."""

import argparse
import gzip
import json
from pathlib import Path
from zipfile import ZipFile


LAYOUTS = ("packed_bf16", "e4m3_prefix")
PROFILES = (
    (32, 1, 0, 1, 128),
    (32, 1, 64, 1, 32),
    (128, 1, 64, 0, 32),
    (256, 1, 64, 0, 128),
    (256, 8, 64, 0, 32),
    (256, 8, 64, 0, 128),
)


def totals(rows, profile, cap):
    bandwidth, gap, lead, duplex, denominator = profile
    name = f"{bandwidth}:{gap}:{lead}:{duplex}:"
    divisor = str(denominator)
    out = dict(fixed_wide=0, oracle=0, packed_serial=0, prefix_serial=0, packed_overlap=0, prefix_overlap=0)
    out["fixed_narrow"] = 0
    for row in rows:
        packed, prefix = (row["profiles"][name + layout] for layout in LAYOUTS)
        assert all(candidate["capacity"] <= cap for candidate in (packed, prefix))
        admissible = row["exact"][divisor]
        if not admissible or packed["static_narrow_capacity"] > cap:
            out["fixed_narrow"] = None
        elif out["fixed_narrow"] is not None:
            out["fixed_narrow"] += packed["static_narrow"]
        checked = "narrow" if row["pilot"][divisor] else "wide"
        fixed_wide = packed["static"]
        out["fixed_wide"] += fixed_wide
        choices = [fixed_wide, packed["wide"], prefix["wide"]]
        if admissible:
            choices.extend((packed["narrow"], prefix["narrow"]))
        out["oracle"] += min(choices)
        for layout, measured in (("packed", packed), ("prefix", prefix)):
            out[layout + "_serial"] += measured["pilot_" + checked]
            out[layout + "_overlap"] += measured["overlap_" + checked]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    if args.input.suffix == ".zip":
        with ZipFile(args.input) as archive:
            payload = archive.read("admission.json.gz")
    else:
        payload = args.input.read_bytes()
    groups = json.loads(gzip.decompress(payload))
    for label, rows in groups.items():
        print(label, len(rows), {d: [sum(r["exact"][d] for r in rows), sum(r["pilot"][d] for r in rows)]
                                 for d in ("32", "64", "128")})
        for profile in PROFILES:
            print(profile, totals(rows, profile, 3072))


if __name__ == "__main__":
    main()
