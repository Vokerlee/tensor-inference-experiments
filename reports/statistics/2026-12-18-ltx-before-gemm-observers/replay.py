"""Match pre-GEMM LTX scores to a held-operator RMSNorm comparison."""

import argparse
from array import array
import gzip
from hashlib import sha256
import json
from itertools import product
from math import fsum, prod
from pathlib import Path
from struct import Struct
import sys
from zipfile import ZipFile

from whole_receiver_data import npy

ROOT = Path(__file__).resolve().parents[1]
CAP = ROOT / "2026-12-02-ltx-native-convolution-captures" / "ltx-bitchecked-native128-20261202"
ENC = ROOT / "2026-12-02-ltx-encoded-convolution-controls" / "ltx-encoded-controls-compact-20261202"
LABELS = ROOT / "2026-12-17-ltx-banked-lowering-schedule" / "evidence.zip"
IDENTITIES = {
    23: ("0727b02fc54a7a275ad53062ebadfdf4bfd51fa94e8f0cb0abdb963d80aa654c",
         "21c04aaf43f14d9ee9f962659478143bece6da3038e615443dd209a4fb41e295"),
    25: ("71a06f0c32738a7b7ff1dd59446fcea9658699c99e81f53dd2e766049785aa64",
         "e7510975acc8e0b4edfec2c3b3f913e2fbe9d596b2b0a218d64f249611c7e5c1"),
    27: ("0aa331992c4e893145d0c16945dc2f1bdfc5fb15d91f4bcd12f7bdac5cee33e3",
         "18959f94d6d5866e9551ed985b8db48fe43d89a1b7cfb7e33246eae682d3a6c9"),
    29: ("8e43d7bd7881916e5b6ba24fe2f3ed80dd7c0c1735f6610ee8f7684eef3eb15f",
         "b094dc8456cda3a9a181534418f09f9f8d8ba61603484e2c10b670917e24c79b"),
    31: ("c9a3f16e74c76df8c11da199aa99ac2d3dc4f48487f4b6d33336e2f35aac0ce5",
         "c16088854b0cc510ac7ec07237b8b7b63761b15c5d80196925f6404cfb01e670"),
}
FAMILIES = {
    "raw": ("peak", "mean_square", "crest"),
    "scale": ("max_scale", "mean_scale_square", "scale_crest"),
    "residual": ("relative_residual_square", "max_cell_residual"),
}
AXES = ((0, 2, -1), (1, 2, 1), (2, 1, -1), (1, 3, -1))
SINGLE = Struct("<f")


def checked(path, expected):
    assert sha256(path.read_bytes()).hexdigest() == expected
    return ZipFile(path)


def values(archive, member, shape, dtype):
    meta, data = npy(archive.read(member + ".npy"))
    assert meta["shape"] == shape and meta["descr"] == dtype
    numeric = array("f" if dtype == "<f4" else "b")
    numeric.frombytes(data)
    if sys.byteorder == "big" and dtype == "<f4":
        numeric.byteswap()
    assert len(numeric) == prod(shape)
    return numeric


def fp32(value):
    return SINGLE.unpack(SINGLE.pack(value))[0]


def scores(patches, codes, scales, region):
    span = 256 * 4 * 6 * 6
    raw = patches[region * span:(region + 1) * span]
    peak = max(map(abs, raw))
    square = fsum(value * value for value in raw) / span
    scale_peak = residual_max = residual_energy = transform_energy = 0.0
    nonzero_scales = []
    cells = 0
    for plane_y, plane_x, y, x, t, z in product(range(4), range(4), (0, 2), (0, 2), range(2), range(3)):
        py, qy, sign_y = AXES[plane_y]
        px, qx, sign_x = AXES[plane_x]
        plane = 4 * plane_y + plane_x
        tile = (y + x // 2) * 16 + t * 8 + region
        group = (plane * 64 + tile) * 3 + z
        scale = scales[group]
        first = (t + z) * 36 + y * 6 + x
        group_peak = 0.0
        for channel in range(256):
            base = channel * 144 + first
            left = fp32(raw[base + py * 6 + px] + sign_y * raw[base + qy * 6 + px])
            right = fp32(raw[base + py * 6 + qx] + sign_y * raw[base + qy * 6 + qx])
            value = fp32(left + sign_x * right)
            code = codes[group * 256 + channel]
            residue = value - scale * code
            distance = abs(residue) / scale
            assert distance <= 0.50002
            group_peak = max(group_peak, abs(value))
            residual_max = max(residual_max, distance)
            residual_energy += residue * residue
            transform_energy += value * value
            cells += 1
        if group_peak:
            assert group_peak <= scale * 127 <= group_peak * (1 + 2**-22)
            nonzero_scales.append(scale)
            scale_peak = max(scale_peak, scale)
        else:
            assert scale == 1
    scale_square = fsum(value * value for value in nonzero_scales) / len(nonzero_scales)
    assert cells == 98_304
    return dict(peak=peak, mean_square=square, crest=peak**2 / square,
                max_scale=scale_peak, mean_scale_square=scale_square, scale_crest=scale_peak**2 / scale_square,
                relative_residual_square=residual_energy / transform_energy, max_cell_residual=residual_max)


def decision(row, rule):
    if rule is None:
        return False
    feature, sign, cut = rule
    return sign * row["scores"][feature] <= cut


def stats(rows, rule):
    good = bad = 0
    for row in rows:
        if decision(row, rule):
            good += row["eligible"]
            bad += not row["eligible"]
    return dict(good=good, bad=bad, rejected=len(rows) - good - bad)


def fit(rows, features):
    best = None
    peak = 0
    for feature, sign in product(features, (1, -1)):
        for cut in sorted({sign * row["scores"][feature] for row in rows}):
            candidate = feature, sign, cut
            outcome = stats(rows, candidate)
            if outcome["bad"] == 0 and outcome["good"] > peak:
                peak = outcome["good"]
                best = candidate
    return best


def control():
    eps = 1 / 512
    a, b = (1, eps, 0), (1, 0, eps)
    assert sorted(map(abs, a)) == sorted(map(abs, b))
    assert tuple(round(value * 127) for value in a) == tuple(round(value * 127) for value in b)
    # Right operand maps the second coordinate to zero and amplifies
    # the third by eight. The candidate output is (1, 0) in both cases.
    # The second output component alone exceeds the relative tolerance.
    assert (8 * eps)**2 * 128**2 > 1 + (8 * eps)**2
    rows = (dict(scores={"x": 1}, eligible=True), dict(scores={"x": 2}, eligible=False))
    assert fit(rows, ("x",)) == ("x", 1, 1)


def experiment():
    control()
    with checked(LABELS, "0c48ca889d7622bd0485daff55457711ab961d36e6de271cb7d4f6efdfd4f22d") as source:
        parent = json.loads(gzip.decompress(source.read("report.json.gz")))
    quality = {(row["operator"], row["region"]): row["modes"] for row in parent["norm_quality"]}
    rows = []
    for call, (raw_hash, packed_hash) in IDENTITIES.items():
        with checked(CAP / f"call{call:03d}.npz", raw_hash) as raw:
            patches = values(raw, "patches", (8, 256, 4, 6, 6), "<f4")
        with checked(ENC / f"operator{call:03d}-spatial-f2-operands.npz", packed_hash) as packed:
            codes = values(packed, "codes", (16, 64, 3, 256), "|i1")
            scales = values(packed, "scales", (16, 64, 3), "<f4")
        print("CALL", call, flush=True)
        for region in range(8):
            metrics = {mode: entry["sse"] / entry["reference_energy"]
                       for mode, entry in quality[call, region].items() if mode in ("direct-im2col", "spatial-f2")}
            assert metrics["direct-im2col"] <= 1 / 128**2
            rows.append(dict(call=call, region=region, squared=metrics, eligible=metrics["spatial-f2"] <= 1 / 128**2,
                             scores=scores(patches, codes, scales, region)))
    assert len(rows) == 40
    folds = []
    for held in IDENTITIES:
        train = [row for row in rows if row["call"] != held]
        test = [row for row in rows if row["call"] == held]
        for family, features in FAMILIES.items():
            rule = fit(train, features)
            measured = stats(test, rule)
            # Favor the observer: charge only the parent's complete-patch
            # translated issue times, no observation or rerouting work.
            admissions = measured["good"] + measured["bad"]
            serial = admissions * 2172 + (8 - admissions) * 2744
            folds.append(dict(call=held, family=family, rule=rule, train=stats(train, rule), test=measured,
                              favorable_serial=serial, static_serial=8 * 2605))
    hindsight = {}
    for feature in (feature for group in FAMILIES.values() for feature in group):
        rule = fit(rows, (feature,))
        hindsight[feature] = dict(rule=rule, **stats(rows, rule))
    print("OBSERVERS", json.dumps(dict(folds=folds, hindsight=hindsight), sort_keys=True), flush=True)
    return dict(rows=rows, folds=folds, hindsight=hindsight)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = json.dumps(experiment(), separators=(",", ":"), sort_keys=True).encode()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_bytes(gzip.compress(result, mtime=0))


if __name__ == "__main__":
    main()
