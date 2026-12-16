"""Compare two archived finite convolutions at common vector receivers."""

import argparse
from array import array
import ast
from hashlib import file_digest
import gzip
import json
from math import fsum, isclose, isfinite, prod
from pathlib import Path
import sys
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reports/statistics/2026-12-02-ltx-encoded-convolution-controls"
CAPTURE = "ltx-encoded-controls-compact-20261202"
SCHEMES = ("direct-im2col", "spatial-f2")
SHAPE = (2, 4, 4)


def load_array(archive, name, dtype):
    with archive.open(name + ".npy") as stream:
        assert stream.read(8) == b"\x93NUMPY\x01\x00"
        size = int.from_bytes(stream.read(2), "little")
        header = ast.literal_eval(stream.read(size).decode("ascii"))
        assert header["descr"] == dtype and not header["fortran_order"]
        values = array("d" if dtype == "<f8" else "f")
        values.frombytes(stream.read())
    if sys.byteorder == "big":
        values.byteswap()
    assert len(values) == prod(header["shape"])
    return header["shape"], values


def squared(values):
    return fsum(x * x for x in values)


def pairs(values, stride):
    for base in range(0, len(values), stride * 2):
        for i in range(base, base + stride):
            yield values[i], values[i + stride]


def contrast(values, stride):
    return [right - left for left, right in pairs(values, stride)]


def positive(values):
    return [max(0.0, x) for x in values]


def receiver_views(values):
    active = positive(values)
    return dict(local=values, relu=active, x_contrast=contrast(values, 1),
                t_contrast=contrast(values, 16), relu_x_contrast=contrast(active, 1),
                relu_t_contrast=contrast(active, 16))


def analyze_output(reference, reference_views, result, original_sse):
    errors = [got - ref for ref, got in zip(reference, result, strict=True)]
    sse = {}
    for name, view in receiver_views(result).items():
        sse[name] = squared(got - ref for ref, got in zip(reference_views[name], view, strict=True))
    assert isclose(sse["local"], original_sse, rel_tol=2e-10, abs_tol=1e-24)
    cross = {}
    for name, stride in (("x_contrast", 1), ("t_contrast", 16)):
        cross[name] = fsum(a * b for a, b in pairs(errors, stride))
        derived = sse["local"] - 2 * cross[name]
        assert isclose(sse[name], derived, rel_tol=1e-10, abs_tol=sse["local"] * 1e-12)
    assert all(isfinite(x) for x in (*sse.values(), *cross.values()))
    return dict(sse=sse, cross=cross)


def inspect_operator(path, number):
    with ZipFile(path) as archive:
        dims, reference = load_array(archive, "reference_fp64", "<f8")
        assert len(dims) == 5 and dims[2:] == SHAPE
        regions, channels = dims[:2]
        saved = {}
        for scheme in SCHEMES:
            shape, values = load_array(archive, scheme + "__output", "<f4")
            error_shape, energies = load_array(archive, scheme + "__error_sse", "<f8")
            assert shape == dims and error_shape == (regions,)
            saved[scheme] = values, energies
    width = channels * prod(SHAPE)
    records = []
    for region in range(regions):
        view = slice(region * width, (region + 1) * width)
        original = reference[view]
        reference_views = receiver_views(original)
        metrics = {
            scheme: analyze_output(original, reference_views, values[view], energies[region])
            for scheme, (values, energies) in saved.items()
        }
        energy = {name: squared(values) for name, values in reference_views.items()}
        assert all(isfinite(x) for x in energy.values())
        records.append(dict(operator=number, region=region, channels=channels,
                            reference_energy=energy, modes=metrics))
    return records


def controls():
    assert contrast([3, 5, 7, 11], 1) == [2, 4]
    assert contrast([3, 5, 7, 11], 2) == [4, 6]
    reference = [10.0] * 32
    common = receiver_views(reference)
    direct = analyze_output(reference, common, [11] * 32, 32)
    patterned = analyze_output(reference, common, [10.5, 9.5] * 16, 8)
    assert patterned["sse"]["local"] < direct["sse"]["local"]
    assert patterned["sse"]["x_contrast"] > direct["sse"]["x_contrast"]
    assert direct["sse"]["relu"] == direct["sse"]["local"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = ARCHIVE / "evidence.json"
    manifest = json.loads(manifest_path.read_bytes())
    identities = {item["archive"]: item for item in manifest["files"]}
    controls()
    records = []
    for operator in range(45):
        relative = f"{CAPTURE}/operator{operator:03d}-outputs.npz"
        path = ARCHIVE / relative
        with path.open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == identities[relative]["sha256"]
        assert path.stat().st_size == identities[relative]["bytes"]
        records.extend(inspect_operator(path, operator))
    assert len({(row["operator"], row["region"]) for row in records}) == len(records)
    report = dict(schemes=SCHEMES, operators=45, records=records)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "records.json.gz").write_bytes(
        gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0)
    )
    print(f"Compared {len(records)} paired output regions at six receivers.", flush=True)


if __name__ == "__main__":
    main()
