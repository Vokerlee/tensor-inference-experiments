"""Measure masked vector receivers on archived LTX N128 output panels."""

from hashlib import file_digest, sha256
import gzip
from itertools import product
import json
from math import fsum, isfinite
from zipfile import ZipFile

from ltx_lowering_receiver_comparison import ARCHIVE, CAPTURE, SCHEMES, SHAPE, load_array


POINTS = tuple(product(range(2), repeat=2))
HORIZONTAL = (((0, 0), (0, 1)), ((1, 0), (1, 1)))
VERTICAL = (((0, 0), (1, 0)), ((0, 1), (1, 1)))
VECTORS = {
    "local": tuple((site,) for site in POINTS),
    "relu": tuple((site,) for site in POINTS),
    "x-contrast": HORIZONTAL,
    "y-contrast": VERTICAL,
    "relu-x": HORIZONTAL,
    "relu-y": VERTICAL,
}


def frozen_ledger():
    relative = f"{CAPTURE}/report.json.gz"
    ledger_bytes = (ARCHIVE / relative).read_bytes()
    index = json.loads((ARCHIVE / "index.json").read_bytes())
    match, = (row for row in index["files"] if row["archive"] == relative)
    assert match["archive_sha256"] == sha256(ledger_bytes).hexdigest()
    data = json.loads(gzip.decompress(ledger_bytes))
    assert data["settings"]["K"] == 256 and data["settings"]["N"] == 128
    return data["operators"]


def panel_tiles():
    data = frozen_ledger()
    evidence = json.loads((ARCHIVE / "evidence.json").read_bytes())
    identities = {entry["archive"]: entry for entry in evidence["files"]}
    for descriptor in data:
        operator = descriptor["operator"]
        path = f"{CAPTURE}/operator{operator:03d}-outputs.npz"
        archived = ARCHIVE / path
        with archived.open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == descriptor["arrays_sha256"] == identities[path]["sha256"]
        assert archived.stat().st_size == identities[path]["bytes"]
        with ZipFile(archived) as archive:
            dims, reference = load_array(archive, "reference_fp64", "<f8")
            schemes = [load_array(archive, scheme + "__output", "<f4") for scheme in SCHEMES]
        samples, channels = dims[:2]
        assert dims[2:] == SHAPE and all(shape == dims for shape, _ in schemes)
        assert samples == descriptor["samples"] and channels == descriptor["outputs"]
        active = min(channels, 128)
        vectors = (reference, *(array for _, array in schemes))
        for region, t, y, x in product(range(samples), range(2), range(2), range(2)):
            origin = region * channels * 32 + t * 16 + y * 8 + x * 2
            tile = tuple({site: tuple(array[origin + channel * 32 + 4 * site[0] + site[1]]
                                     for channel in range(active)) for site in POINTS}
                         for array in vectors)
            yield descriptor, region, (t, y, x), tile


def receive(vector, support, relu):
    if len(support) == 1:
        (values,) = (vector[key] for key in support)
        return tuple(max(x, 0.0) for x in values) if relu else values
    left, right = (vector[key] for key in support)
    if relu:
        return tuple(max(b, 0.0) - max(a, 0.0) for a, b in zip(left, right, strict=True))
    return tuple(b - a for a, b in zip(left, right, strict=True))


def atomic_metrics(tile):
    metrics = {}
    for receiver, vectors in VECTORS.items():
        terms = []
        for support in vectors:
            ref, *modes = (receive(values, support, receiver.startswith("relu")) for values in tile)
            energy = fsum(v * v for v in ref)
            errors = tuple(fsum((value - original)**2 for value, original in zip(mode, ref, strict=True))
                           for mode in modes)
            assert all(isfinite(x) and x >= 0 for x in (energy, *errors))
            terms.append((energy, *errors))
        metrics[receiver] = terms
    return metrics


def subset_metrics(terms, mask):
    selected = [term for i, term in enumerate(terms) if (mask >> i) & 1]
    return tuple(fsum(values) for values in zip(*selected, strict=True))


def controls():
    ref = dict.fromkeys(POINTS, (0.0, 3.0))
    direct = {site: (0.0, 4.0) if site[1] == 0 else (0.0, 2.0) for site in POINTS}
    winograd = dict.fromkeys(POINTS, (0.0, 5.0))
    metrics = atomic_metrics((ref, direct, winograd))
    assert subset_metrics(metrics["local"], 3) == (18.0, 2.0, 8.0)
    assert subset_metrics(metrics["x-contrast"], 1) == (0.0, 4.0, 0.0)
    assert subset_metrics(metrics["y-contrast"], 3) == (0.0, 0.0, 0.0)
