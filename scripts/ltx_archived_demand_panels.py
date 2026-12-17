"""Read full integer partial panels with exact scale and conservative operand metadata."""

import gzip
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from audit_dyadic_reduction_partition import tail_enclosures
from dyadic_reduction_exactness import valuation


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-04-integer-partial-codec"
CAPTURE = PARENT / "ltx-integer-partial-arithmetic-20261203"
CALLS = (0, 9)
PANELS = (0, 15, 31)


def read_bound(path, entries):
    with path.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == entries[str(path.relative_to(PARENT))]
    return np.load(path, allow_pickle=False)


def bound_panel(codes, partials, exponents, archived):
    """The native codebook gives bounds without reading or reconstructing weights."""
    assert partials.shape[1] == 128
    simulated = np.ldexp(partials.astype(np.float32), exponents[:, None])
    assert simulated.dtype == np.float32
    assert simulated.tobytes() == archived.tobytes()
    common = int(exponents.min())
    vectors, bounds = [], []
    for row, dot, exponent in zip(codes.tolist(), partials.tolist(), exponents.tolist(), strict=True):
        shift = exponent - common
        minimum = min((valuation(abs(v)) for v in row if v), default=None)
        limit = (127 * sum(map(abs, row))) << shift
        unit = None if minimum is None else shift + minimum
        group = tuple(value << shift for value in dot)
        vectors.append(group)
        enclosure = []
        for value in group:
            assert -limit <= value <= limit
            if unit is None:
                assert value == 0
                enclosure.append((0, 0, None, 0))
            else:
                assert value % (1 << unit) == 0
                # Archived integer products supply the exact answer to the
                # modeled low-bit dot probe. We charge it when requested.
                residue = value % (1 << (unit + 1))
                enclosure.append((-limit, limit, unit, residue))
        bounds.append(tuple(enclosure))
    ordinary, phase = tail_enclosures(bounds)
    return tuple(vectors), ordinary, phase, 0, tuple(bounds), (256,) * len(vectors)


def panels():
    manifest = json.loads((PARENT / "evidence.json").read_bytes())
    entries = {item["archive"]: item["sha256"] for item in manifest["files"]}
    path = CAPTURE / "report.json.gz"
    packed = path.read_bytes()
    report_index = json.loads((PARENT / "index.json").read_bytes())
    indexed, = (f for f in report_index["files"] if f["archive"] == str(path.relative_to(PARENT)))
    with path.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == indexed["archive_sha256"]
    report = json.loads(gzip.decompress(packed))
    assert report["status"] == "complete"
    weight_records = {rec["key"]: rec for rec in report["weights"]}
    for index in CALLS:
        call = report["calls"][index]
        weight = weight_records[call["checkpoint_key"]]
        with read_bound(CAPTURE / weight["arrays"], entries) as metadata:
            exponents = metadata["weight_exponents"]
        with read_bound(CAPTURE / call["arrays"], entries) as sample:
            mantissa, source_shift = np.frexp(sample["source_scales"])
            assert (mantissa == 0.5).all()
            codes = sample["rne_source_codes"].reshape((*source_shift.shape, 256))
            partials = sample["rne_integer_partials"]
            scaled = sample["rne_scaled_partials"]
            assert codes.dtype == np.int8 and partials.dtype == np.int32
            assert np.abs(codes.astype(np.int16)).max() <= 127
            assert partials.shape == scaled.shape and exponents.shape[1] == partials.shape[2] // 128
            for sample_row in range(len(codes)):
                for panel in PANELS:
                    lanes = slice(panel*128, (panel+1)*128)
                    combined = (source_shift[sample_row] - 1 + exponents[:, panel]).astype(np.int32)
                    selected = bound_panel(codes[sample_row], partials[sample_row, :, lanes], combined,
                                           scaled[sample_row, :, lanes])
                    yield index, call["checkpoint_key"], sample_row, panel, selected
