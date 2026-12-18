"""Read fixed learned weights and matched captured input rows."""

import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
from zipfile import ZipFile

from whole_receiver_bounds import fixed
from whole_receiver_data import INPUT, load, npy


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/learned-column-observer-20261216/protocol.json"


def bf16(value):
    word, = struct.unpack("<I", struct.pack("<f", value))
    rounded = (word + 0x7fff + ((word >> 16) & 1)) & 0xffff0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def checked(path, expected):
    data = (ROOT / path).read_bytes()
    assert sha256(data).hexdigest() == expected
    return data


def captured(spec, *, return_source_exponent=False, selected_rows=None):
    report = json.loads(gzip.decompress(checked(spec["native_report"], spec["native_report_sha256"])))
    assert report["status"] == "complete" and report["native_repeat_matches_bytes"]
    call, = report["calls"]
    assert call["arrays_sha256"] == spec["native_archive_sha256"]
    count, channels, outputs = call["matrix_shape"]
    assert (count, channels, outputs) == (9216, 768, 128)
    if selected_rows is not None:
        indices = list(selected_rows)
        if not indices or any(not 0 <= index < count for index in indices):
            raise ValueError("Invalid selected rows")
    elif "contiguous_rows" in spec:
        size = spec["contiguous_rows"]
        if not 0 < size <= count:
            raise ValueError("Invalid contiguous prefix size")
        indices = list(range(size))
    else:
        count_sampled = spec["sample_rows"]
        indices = [i * (count - 1) // (count_sampled - 1) for i in range(count_sampled)]
    with ZipFile(io.BytesIO(checked(spec["native_archive"], spec["native_archive_sha256"]))) as archive:
        weight_header, weight = npy(archive.read("weight_kn.npy"))
        bias_header, bias = npy(archive.read("bias.npy"))
        source_header, source = npy(archive.read("source.npy"))
    assert [weight_header["shape"], bias_header["shape"], source_header["shape"]] == [
        (channels, outputs), (outputs,), (count, channels)
    ]
    assert all(header["descr"] == "<f4" for header in (weight_header, bias_header, source_header))
    kernel = list(map(list, zip(*struct.iter_unpack(f"<{outputs}f", weight), strict=True)))
    activation = [[bf16(x) for x in struct.unpack_from(f"<{channels}f", source, i * channels * 4)]
                  for i in indices]
    bias = list(struct.unpack(f"<{outputs}f", bias))
    raw_w, ew = fixed(kernel)
    rows, ex = fixed(activation)
    [offset], eb = fixed([bias])
    common = min(ew + ex, eb, spec["rms_epsilon_power"] // 2)
    weights = [[w << (ew + ex - common) for w in row] for row in raw_w]
    offset = [v << (eb - common) for v in offset]
    epsilon = outputs << (spec["rms_epsilon_power"] - 2 * common)
    metadata = dict(layer=call["layer"], selected=indices, common_exponent=common)
    if return_source_exponent:
        metadata["source_exponent"] = ex
    return weights, rows, offset, epsilon, metadata


def expansion(spec):
    checked(INPUT / "manifest.json", spec["weight_manifest_sha256"])
    w, manifest = load(ROOT)
    matrix, exponent = fixed(w)
    return matrix, dict(layer=manifest["layer"], original_k=manifest["shape"][1],
                        reconstructed_sha256=manifest["metadata"]["reconstructed_identity"]["sha256"],
                        exponent=exponent)
