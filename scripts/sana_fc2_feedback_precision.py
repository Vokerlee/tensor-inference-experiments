"""Reconstruct selected native SANA FC2 projections from bounded weight ranges."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import struct
from urllib.request import urlopen

import numpy as np

from array_evidence_audit import digest, round_bf16, verify_array_identity
from grn_fc2_feedback_precision import convert, dot_segment, relative
from sana_prefix_source import read_range


ROOT = Path(__file__).resolve().parents[1]
CAPTURE = (ROOT / "reports/statistics/2026-12-02-sana-causal-projection-risk"
           / "sana-projection-capture-20261202")
FILENAME = "transformer/diffusion_pytorch_model.safetensors"
BLOCKS = (0, 14)
SHAPE = (1152, 2880)
WINDOW = 128
PATTERNS = {"once_8": (8,), "twice_8_16": (8, 16), "twice_12_20": (12, 20),
            "periodic_4": (4, 8, 12, 16, 20)}
DIVISORS = (128, 256)
MAX_HEADER = 1024**2
TENSOR_BYTES = 2 * SHAPE[0] * SHAPE[1]


def open_tree(checkpoint):
    host = "https://huggingface.co"
    repo, revision = checkpoint["repository"], checkpoint["revision"]
    tree = f"{host}/api/models/{repo}/tree/{revision}/transformer"
    with urlopen(tree, timeout=30) as response:
        payload = response.read(65537)
    assert len(payload) <= 65536
    entry = next(item for item in json.loads(payload) if item["path"] == FILENAME)
    assert entry["lfs"]["oid"] == checkpoint["files_sha256"][FILENAME]
    url = f"{host}/{repo}/resolve/{revision}/{FILENAME}"
    size = int(entry["size"])
    first = read_range(url + "?bounded_offset=0", 0, 7, maximum=8, total_bytes=size)
    length = struct.unpack("<Q", first)[0]
    assert 8 <= length <= MAX_HEADER
    header = read_range(url + "?bounded_offset=8", 8, 7 + length,
                        maximum=MAX_HEADER, total_bytes=size)
    return url, size, header, json.loads(header)


def fetch_tensor(entry, url, size, header, parsed):
    info = parsed[entry["checkpoint_key"]]
    assert info["dtype"] == "BF16" and info["shape"] == [*SHAPE, 1, 1]
    lo, hi = info["data_offsets"]
    assert hi - lo == TENSOR_BYTES
    start, stop = 8 + len(header) + lo, 8 + len(header) + hi
    data = read_range(url + f"?bounded_offset={start}", start, stop - 1,
                      maximum=TENSOR_BYTES, total_bytes=size)
    words = np.frombuffer(data, dtype="<u2").reshape(SHAPE)
    bf16 = (words.astype(np.uint32) << 16).view(np.float32)
    verify_array_identity(bf16, entry["weight_identity"])
    return bf16.astype(np.float64), dict(tensor=entry["checkpoint_key"],
                                           slice=[start, stop - 1], bytes=len(data), sha256=sha256(data).hexdigest(),
                                           identity=entry["weight_identity"])


def load_rows(call):
    path = CAPTURE / call["arrays"]
    assert digest(path) == call["arrays_sha256"]
    with np.load(path, allow_pickle=False) as archive:
        source, skip, gate, native = (archive[name] for name in
                                     ("source_rows", "skip_rows", "gate", "native_projection_rows"))
    for rows in (source, skip, gate, native):
        assert np.array_equal(rows.view(np.uint32), round_bf16(rows).view(np.uint32))
    assert source.shape[1] == SHAPE[1] and native.shape == skip.shape == (len(source), SHAPE[0])
    assert gate.size == SHAPE[0]
    return source, skip, gate.reshape(SHAPE[0]), native


def replay(source, w, pattern, mode):
    state = np.zeros((len(source), SHAPE[0]), dtype=np.float32)
    history = []
    first = 0
    if isinstance(mode, str):
        mode = (mode,) * len(pattern)
    assert len(mode) == len(pattern)
    for checkpoint, end in enumerate((*[k * WINDOW for k in pattern], SHAPE[1])):
        state = dot_segment(source, w, first, end, state)
        first = end
        if end == SHAPE[1]:
            break
        counts = []
        for row in state:
            fallbacks = 0
            for index in range(0, SHAPE[0], WINDOW):
                region = row[index:index + WINDOW]
                packed = convert(region, mode[checkpoint])
                if packed is None:
                    fallbacks += 1
                else:
                    region[:] = packed
            counts.append(fallbacks)
        history.append(counts)
    return state, history


def residual(skip, projected, gate):
    return round_bf16(skip + round_bf16(round_bf16(projected) * gate))


def layernorm(x):
    first = x.astype(np.float64)
    centered = first - np.mean(first, axis=-1, keepdims=True)
    return centered / np.sqrt(np.mean(centered**2, axis=-1, keepdims=True) + 1e-6)


def evaluate(call, weight):
    source, skip, gate, native = load_rows(call)
    wide, _ = replay(source, weight, (), "fp32")
    reference = residual(skip, wide, gate)
    captured = residual(skip, native, gate)
    current = layernorm(reference)
    archived_error = [relative(a, b) for a, b in zip(reference, captured, strict=True)]
    assert max(archived_error) < 1 / 128
    outcomes = {}
    for key, pattern in PATTERNS.items():
        modes = {}
        for mode in ("fp32", "bf16", "fp16", "int8"):
            if mode == "fp32":
                regenerated, _ = replay(source, weight, pattern, mode)
                assert np.array_equal(regenerated.view(np.uint32), wide.view(np.uint32))
                continue
            observed, fallback = replay(source, weight, pattern, mode)
            output = residual(skip, observed, gate)
            next_input = layernorm(output)
            errors = [{"residual": relative(a, b), "normalized": relative(c, d),
                       "fallbacks": sum(record[row] for record in fallback)}
                      for row, (a, b, c, d) in enumerate(zip(output, reference, next_input, current, strict=True))]
            modes[mode] = errors
        outcomes[key] = dict(blocks=pattern, modes=modes)
    return dict(block=call["block"], arrays_sha256=call["arrays_sha256"], outcomes=outcomes,
                reference_to_native=archived_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = CAPTURE / "report.json.gz"
    archived = json.loads(gzip.decompress(manifest.read_bytes()))
    assert archived["status"] == "complete" and archived["read_only_capture_matches_native_bytes"]
    checkpoint = archived["checkpoint"]
    url, size, header, parsed = open_tree(checkpoint)
    weights = []
    results = []
    for block in BLOCKS:
        entry = next(item for item in archived["weights"] if item["block"] == block)
        w, info = fetch_tensor(entry, url, size, header, parsed)
        weights.append(info)
        rows = [evaluate(call, w) for call in archived["calls"] if call["block"] == block]
        assert len(rows) == 2
        results.extend(rows)
        print(block, info["bytes"], max(max(row["reference_to_native"]) for row in rows), flush=True)
    payload = dict(status="complete", capture_sha256=digest(manifest), revision=checkpoint["revision"],
                   full_file_sha_from_lfs_metadata=checkpoint["files_sha256"][FILENAME],
                   header_sha256=sha256(header).hexdigest(), downloaded_weights=sum(x["bytes"] for x in weights),
                   weights=weights, divs=DIVISORS, results=results)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(payload, indent=2) + chr(10))


if __name__ == "__main__":
    main()
