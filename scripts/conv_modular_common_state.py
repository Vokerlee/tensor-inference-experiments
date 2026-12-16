"""Exact shared operand carriers for delayed im2col/Winograd selection."""

import argparse
from collections import Counter
from fractions import Fraction as F
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import random
import zipfile

from lowbit_convolution_vector_contract import BT, im2col, quantize, transform, winograd


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-modular-common-state-20261216/protocol.json"


def signed(code, bits):
    half = 1 << (bits - 1)
    return code - 2 * half if code >= half else code


def encode_pair(value, anchor, bits):
    modulus = 1 << bits
    return (value - anchor) & (modulus - 1), anchor


def decode_pair(state, bits):
    residual, anchor = state
    modulus = 1 << bits
    biased = anchor + modulus // 2
    carry = int(biased + residual >= modulus)
    recovered = (biased + residual) % modulus - modulus // 2
    return recovered, residual - carry * modulus, carry


def encode_tile(tile, bits):
    columns = []
    mask = (1 << bits) - 1
    for a, b, c, d in zip(*tile, strict=True):
        top, _ = encode_pair(a, c, bits)
        bottom = (b - d) & mask
        columns.append((top, b, c, bottom))
    return columns


def decode_tile(columns, bits):
    spatial, vertical = [], []
    modulus = 1 << bits
    for top, b, c, bottom in columns:
        a, t, _ = decode_pair((top, c), bits)
        biased_b = b + modulus // 2
        borrow = int(biased_b < bottom)
        d = (biased_b - bottom) % modulus - modulus // 2
        q = bottom - borrow * modulus
        spatial.append((a, b, c, d))
        vertical.append((t, b + c, c - b, q))
    return tuple(zip(*spatial)), tuple(zip(*vertical))


def horizontal(tile):
    return tuple((a - c, b + c, c - b, b - d) for a, b, c, d in tile)


def exhaustive_pairs(bits):
    half = 1 << (bits - 1)
    mask = 2 * half - 1
    counters = Counter()
    witnesses = {}
    interior = Counter()
    for value, anchor in product(range(-half, half), repeat=2):
        state = encode_pair(value, anchor, bits)
        decoded, delta, carry = decode_pair(state, bits)
        assert decoded == value and delta == value - anchor
        counters["pairs"] += 1
        counters["carry"] += carry
        naive = signed(state[0], bits)
        if naive != delta:
            counters["bad_signed_extension"] += 1
            witnesses.setdefault("signed_extension", [value, anchor, state[0], delta, naive])
        residue = ((value + anchor) & mask, (anchor - value) & mask)
        interior[residue] += 1
        # 2*value determines all but its sign bit. The stored sign
        # selects one of the two modular preimages.
        value_payload = ((residue[0] - residue[1]) & mask) // 2 + half * (value < 0)
        reconstructed = signed(value_payload, bits)
        assert reconstructed == value
        assert signed((value_payload + residue[1]) & mask, bits) == anchor
    assert set(interior.values()) == {2}
    counters["interior_residue_tuples"] = len(interior)
    return dict(bits=bits, counters=dict(counters), witnesses=witnesses)


def samples(bits):
    half = 1 << (bits - 1)
    rng = random.Random(103 + bits)
    extremes = (-half, -half + 1, -1, 0, 1, half - 2, half - 1)
    for index in range(120):
        if index < 60:
            yield tuple(tuple(rng.choice(extremes) for _ in range(4)) for _ in range(4))
        else:
            yield tuple(tuple(rng.randrange(-half, half) for _ in range(4)) for _ in range(4))


def arithmetic(protocol, numeric):
    pairs = [exhaustive_pairs(bits) for bits in protocol["exhaustive_pair_widths"]]
    records = []
    witness_source = tuple(int(F(value) * 64) for value in numeric["source_row"])
    for bits in protocol["stress_tile_widths"]:
        tiles = list(samples(bits))
        if bits >= 8:
            tiles.extend(tuple(tuple(witness_source[(x + shift) % 4] for x in range(4))
                               for _ in range(4)) for shift in range(4))
        for index, tile in enumerate(tiles):
            carrier = encode_tile(tile, bits)
            source, vertical = decode_tile(carrier, bits)
            planes = horizontal(vertical)
            assert source == tile and planes == transform(BT, tile)
            # Exact lattice scale 2^-6. Both quantization positions retain
            # their original codes because the data reaching them agree.
            scaled = tuple(tuple(F(value, 64) for value in row) for row in source)
            transformed = tuple(tuple(F(value, 64) for value in row) for row in planes)
            ref_scaled = tuple(tuple(F(value, 64) for value in row) for row in tile)
            weights = ((F(1, 128), F(1, 8), F(1, 128)), (F(1, 16), F(1), F(1, 16)),
                       (F(1, 128), F(1, 8), F(1, 128)))
            outputs = []
            for fmt in numeric["formats"]:
                direct = im2col(quantize(scaled, fmt, 1), weights)
                fast = winograd(quantize(transformed, fmt, 2), weights)
                assert direct == im2col(quantize(ref_scaled, fmt, 1), weights)
                assert fast == winograd(quantize(transform(BT, ref_scaled), fmt, 2), weights)
                outputs.append([list(map(str, direct)), list(map(str, fast))])
            records.append(dict(bits=bits, index=index, tile=tile, carrier=carrier,
                                planes=planes, outputs=outputs))
    return dict(pairs=pairs, tiles=records)


def ceil_div(n, d):
    return (n + d - 1) // d


def inventory(size, channels, bits, transform_rate, carry_rate, lifetime):
    tiles = ((size - 2) // 2)**2
    groups = channels // 32
    raw_per = ceil_div(bits, 8)
    exact_per = ceil_div(bits + 1, 8)
    # Vertical operations from a given top row can be shared across
    # horizontal tiles only when the backing source cache is retained.
    unique_edges = 2 * ((size - 2) // 2) * size
    raw_base = size**2 * channels * raw_per if lifetime == "resident" else tiles * 16 * channels * raw_per
    rows = []
    for mode in ("raw", "side_exact", "side_wrapped", "replace_exact", "replace_wrapped"):
        side = mode.startswith("side")
        replace = mode.startswith("replace")
        wrapped = mode.endswith("wrapped")
        # Side buffers refer to shared original coordinates; replacements
        # are independently captured tile states.
        horizontal_reuse = side and lifetime == "resident"
        edges = unique_edges if horizontal_reuse else 8 * tiles
        aux = edges * channels * (raw_per if wrapped else exact_per)
        if mode == "raw":
            held = raw_base
        elif side:
            held = raw_base + aux
        elif lifetime == "resident":
            held = raw_base + 8 * tiles * channels * raw_per + aux
        else:
            held = 8 * tiles * channels * raw_per + aux
        pre = ceil_div(edges * groups, transform_rate) if mode != "raw" else 0
        direct = ceil_div(8 * tiles * groups, transform_rate) if replace else 0
        winograd = ceil_div((32 if mode == "raw" else 24) * tiles * groups, transform_rate)
        winograd += ceil_div(8 * tiles * groups, carry_rate) if wrapped else 0
        rows.append(dict(mode=mode, state_bytes=held, pre=pre, direct=direct, winograd=winograd))
    return rows


def project(protocol, late):
    rows = []
    for case in late["cases"]:
        size, channels, layout, port, width, engine, transform_rate, vector = case["condition"]
        for bits, carry, lifetime in product(protocol["workload_source_widths"],
                                             protocol["carry_checks_per_slot"],
                                             ("resident", "sealed")):
            table = inventory(size, channels, bits, transform_rate, carry, lifetime)
            for budget in protocol["source_cache_budgets_bytes"]:
                eligible = [row for row in table if row["state_bytes"] <= budget]
                best = min(eligible, key=lambda row: (max(row["direct"], row["winograd"]),
                                                      row["pre"], row["state_bytes"], row["mode"]),
                           default=None)
                rows.append(dict(condition=(size, channels, layout, port, width, engine,
                                            transform_rate, vector, bits, carry, lifetime, budget),
                                 candidates=table, winner=best["mode"] if best else None))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    docs = {}
    for location, digest in protocol["inputs"].items():
        payload = (ROOT / location).read_bytes()
        assert sha256(payload).hexdigest() == digest
        if location.endswith("protocol.json"):
            docs["numeric"] = json.loads(payload)
        else:
            with zipfile.ZipFile(BytesIO(payload)) as archive:
                docs["late"] = json.loads(gzip.decompress(archive.read("schedules.json.gz")))
    evidence = arithmetic(protocol, docs["numeric"])
    projection = project(protocol, docs["late"])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "arithmetic.json").write_text(json.dumps(evidence, separators=(",", ":")) + "\n")
    payload = json.dumps(dict(protocol_sha256=sha256(raw).hexdigest(), cases=projection),
                         separators=(",", ":")).encode() + b"\n"
    (args.output / "projection.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"Produced {len(evidence['tiles'])} exact tile witnesses and {len(projection)} preparation-cut cases",
          flush=True)


if __name__ == "__main__":
    main()
