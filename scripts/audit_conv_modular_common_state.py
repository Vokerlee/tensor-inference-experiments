"""Check wrapped operand arithmetic, widths and memory-cut inventory."""

import argparse
from collections import Counter
from fractions import Fraction as F
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import zipfile

from lowbit_convolution_vector_contract import im2col, quantize, winograd


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-modular-common-state-20261216/protocol.json"
B = ((1, 0, -1, 0), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, 0, -1))
MODES = ("raw", "side_exact", "side_wrapped", "replace_exact", "replace_wrapped")


def audit_tile(record, formats):
    bits = record["bits"]
    tile = record["tile"]
    wrapped = record["carrier"]
    modulus = 2**bits
    half = modulus // 2
    assert all(-half <= value < half for row in tile for value in row)
    for x, column in enumerate(wrapped):
        a, b, c, d = (tile[y][x] for y in range(4))
        top = a - c if a >= c else a - c + modulus
        bottom = b - d if b >= d else b - d + modulus
        assert column == [top, b, c, bottom]
    exact = [[sum(B[i][u] * tile[u][v] * B[j][v] for u, v in product(range(4), repeat=2))
              for j in range(4)] for i in range(4)]
    assert exact == record["planes"]
    weights = ((F(1, 128), F(1, 8), F(1, 128)), (F(1, 16), F(1), F(1, 16)),
               (F(1, 128), F(1, 8), F(1, 128)))
    high = tuple(tuple(F(scalar, 64) for scalar in row) for row in tile)
    high_planes = tuple(tuple(F(scalar, 64) for scalar in row) for row in exact)
    for code, saved in zip(formats, record["outputs"], strict=True):
        direct = im2col(quantize(high, code, 1), weights)
        transformed = winograd(quantize(high_planes, code, 2), weights)
        assert tuple(map(F, saved[0])) == direct
        assert tuple(map(F, saved[1])) == transformed


def check_pair_record(row):
    bits = row["bits"]
    radix = 2**bits
    assert row["counters"] == dict(
        pairs=radix**2, carry=radix * (radix - 1) // 2,
        bad_signed_extension=radix**2 // 4, interior_residue_tuples=radix**2 // 2,
    )
    value, anchor, residual, exact, naive = row["witnesses"]["signed_extension"]
    assert residual == (value - anchor) % radix
    assert exact == value - anchor
    assert naive == residual - radix * (residual >= radix // 2)
    assert exact != naive
    # In the interior pair, adding the half-modulus to both codes
    # leaves both modular outputs unchanged.
    left, right = value % radix, anchor % radix
    before = ((left + right) % radix, (right - left) % radix)
    left2, right2 = (left + radix // 2) % radix, (right + radix // 2) % radix
    assert before == ((left2 + right2) % radix, (right2 - left2) % radix)
    assert (left, right) != (left2, right2)


def slots(work, rate):
    quotient, remainder = divmod(work, rate)
    return quotient + bool(remainder)


def check_projection(record):
    size, channels, _, _, _, _, prep_rate, _, bits, carry_rate, lifetime, budget = record["condition"]
    chunks = channels // 32
    starts = list(product(range(0, size - 2, 2), repeat=2))
    tile_count = len(starts)
    distinct_edges = set()
    for y, x in starts:
        for dy, dx in product((0, 1), range(4)):
            distinct_edges.add((y + dy, x + dx, y + dy + 2))
    assert tuple(row["mode"] for row in record["candidates"]) == MODES
    base_word = slots(bits, 8)
    exact_word = slots(bits + 1, 8)
    raw = channels * base_word * (size**2 if lifetime == "resident" else 16 * tile_count)
    candidates = []
    for row in record["candidates"]:
        mode = row["mode"]
        if mode == "raw":
            numbers = (raw, 0, 0, slots(32 * chunks * tile_count, prep_rate))
        else:
            side = mode.startswith("side")
            wrapped = mode.endswith("wrapped")
            edges = len(distinct_edges) if side and lifetime == "resident" else 8 * tile_count
            bytes_ = raw if side or lifetime == "resident" else 0
            if not side:
                bytes_ += 8 * tile_count * channels * base_word
            bytes_ += edges * channels * (base_word if wrapped else exact_word)
            pre = slots(edges * chunks, prep_rate)
            restore = 0 if side else slots(8 * tile_count * chunks, prep_rate)
            later = slots(24 * tile_count * chunks, prep_rate)
            if wrapped:
                later += slots(8 * tile_count * chunks, carry_rate)
            numbers = (bytes_, pre, restore, later)
        assert numbers == tuple(row[k] for k in ("state_bytes", "pre", "direct", "winograd"))
        if numbers[0] <= budget:
            candidates.append((max(numbers[2:]), numbers[1], numbers[0], mode))
    if lifetime == "resident":
        side_exact, side_wrapped, rep_exact, rep_wrapped = record["candidates"][1:]
        for side, replacement in ((side_exact, rep_exact), (side_wrapped, rep_wrapped)):
            assert side["state_bytes"] < replacement["state_bytes"]
            assert all(side[key] <= replacement[key] for key in ("pre", "direct", "winograd"))
    assert record["winner"] == (min(candidates)[-1] if candidates else None)


def reject(call):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError("Invalid record accepted by independent verifier")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    for name, digest in protocol["inputs"].items():
        payload = (ROOT / name).read_bytes()
        assert sha256(payload).hexdigest() == digest
        if name.endswith("protocol.json"):
            formats = json.loads(payload)["formats"]
        else:
            with zipfile.ZipFile(BytesIO(payload)) as archive:
                cases = json.loads(gzip.decompress(archive.read("schedules.json.gz")))["cases"]
    arithmetic = json.loads((args.directory / "arithmetic.json").read_bytes())
    projection = json.loads(gzip.decompress((args.directory / "projection.json.gz").read_bytes()))
    assert projection["protocol_sha256"] == sha256(raw).hexdigest()
    assert [row["bits"] for row in arithmetic["pairs"]] == protocol["exhaustive_pair_widths"]
    for row in arithmetic["pairs"]:
        check_pair_record(row)
    for row in arithmetic["tiles"]:
        audit_tile(row, formats)
    assert Counter(row["bits"] for row in arithmetic["tiles"]) == {4: 120, 8: 124, 16: 124}
    keys = {(*case["condition"], *combo) for case in cases for combo in product(
        protocol["workload_source_widths"], protocol["carry_checks_per_slot"],
        ("resident", "sealed"), protocol["source_cache_budgets_bytes"])}
    rows = projection["cases"]
    assert {tuple(row["condition"]) for row in rows} == keys and len(rows) == len(keys)
    winners = Counter()
    witnesses = {}
    for row in rows:
        check_projection(row)
        name = f'{row["condition"][-2]}/{row["winner"]}'
        winners[name] += 1
        witnesses.setdefault(name, row)
    first = arithmetic["tiles"][0]
    reject(lambda: audit_tile(first | {"planes": [[0] * 4] * 4}, formats))
    reject(lambda: check_projection(rows[0] | {"winner": "bad"}))
    reject(lambda: check_pair_record(arithmetic["pairs"][0] | {"counters": {}}))
    result = dict(pair_tests=sum(row["counters"]["pairs"] for row in arithmetic["pairs"]),
                  tiles=len(arithmetic["tiles"]), cut_cases=len(rows), rejected=3,
                  winners=dict(sorted(winners.items())), witnesses=witnesses)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "witnesses"}), flush=True)


if __name__ == "__main__":
    main()
