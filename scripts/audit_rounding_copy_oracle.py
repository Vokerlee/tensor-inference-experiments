"""Independent IEEE-word decoding and routing DP for archived panel scores.

No producer module, NumPy, quantizer or receiving-product implementation is
used. This replays the portfolio optimum, not the original neural experiment.
"""

import argparse
import ast
import gzip
from hashlib import sha256
import json
from pathlib import Path
import struct
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-11-24-activation-rounding/activation-rounding-adjacent-operators-20261124"
HASHES = ("b2a08c8b1df66fce285a26b8f41c09232d666bea6ba05e9895f22b3b4bdf2296",
          "d414725790dc02cee85a4d35c60c6a2f03f9e7036921520bc047a040283ab5ed")


def integer_scores(tables):
    decoded = []
    powers = [0]
    for table in tables:
        rows = []
        for row in table:
            entries = []
            for value in row:
                word = struct.unpack("<Q", struct.pack("<d", value))[0]
                exponent = (word >> 52) & 2047
                fraction = word & ((1 << 52) - 1)
                if exponent == 2047 or (word >> 63 and word & ((1 << 63)-1)):
                    raise ValueError("finite nonnegative score required")
                mantissa = fraction if exponent == 0 else (1 << 52) + fraction
                power = -1074 if exponent == 0 else exponent - 1075
                if mantissa:
                    trailing = (mantissa & -mantissa).bit_length() - 1
                    mantissa >>= trailing
                    power += trailing
                    powers.append(power)
                entries.append((mantissa, power))
            rows.append(entries)
        decoded.append(rows)
    unit = min(powers)
    return unit, [[[a << (b-unit) if a else 0 for a, b in row] for row in table] for table in decoded]


def routing_optimum(scores, capacity):
    states = {0: 0}
    for panel in range(len(scores[0])):
        updated = {}
        for mask, cost in states.items():
            for candidate, row in enumerate(scores):
                next_mask = mask | (1 << candidate)
                value = cost + row[panel]
                if value < updated.get(next_mask, value + 1):
                    updated[next_mask] = value
        states = updated
    possibilities = []
    for mask, cost in states.items():
        subset = [j for j in range(len(scores)) if mask & (1 << j)]
        if len(subset) <= capacity:
            possibilities.append((cost, len(subset), subset))
    cost, _, subset = min(possibilities)
    return cost, subset


def read_scores(path, expected_shape):
    with zipfile.ZipFile(path) as archive:
        with archive.open("output_tile_receiving_sse.npy") as stream:
            assert stream.read(6) == b"\x93NUMPY"
            major, _ = stream.read(2)
            size = struct.unpack("<H" if major == 1 else "<I", stream.read(2 if major == 1 else 4))[0]
            header = ast.literal_eval(stream.read(size).decode())
            assert header == dict(descr="<f8", fortran_order=False, shape=expected_shape)
            data = stream.read()
    m, panels = expected_shape
    assert len(data) == 8*m*panels
    flat = [entry[0] for entry in struct.iter_unpack("<d", data)]
    return [flat[r*panels:(r+1)*panels] for r in range(m)]


def check_plan(plan, scores, capacity, k, bits):
    cost, subset = routing_optimum(scores, capacity)
    assert (plan["sse"], plan["subset"]) == (cost, subset)
    route = [min(subset, key=lambda j: (scores[j][p], j)) for p in range(len(scores[0]))]
    assert plan["route"] == route
    if "storage" in plan:
        count = len(subset)
        tags = 0 if count == 1 else (len(route)*(count-1).bit_length()+7)//8
        assert plan["storage"] == dict(code_bytes=count*((k*bits+7)//8),
                                        shared_scale_bytes=4*((k+31)//32), route_bytes=tags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    report = json.loads((directory / "report.json").read_text())
    assert report["status"] == "complete" and report["pool"] == [0, 1, 2, 4]
    assert report["capacities"] == [1, 2, 4] and report["new_products"] == 0
    raw_gz = (PARENT / "report.json.gz").read_bytes()
    raw = gzip.decompress(raw_gz)
    assert (sha256(raw_gz).hexdigest(), sha256(raw).hexdigest()) == HASHES
    parent = json.loads(raw)
    assert report["parent_hashes"] == list(HASHES)
    assert len(report["operators"]) == len(parent["operators"]) == 12
    summaries, cases, data_bytes = [], 0, 0
    for record, original in zip(report["operators"], parent["operators"], strict=True):
        assert (record["model"], record["layer"], record["shape_mnk"], record["operands_sha256"]) == (
            original["model"], original["layer"], original["shape_mnk"], original["operands_sha256"])
        m, n, k = original["shape_mnk"]
        panels = (n+127)//128
        tables = []
        for selected in record["inputs"]:
            rank, bits = selected["rank"], selected["bits"]
            old = [r for r in original["records"] if r["bits"] == bits and r.get("rank", 0) == rank
                   and r["method"] == ("nearest" if rank == 0 else "proxy")]
            assert len(old) == 1 and selected["sha256"] == old[0]["arrays_sha256"]
            path = PARENT / Path(old[0]["arrays"]).name
            assert selected["path"] == str(path.relative_to(ROOT))
            data = path.read_bytes()
            assert sha256(data).hexdigest() == selected["sha256"]
            data_bytes += len(data)
            tables.append(read_scores(path, (m, panels)))
        assert [(a["bits"], a["rank"]) for a in record["inputs"]] == [
            (b, r) for b in [4, 8] for r in [0, 1, 2, 4, 32]]
        exponent, arrays = integer_scores(tables)
        assert record["unit_exponent"] == exponent
        for offset, bits in [(0, 4), (5, 8)]:
            bit_record = record["bits"][str(bits)]
            assert len(bit_record["rows"]) == m
            for row, item in enumerate(bit_record["rows"]):
                scores = [arrays[offset+j][row] for j in range(4)]
                assert item["index"] == row and item["nearest"] == sum(scores[0])
                assert item["rank32"] == sum(arrays[offset+4][row])
                assert item["reference8"] == sum(arrays[5][row])
                assert set(item["plans"]) == {"1", "2", "4"}
                for capacity in [1, 2, 4]:
                    check_plan(item["plans"][str(capacity)], scores, capacity, k, bits)
                cases += 1
            aggregate = [[sum(arrays[offset+j][r][p] for r in range(m)) for p in range(panels)] for j in range(4)]
            for capacity in [1, 2, 4]:
                check_plan(bit_record["cohort_fixed_routes"][str(capacity)], aggregate, capacity, k, bits)
            rows = bit_record["rows"]
            totals = {str(c): sum(r["plans"][str(c)]["sse"] for r in rows) for c in [1, 2, 4]}
            reference = sum(r["reference8"] for r in rows)
            summaries.append(dict(model=record["model"], layer=record["layer"], bits=bits,
                                  shape_mnk=record["shape_mnk"], unit_exponent=exponent,
                                  nearest=sum(r["nearest"] for r in rows), rank32=sum(r["rank32"] for r in rows),
                                  reference8=reference, capacity_totals=totals,
                                  rows_dual_better_single=sum(r["plans"]["2"]["sse"] < r["plans"]["1"]["sse"] for r in rows),
                                  rows_dual_no_worse_reference8=sum(r["plans"]["2"]["sse"] <= r["reference8"] for r in rows),
                                  dual_to_single_ratio=totals["2"]/totals["1"] if totals["1"] else None,
                                  dual_to_reference8_ratio=totals["2"]/reference if reference else None))
    assert cases == report["source_row_bit_cases"] and data_bytes == report["input_npz_bytes"]
    result = dict(status="pass", source_row_bit_cases=cases, operator_bit_cases=len(summaries),
                  input_npz_bytes=data_bytes, summaries=summaries,
                  arithmetic_scope="independent word decoding and exact routing DP on recorded scores")
    (directory / "audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
