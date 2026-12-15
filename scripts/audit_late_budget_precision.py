"""Independent integer/source audit; no candidate or producer imports."""

import argparse
import ast
from collections import Counter, defaultdict
import copy
from fractions import Fraction as F
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import subprocess
import zipfile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path("reports/statistics/2026-12-04-packet-heldout/cpu-grn-heldout-fine8-200-holdout-20261204/fine8-sources-000.npz")
ARCHIVE_SHA = "2db144367f8151c39aa9f716c53da3dfc0f10b1a3dcbde9d5f3f8bfcf1467238"
Q = (1, 3, 7, 15, 31, 63, 127)
UNIT = 1 << 133


def power(e):
    return F(2 ** e) if e >= 0 else F(1, 2 ** -e)


def integer(word):
    assert type(word) is int and 0 <= word < 65536
    field, low = (word & 32767) // 128, word % 128
    assert field < 255
    value = low if field == 0 else (128 + low) * (1 << (field - 1))
    return -value if word >= 32768 else value


def rounded(n, d):
    sign = -1 if n < 0 else 1
    whole, rem = divmod(abs(n), d)
    if rem > d - rem or (rem == d - rem and whole % 2):
        whole += 1
    return sign * whole


def conversion(word):
    sign, magnitude = word & 0x80000000, word & 0x7FFFFFFF
    assert magnitude < 0x7F800000
    upper, lower = divmod(magnitude, 65536)
    if lower > 32768 or (lower == 32768 and upper % 2):
        upper += 1
    assert upper < 0x7F80
    return upper + (32768 if sign else 0)


def source_array(z, name, dtype, shape):
    data = z.read(name)
    assert data[:6] == b"\x93NUMPY" and data[6:8] in (b"\1\0", b"\2\0")
    size = 2 if data[6] == 1 else 4
    length = int.from_bytes(data[8:8 + size], "little")
    header_end = 8 + size + length
    assert 0 < length < 65536
    assert ast.literal_eval(data[8 + size:header_end].decode("latin1")) == dict(descr=dtype, fortran_order=False, shape=shape)
    code = "I" if dtype == "<f4" else "q"
    payload = data[header_end:]
    assert len(payload) == math.prod(shape) * struct.calcsize(code)
    return tuple(x[0] for x in struct.iter_unpack("<" + code, payload))


def expected_inputs():
    archive = ROOT / ARCHIVE
    assert archive.stat().st_size == 4538816 and sha256(archive.read_bytes()).hexdigest() == ARCHIVE_SHA
    expected, paired = [], []
    with zipfile.ZipFile(archive) as z:
        for layer in (0, 1, 2):
            stem = "grn_" + str(layer).zfill(5)
            indices = source_array(z, stem + "_sample_indices.npy", "<i8", (4,))
            assert indices == (0, 1045, 2090, 3135)
            values = source_array(z, stem + "_sample_result.npy", "<f4", (4, 384))
            for row in range(4):
                words = [conversion(values[row * 384 + j]) for j in range(384)]
                ids = []
                for g, (start, end) in enumerate(((0, 256), (256, 384))):
                    identity = f"real-l{layer}-r{row}-g{g}"
                    origin = dict(kind="real", layer=f"stages.0.blocks.{layer}.mlp.fc2", input_index=0,
                                  spatial_index=indices[row], row=row, group=g, fp32_preparation_values=end - start)
                    expected.append((identity, tuple(words[start:end]), origin))
                    ids.append(identity)
                paired.append((f"real-l{layer}-r{row}", ids))
    for n in (128, 256):
        for h in (1, 127, 128, 1024, 16256, 16656, 17020, 32639):
            words = [h, 0, 32768, 1, 32769, h + 32768, h - 1, h - 1 + 32768]
            words += [((j * 257 + h * 17) % (h + 1)) + (j % 2) * 32768 for j in range(8, n)]
            expected.append((f"stress-{n}-{h}", tuple(words), dict(kind="stress", count=n, maximum_word=h)))
    expected.extend([
        ("witness-prefix", (16576, 16384) + (0,) * 126, dict(kind="witness", role="prefix")),
        ("witness-A", (16576, 16384) + (0,) * 254, dict(kind="witness", role="A")),
        ("witness-B", (16576,) + (0,) * 255, dict(kind="witness", role="B")),
    ])
    paired += [("witness-A", ["witness-prefix", "witness-A"]),
               ("witness-B", ["witness-prefix", "witness-B"])]
    assert len(expected) == 43 and len(paired) == 14
    return expected, paired


def menu_reference():
    denominator = 2 * math.lcm(*Q)
    cuts = sorted({odd * (denominator // (2 * q)) for q in Q for odd in range(1 - 2 * q, 2 * q, 2)})
    assert len(cuts) == 462
    def labels(n, d):
        return tuple(rounded(q * n, d) for q in Q)
    endpoints = [-denominator, *cuts, denominator]
    cells = [dict(upper=b, closed=i == len(endpoints) - 2, codes=labels(a + b, 2 * denominator))
             for i, (a, b) in enumerate(zip(endpoints, endpoints[1:]))]
    singles = {}
    for i, point in enumerate(cuts):
        row = labels(point, denominator)
        if row == cells[i]["codes"]:
            cells[i]["closed"] = True
        elif row != cells[i + 1]["codes"]:
            singles[i] = dict(upper=point, closed=True, codes=row)
    regions = []
    for i, cell in enumerate(cells):
        regions.append(cell)
        if i in singles:
            regions.append(singles[i])
    assert len(regions) == 465
    rows, fibres = {}, defaultdict(list)
    for region in regions:
        row = region["codes"]
        identity = 247 + sum(row)
        assert identity not in rows or rows[identity] == row
        rows[identity] = row
        fibres[row[-1]].append(region)
    table = b"".join(bytes([1]) + struct.pack("<7b", *rows[i]) if i in rows else b"\0" * 8 for i in range(495))
    assert len(rows) == 465 and len(table) == 3960
    return table, denominator, fibres


def old_classifier(values, maximum, denominator, fibres):
    work = dict(master_evaluations=len(values), extra_normalized_ratios=len(values), boundary_queries=0, relation_tests=0)
    for value in values:
        master = rounded(127 * value, maximum)
        choices = fibres[master]
        lo, hi = 0, len(choices) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            cell = choices[mid]
            work["boundary_queries"] += 1
            work["relation_tests"] += 1
            less = value * denominator < cell["upper"] * maximum
            at = False
            if not less:
                work["relation_tests"] += 1
                at = value * denominator == cell["upper"] * maximum and cell["closed"]
            if less or at:
                hi = mid
            else:
                lo = mid + 1
        assert choices[lo]["codes"] == tuple(rounded(q * value, maximum) for q in Q)
    return work


def fields(data, widths):
    count = sum(widths)
    assert len(data) == (count + 7) // 8, "metadata truncation"
    bits = [(byte >> bit) & 1 for byte in data for bit in range(8)]
    assert not any(bits[count:]), "metadata padding"
    result, start = [], 0
    for width in widths:
        result.append(sum(bits[start + j] << j for j in range(width)))
        start += width
    return tuple(result)


def ids(data, n):
    assert len(data) == (9 * n + 7) // 8
    bits = [(byte >> bit) & 1 for byte in data for bit in range(8)]
    assert not any(bits[9 * n:])
    return tuple(sum(bits[9 * i + j] << j for j in range(9)) for i in range(n))


def frac(value):
    assert isinstance(value, list) and len(value) == 2 and value[1] > 0
    result = F(*value)
    assert [result.numerator, result.denominator] == value, "noncanonical rational"
    return result


def choose(rows, budget):
    admitted = [r for r in rows if r["error"] <= budget]
    return min(admitted, key=lambda r: (r["cost"], *r["widths"])) if admitted else None


def read_plan(row):
    if row is None:
        return None
    assert set(row) == {"widths", "cost", "error"}
    return dict(widths=row["widths"], cost=row["cost"], error=frac(row["error"]))


def validate(records, blobs, clients, expected, pairings, menu):
    table, denominator, fibres = menu
    assert blobs["table"] == table, "table differs"
    assert len(records) == len(expected), "missing/extra blocks"
    position = {name: 0 for name in ("sources", "payloads", "metadata", "codes")}
    references = {}
    totals = Counter()
    stored, raw = 0, 0
    for record, (identity, words, origin) in zip(records, expected):
        assert record["id"] == identity and record["origin"] == origin, "block reassociation"
        n = len(words)
        assert record["count"] == n
        data = {}
        for name, field in (("sources", "source"), ("payloads", "payload"), ("metadata", "metadata"), ("codes", "codes")):
            descriptor = record[field]
            assert descriptor["offset"] == position[name] and descriptor["bytes"] >= 0
            end = position[name] + descriptor["bytes"]
            assert end <= len(blobs[name])
            data[name] = blobs[name][position[name]:end]
            position[name] = end
        assert data["sources"] == struct.pack("<" + "H" * n, *words), "wrong source word"
        values = tuple(map(integer, words))
        maximum = max(map(abs, values))
        header = max(w & 32767 for w in words)
        codes = [tuple(rounded(q * v, maximum) if maximum else 0 for q in Q) for v in values]
        assert data["codes"] == struct.pack("<" + "b" * (7 * n), *(v for row in codes for v in row))
        if maximum:
            retained_ids = ids(data["payloads"], n)
            for identifier, row in zip(retained_ids, codes):
                assert 0 <= identifier < 495 and table[8 * identifier] == 1, "invalid ID"
                assert tuple(struct.unpack("<7b", table[8 * identifier + 1:8 * identifier + 8])) == row, "wrong ID"
        else:
            assert data["payloads"] == b"" and data["metadata"] == b"\0\0"
        exponent = maximum.bit_length() - 1 - 133 if maximum else -133
        bound_bits = (n - 1).bit_length()
        tail_bits = 0 if exponent <= -125 else max(0, 2 * exponent + 250 + bound_bits)
        widths = (16, *((bound_bits + 30,) * 7), bound_bits + 32, tail_bits) if maximum else (16,)
        assert record["profile"]["field_widths"] == list(widths)
        packed = fields(data["metadata"], widths)
        assert packed[0] == header
        if not maximum:
            packed = (0,) * 10
        peak = F(maximum, UNIT) / power(exponent - 15)
        assert peak.denominator == 1
        bulk_counters, source_counter, tail_counter = [0] * 7, 0, 0
        bulk = 0
        for value, row in zip(values, codes):
            if abs(value) >= power(exponent + 125):
                x = F(value, UNIT) / power(exponent - 15)
                assert x.denominator == 1
                bulk += 1
                source_counter += x.numerator ** 2
                for j, q in enumerate(Q):
                    bulk_counters[j] += (q * x.numerator - peak.numerator * row[j]) ** 2
            else:
                tail_counter += value * value
        assert packed[1:] == (*bulk_counters, source_counter, tail_counter), "corrupt counter"
        errors = [F(sum((q * v - maximum * row[j]) ** 2 for v, row in zip(values, codes)), q * q * UNIT * UNIT)
                  for j, q in enumerate(Q)]
        energy = F(sum(v * v for v in values), UNIT * UNIT)
        profile = record["profile"]
        assert profile["maximum_word"] == header
        assert [frac(x) for x in profile["errors"]] == errors and frac(profile["energy"]) == energy
        assert profile["bulk_counters"] == bulk_counters and profile["source_counter"] == source_counter and profile["tail_counter"] == tail_counter
        expected_work = dict(source_values=n, input_word_validation_values=n, source_decodes=n if maximum else 0,
            tail_membership_tests=n if maximum else 0, bulk_grid_queries=bulk, bulk_numerator_shifts=7 * bulk,
            bulk_numerator_subtractions=7 * bulk, bulk_peak_shifts=7 * bulk,
            maximum_magnitude_queries=n, maximum_source_read_bytes=2 * n,
            post_maximum_source_read_bytes=2 * n if maximum else 0, transient_raw_group_bytes=2 * n,
            bulk_values=bulk, tail_values=n - bulk if maximum else 0, code_evaluations=7 * bulk,
            sum_id_additions=7 * bulk, bulk_residual_products=7 * bulk,
            bulk_residual_squares=7 * bulk, bulk_counter_additions=7 * bulk,
            bulk_source_squares=bulk, bulk_source_additions=bulk, tail_squares=n - bulk if maximum else 0,
            tail_alignments=n - bulk if maximum else 0, tail_counter_additions=n - bulk if maximum else 0)
        assert record["work"] == expected_work, "work ledger differs"
        totals.update(expected_work)
        bounds = [F(n * maximum * maximum, 4 * q * q * UNIT * UNIT) for q in Q]
        assert all(e <= b for e, b in zip(errors, bounds))
        expected_baselines = dict(raw16_bytes=2 * n, raw_with_same_profile_bytes=2 * n + len(data["metadata"]),
            code_only9_bytes=(9 * n + 7) // 8 + 2, unchanged8plus2_bytes=(10 * n + 7) // 8 + 2,
            all_scale11_bytes=(11 * n + 7) // 8 + 2,
            early_direct_bytes={str(b): (b * n + 7) // 8 + 2 for b in range(2, 9)},
            all_seven_outputs_bytes=sum((b * n + 7) // 8 for b in range(2, 9)) + 2,
            changed_contract_nested8_bytes=n + 2, complete_state_bytes=len(data["payloads"]) + len(data["metadata"]),
            code_only_classifier_work=old_classifier(values, maximum, denominator, fibres) if maximum else {},
            max_only_bounds=[[b.numerator, b.denominator] for b in bounds])
        assert record["baselines"] == expected_baselines, "baseline mismatch"
        references[identity] = dict(n=n, errors=errors, energy=energy, bounds=bounds)
        stored += expected_baselines["complete_state_bytes"]
        raw += 2 * n
    assert all(position[name] == len(blobs[name]) for name in position), "unbound payload suffix"
    assert len(clients) == len(pairings)
    points_total = 0
    for client, (identity, names) in zip(clients, pairings):
        assert client["id"] == identity and client["blocks"] == names
        left, right = [references[name] for name in names]
        energy = left["energy"] + right["energy"]
        assert frac(client["energy"]) == energy
        rows = [dict(widths=[a, b], cost=left["n"] * a + right["n"] * b,
                     error=left["errors"][a - 2] + right["errors"][b - 2]) for a in range(2, 9) for b in range(2, 9)]
        assert [read_plan(row) for row in client["plans"]] == rows
        frontier = [r for r in rows if not any(o["cost"] <= r["cost"] and o["error"] <= r["error"]
                     and (o["cost"] < r["cost"] or o["error"] < r["error"]) for o in rows)]
        assert [read_plan(r) for r in client["pareto"]] == frontier
        cuts = sorted({F(0), *(r["error"] for r in rows)})
        points = sorted({*cuts, *((a + b) / 2 for a, b in zip(cuts, cuts[1:])), cuts[-1] + 1})
        assert len(client["observations"]) == len(points)
        bounded = [dict(r, error=left["bounds"][r["widths"][0] - 2] + right["bounds"][r["widths"][1] - 2]) for r in rows]
        for observed, budget in zip(client["observations"], points):
            assert frac(observed["budget"]) == budget
            assert read_plan(observed["selected"]) == choose(rows, budget), "wrong budget endpoint"
            alpha = budget / energy if energy else F(0)
            assert frac(observed["relative_squared_tolerance"]) == alpha
            assert read_plan(observed["relative_selected"]) == choose(rows, alpha * energy)
            assert read_plan(observed["max_only_selected"]) == choose(bounded, budget)
        if identity in ("witness-A", "witness-B"):
            assert choose(rows, F(4))["widths"] == ([3, 2] if identity.endswith("A") else [2, 2])
        points_total += len(points)
    return dict(blocks=len(records), clients=len(clients), source_values=sum(len(words) for _, words, _ in expected),
                fresh_queries=7 * sum(len(words) for _, words, _ in expected),
                allocation_plans=len(clients) * 49, budget_points=points_total, work=dict(totals),
                retained_bytes=stored, raw16_bytes=raw)


def run(directory):
    directory = directory.resolve()
    directory.relative_to(ROOT / "results")
    load = lambda name: json.loads((directory / name).read_text())
    records, clients, report, controls = [load(name + ".json") for name in ("blocks", "clients", "report", "controls")]
    blobs = {name: (directory / (name + ".bin")).read_bytes() for name in ("sources", "payloads", "metadata", "codes", "table")}
    expected, pairings = expected_inputs()
    menu = menu_reference()
    summary = validate(records, blobs, clients, expected, pairings, menu)
    assert report["status"] == "complete" and report["schema"] == "late-budget-precision-v1"
    assert report["input"]["path"] == ARCHIVE.as_posix() and report["input"]["sha256"] == ARCHIVE_SHA and report["input"]["bytes"] == 4538816
    assert report["table_bytes"] == 3960 and report["source_preparation_values"] == 4608
    for key, value in summary.items():
        assert report[key] == value, "aggregate differs: " + key
    assert report["source_revision"] == subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    assert set(report["source_hashes"]) == {"late_budget_precision.py", "probe_late_budget_precision.py",
        "audit_late_budget_precision.py", "range_menu_carrier.py", "research_log_capsule.py"}
    for n, byte_bound in ((128, 248), (256, 393)):
        extreme = next(r for r in records if r["id"] == f"stress-{n}-32639")
        assert extreme["baselines"]["complete_state_bytes"] == byte_bound
    for name, expected_sha in report["source_hashes"].items():
        assert sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == expected_sha
    assert report["per_count"] == {str(n): dict(blocks=sum(r["count"] == n for r in records),
        state_bytes=sorted({r["baselines"]["complete_state_bytes"] for r in records if r["count"] == n})) for n in (128, 256)}
    assert controls["zero"] == dict(count=128, payload_hex="", metadata_hex="0000", errors=[[0, 1]] * 7, energy=[0, 1])
    errors = []
    for q in Q:
        errors.append(sum((F(x) - F(63 * rounded(q * x, 63), q)) ** 2 for x in (63, 1)))
    assert [frac(v) for v in controls["nonmonotone"]["errors"]] == errors
    assert controls["nonmonotone"]["words"] == [0x427C, 0x3F80] and errors[5] == 0 and errors[6] == F(1, 127 ** 2)
    assert controls["witness_expected"] == {"witness-A": [3, 2], "witness-B": [2, 2]}
    assert controls["parser_rejections"] == {name: True for name in (
        "invalid_id", "payload_padding", "metadata_padding", "truncated_metadata",
        "field_overflow", "nonfinite_source", "preparation_overflow", "preparation_nan")}
    assert controls["preparation_cases"] == [[0x3F808000, 0x3F80], [0x3F818000, 0x3F82],
                                            [0x00008000, 0], [0x80008000, 0x8000]]
    assert all(conversion(word) == expected for word, expected in controls["preparation_cases"])
    damage = {}
    for name in ("missing_block", "reassociated_block", "wrong_source_word", "wrong_id", "corrupt_tail", "corrupt_bulk", "truncated_metadata", "wrong_budget_endpoint"):
        rr, bb, cc = copy.deepcopy(records), dict(blobs), copy.deepcopy(clients)
        if name == "missing_block":
            rr.pop()
        elif name == "reassociated_block":
            rr[1] = copy.deepcopy(rr[0])
        elif name in ("wrong_source_word", "wrong_id", "corrupt_bulk"):
            field, offset = {"wrong_source_word": ("sources", 0), "wrong_id": ("payloads", 0), "corrupt_bulk": ("metadata", 2)}[name]
            data = bytearray(bb[field]); data[offset] ^= 1; bb[field] = bytes(data)
        elif name == "corrupt_tail":
            r = next(r for r in rr if r["profile"]["field_widths"][-1])
            offset = sum(r["profile"]["field_widths"][:-1])
            data = bytearray(bb["metadata"])
            data[r["metadata"]["offset"] + offset // 8] ^= 1 << (offset % 8)
            bb["metadata"] = bytes(data)
        elif name == "truncated_metadata":
            bb["metadata"] = bb["metadata"][:-1]
        else:
            c = next(c for c in cc if c["id"] == "witness-A")
            point = next(o for o in c["observations"] if frac(o["budget"]) == 4)
            point["selected"] = next(r for r in c["plans"] if r["widths"] == [2, 2])
        try:
            validate(rr, bb, cc, expected, pairings, menu)
        except (AssertionError, ValueError, IndexError, KeyError):
            damage[name] = True
        else:
            raise AssertionError("corruption was accepted: " + name)
    result = dict(status="PASSED", independent="BF16 integer units/direct quotients/direct SSE; no candidate imports",
                  **{k: summary[k] for k in ("blocks", "clients", "source_values", "fresh_queries", "allocation_plans", "budget_points")},
                  damage_controls=damage, scope="Frozen source/retained-state/allocation client only; no native, neural or energy claim")
    (directory / "audit.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    run(parser.parse_args().directory)
