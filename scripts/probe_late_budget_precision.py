"""Produce complete source-bound records for the frozen late-budget client."""

import argparse
import ast
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import zipfile

from late_budget_precision import (
    FORMAT, bf16_from_fp32, budget_points, encode, field_widths, plans,
    prepare_table, query, select, pack_fields,
)
from range_menu_carrier import WIDTHS, bf16_value, build_carrier, direct_code


ROOT = Path(__file__).resolve().parents[1]
BASE = Path("reports/statistics/2026-12-04-packet-heldout/cpu-grn-heldout-fine8-200-holdout-20261204")
ARCHIVE = BASE / "fine8-sources-000.npz"
ARCHIVE_SHA = "2db144367f8151c39aa9f716c53da3dfc0f10b1a3dcbde9d5f3f8bfcf1467238"
HEADERS = (1, 127, 128, 1024, 0x3F80, 0x4110, 0x427C, 0x7F7F)
SOURCES = ("late_budget_precision.py", "probe_late_budget_precision.py",
           "audit_late_budget_precision.py", "range_menu_carrier.py", "research_log_capsule.py")


def serial(value):
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    raise TypeError(type(value).__name__)


def save(path, value):
    path.write_text(json.dumps(value, default=serial, separators=(",", ":")) + "\n")


def npy(archive, name, dtype, shape):
    with archive.open(name) as stream:
        if stream.read(6) != b"\x93NUMPY":
            raise ValueError("bad NPY magic")
        version = stream.read(2)
        if version not in (b"\1\0", b"\2\0"):
            raise ValueError("unsupported NPY version")
        length = int.from_bytes(stream.read(2 if version[0] == 1 else 4), "little")
        if not 0 < length < 65536:
            raise ValueError("invalid header length")
        header = ast.literal_eval(stream.read(length).decode("latin1"))
        if header != dict(descr=dtype, fortran_order=False, shape=shape):
            raise ValueError("source shape/dtype/order differs")
        data = stream.read(16385)
    code = {"<f4": "I", "<i8": "q"}[dtype]
    count = 1
    for n in shape:
        count *= n
    if len(data) != count * struct.calcsize(code):
        raise ValueError("source member length differs")
    return tuple(x[0] for x in struct.iter_unpack("<" + code, data))


def inputs():
    path = ROOT / ARCHIVE
    if path.stat().st_size != 4538816 or sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("frozen input archive differs")
    blocks, clients = [], []
    with zipfile.ZipFile(path) as archive:
        for layer in range(3):
            stem = f"grn_{layer:05d}"
            indices = npy(archive, stem + "_sample_indices.npy", "<i8", (4,))
            if indices != (0, 1045, 2090, 3135):
                raise ValueError("spatial source association differs")
            source = npy(archive, stem + "_sample_result.npy", "<f4", (4, 384))
            for row, spatial in enumerate(indices):
                words = tuple(bf16_from_fp32(w) for w in source[row * 384:(row + 1) * 384])
                pair = []
                for group, values in enumerate((words[:256], words[256:])):
                    identity = f"real-l{layer}-r{row}-g{group}"
                    origin = dict(kind="real", layer=f"stages.0.blocks.{layer}.mlp.fc2",
                                  input_index=0, spatial_index=spatial, row=row, group=group,
                                  fp32_preparation_values=len(values))
                    blocks.append((identity, values, origin))
                    pair.append(identity)
                clients.append((f"real-l{layer}-r{row}", tuple(pair)))
    for count in (128, 256):
        for header in HEADERS:
            words = [header, 0, 32768, 1, 32769, header | 32768,
                     header - 1, (header - 1) | 32768]
            for j in range(8, count):
                word = (j * 257 + header * 17) % (header + 1)
                words.append(word | (32768 if j % 2 else 0))
            blocks.append((f"stress-{count}-{header}", tuple(words),
                           dict(kind="stress", count=count, maximum_word=header)))
    blocks.extend([
        ("witness-prefix", (0x40C0, 0x4000) + (0,) * 126, dict(kind="witness", role="prefix")),
        ("witness-A", (0x40C0, 0x4000) + (0,) * 254, dict(kind="witness", role="A")),
        ("witness-B", (0x40C0,) + (0,) * 255, dict(kind="witness", role="B")),
    ])
    clients.extend([("witness-A", ("witness-prefix", "witness-A")),
                    ("witness-B", ("witness-prefix", "witness-B"))])
    if len(blocks) != 43 or len(clients) != 14:
        raise ValueError("frozen corpus count differs")
    return blocks, clients


def append(blob, data):
    field = dict(offset=len(blob), bytes=len(data))
    blob.extend(data)
    return field


def slice_blob(blob, field):
    return blob[field["offset"]:field["offset"] + field["bytes"]]


def run(directory):
    directory = directory.resolve()
    directory.relative_to(ROOT / "results")
    directory.mkdir(parents=True, exist_ok=False)
    report = dict(schema=FORMAT, status="running", scope="Exact-real source SSE and conversion retention; no native, task, energy or timing claim",
                  source_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  source_hashes={name: sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() for name in SOURCES},
                  input=dict(path=ARCHIVE.as_posix(), sha256=ARCHIVE_SHA, bytes=4538816,
                             scope="One frozen image, three local ConvNeXt inputs; FP32 sample values prepared as BF16"))
    save(directory / "report.json", report)
    try:
        originals, pairings = inputs()
        table = prepare_table()
        (directory / "table.bin").write_bytes(table.payload())
        blobs = {name: bytearray() for name in ("sources", "payloads", "metadata", "codes")}
        records = []
        for identity, words, origin in originals:
            retained = encode(words)
            records.append(dict(id=identity, origin=origin, count=len(words),
                source=append(blobs["sources"], struct.pack("<" + "H" * len(words), *words)),
                payload=append(blobs["payloads"], retained.payload),
                metadata=append(blobs["metadata"], retained.metadata), work=retained.work))
        # Persist every retained object BEFORE the first late query.
        for name in ("sources", "payloads", "metadata"):
            (directory / (name + ".bin")).write_bytes(blobs[name])
        save(directory / "blocks.json", records)
        payloads = (directory / "payloads.bin").read_bytes()
        metadata = (directory / "metadata.bin").read_bytes()
        answers = {}
        for record in records:
            answer = query(slice_blob(payloads, record["payload"]),
                           slice_blob(metadata, record["metadata"]), record["count"], table)
            answers[record["id"]] = answer
            flattened = [q for row in answer.codes for q in row]
            record["codes"] = append(blobs["codes"], struct.pack("<" + "b" * len(flattened), *flattened))
            record["profile"] = dict(maximum_word=answer.maximum, errors=answer.errors, energy=answer.energy,
                bulk_counters=answer.bulk_counters, source_counter=answer.source_counter,
                tail_counter=answer.tail_counter,
                field_widths=field_widths(record["count"], answer.maximum) if answer.maximum else [16])
        (directory / "codes.bin").write_bytes(blobs["codes"])
        # Fresh reference work is separate from the retained decoder.
        old = build_carrier()
        for record, (_, words, _) in zip(records, originals):
            answer = answers[record["id"]]
            values = tuple(map(bf16_value, words))
            maximum = max(map(abs, values))
            errors = []
            classifier = Counter()
            for i, x in enumerate(values):
                direct = tuple(direct_code(x, maximum, b) if maximum else 0 for b in WIDTHS)
                if direct != answer.codes[i]:
                    raise ValueError("fresh source conversion differs")
                if maximum:
                    encoded = old.encode(x, maximum)
                    classifier.update(master_evaluations=1, extra_normalized_ratios=1,
                        boundary_queries=encoded.boundary_comparisons, relation_tests=encoded.relation_tests)
            for b in WIDTHS:
                q = (1 << (b - 1)) - 1
                errors.append(sum((x - maximum * row[b - 2] / q) ** 2
                                  for x, row in zip(values, answer.codes)))
            energy = sum(x * x for x in values)
            if tuple(errors) != answer.errors or energy != answer.energy:
                raise ValueError("fresh source profile differs")
            n = record["count"]
            record["baselines"] = dict(raw16_bytes=2 * n,
                raw_with_same_profile_bytes=2 * n + record["metadata"]["bytes"],
                code_only9_bytes=(9 * n + 7) // 8 + 2,
                unchanged8plus2_bytes=(10 * n + 7) // 8 + 2,
                all_scale11_bytes=(11 * n + 7) // 8 + 2,
                early_direct_bytes={str(b): (b * n + 7) // 8 + 2 for b in WIDTHS},
                all_seven_outputs_bytes=sum((b * n + 7) // 8 for b in WIDTHS) + 2,
                changed_contract_nested8_bytes=n + 2,
                complete_state_bytes=record["payload"]["bytes"] + record["metadata"]["bytes"],
                code_only_classifier_work=dict(classifier),
                max_only_bounds=[F(n, 4) * maximum ** 2 / (((1 << (b - 1)) - 1) ** 2) for b in WIDTHS])
        clients = []
        for identity, (left, right) in pairings:
            first, second = answers[left], answers[right]
            choices = plans(first, second)
            energy = first.energy + second.energy
            left_record = next(r for r in records if r["id"] == left)
            right_record = next(r for r in records if r["id"] == right)
            bounded = tuple(dict(row, error=left_record["baselines"]["max_only_bounds"][row["widths"][0] - 2]
                           + right_record["baselines"]["max_only_bounds"][row["widths"][1] - 2]) for row in choices)
            observations = []
            for budget in budget_points(choices):
                alpha = budget / energy if energy else F(0)
                observations.append(dict(budget=budget, selected=select(choices, budget),
                    relative_squared_tolerance=alpha,
                    relative_selected=select(choices, alpha * energy),
                    max_only_selected=select(bounded, budget)))
            frontier = [row for row in choices if not any(
                other["cost"] <= row["cost"] and other["error"] <= row["error"]
                and (other["cost"] < row["cost"] or other["error"] < row["error"])
                for other in choices)]
            clients.append(dict(id=identity, blocks=[left, right], energy=energy,
                                plans=choices, pareto=frontier, observations=observations))
        for identity, expected in (("witness-A", (3, 2)), ("witness-B", (2, 2))):
            client = next(c for c in clients if c["id"] == identity)
            if select(tuple(client["plans"]), F(4))["widths"] != expected:
                raise ValueError("late-decision witness failed")
        zero = encode((0, 32768) * 64)
        zero_answer = query(zero.payload, zero.metadata, zero.count, table)
        if zero_answer.energy or any(zero_answer.errors) or any(map(any, zero_answer.codes)):
            raise ValueError("zero bypass failed")
        nonmonotone = encode((0x427C, 0x3F80))
        nonmonotone_answer = query(nonmonotone.payload, nonmonotone.metadata, 2, table)
        if nonmonotone_answer.errors[5:] != (F(0), F(1, 127 ** 2)):
            raise ValueError("fresh-width nonmonotonicity control failed")
        # These checks exercise the actual retained parser and field writer.
        parser_rejections = {}
        invalid_id = bytearray(nonmonotone.payload)
        invalid_id[0], invalid_id[1] = 255, invalid_id[1] | 1
        padded_payload = bytearray(nonmonotone.payload)
        padded_payload[-1] |= 128
        extreme = next(r for r in records if r["id"] == "stress-256-32639")
        padded_metadata = bytearray(slice_blob(metadata, extreme["metadata"]))
        padded_metadata[-1] |= 128
        operations = {
            "invalid_id": lambda: query(bytes(invalid_id), nonmonotone.metadata, 2, table),
            "payload_padding": lambda: query(bytes(padded_payload), nonmonotone.metadata, 2, table),
            "metadata_padding": lambda: query(slice_blob(payloads, extreme["payload"]), bytes(padded_metadata), 256, table),
            "truncated_metadata": lambda: query(nonmonotone.payload, nonmonotone.metadata[:-1], 2, table),
            "field_overflow": lambda: pack_fields((65536,), (16,)),
            "nonfinite_source": lambda: encode((0x7F80,)),
            "preparation_overflow": lambda: bf16_from_fp32(0x7F7FFFFF),
            "preparation_nan": lambda: bf16_from_fp32(0x7FC00000),
        }
        for name, operation in operations.items():
            try:
                operation()
            except ValueError:
                parser_rejections[name] = True
            else:
                raise ValueError("retained parser accepted " + name)
        preparation_cases = [(0x3F808000, 0x3F80), (0x3F818000, 0x3F82),
                             (0x00008000, 0), (0x80008000, 0x8000)]
        if any(bf16_from_fp32(word) != expected for word, expected in preparation_cases):
            raise ValueError("BF16 preparation tie control failed")
        controls = dict(zero=dict(count=zero.count, payload_hex=zero.payload.hex(), metadata_hex=zero.metadata.hex(),
                                 errors=zero_answer.errors, energy=zero_answer.energy),
                        nonmonotone=dict(words=[0x427C, 0x3F80], errors=nonmonotone_answer.errors),
                        witness_expected={"witness-A": [3, 2], "witness-B": [2, 2]},
                        parser_rejections=parser_rejections, preparation_cases=preparation_cases)
        save(directory / "blocks.json", records)
        save(directory / "clients.json", clients)
        save(directory / "controls.json", controls)
        work = Counter()
        for record in records:
            work.update(record["work"])
        report.update(status="complete", blocks=len(records), clients=len(clients),
            source_values=sum(r["count"] for r in records), fresh_queries=7 * sum(r["count"] for r in records),
            allocation_plans=sum(len(c["plans"]) for c in clients),
            budget_points=sum(len(c["observations"]) for c in clients), work=dict(work),
            table_bytes=len(table.payload()), source_preparation_values=4608,
            retained_bytes=sum(r["baselines"]["complete_state_bytes"] for r in records),
            raw16_bytes=sum(r["baselines"]["raw16_bytes"] for r in records),
            per_count={str(n): dict(blocks=sum(r["count"] == n for r in records),
                state_bytes=sorted({r["baselines"]["complete_state_bytes"] for r in records if r["count"] == n}))
                for n in (128, 256)},
            costs_scope="Declared scalar operations and packed bytes; Python Fraction internals, hardware service, cycles and energy are unpriced",
            lifetime_scope="Initial raw group buffer persists until max; compressed writes can overlap it; no peak-memory claim",
            baselines_scope="Raw16 can rescan later without persistent profiles; nested8 and all-scale11 have different capabilities")
        save(directory / "report.json", report)
        print(json.dumps({k: report[k] for k in ("status", "blocks", "clients", "source_values", "fresh_queries", "budget_points", "retained_bytes", "raw16_bytes")}))
    except Exception as error:
        report.update(status="failed", first_failure={"type": type(error).__name__, "message": str(error)})
        save(directory / "report.json", report)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
