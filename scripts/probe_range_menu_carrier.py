"""Produce complete packed evidence for the frozen finite-menu carrier gate."""

import argparse
import hashlib
import json
import os
import struct
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

from range_menu_carrier import (
    WIDTHS, bf16_value, build_carrier, carrier_from_dict, direct_code,
    nearest_integer, pack_bits, unpack_bits,
)


RECORD = struct.Struct("<HHHbB7bB")
CASES = 278784


def sources():
    for mantissa in range(128, 256):
        header = (127 << 7) | (mantissa - 128)
        positive = [
            (exponent << 7) | fraction
            for exponent in range(119, 128)
            for fraction in range(128)
            if exponent < 127 or fraction <= mantissa - 128
        ]
        for word in reversed(positive):
            yield header, word | 32768
        yield header, 0
        for word in positive:
            yield header, word


def pair(value):
    return [value.numerator, value.denominator]


def controls(carrier):
    collisions = []
    for master in WIDTHS:
        bound = 2 ** (master - 1) - 1
        for query in range(2, master):
            coarse = 2 ** (query - 1) - 1
            if bound % coarse:
                kind, maximum = "nondivisibility", F(coarse)
                values = [F(1, 2) - F(1, 256), F(1, 2) + F(1, 256)]
            elif query == 2:
                kind, maximum = "two_bit_tie", F(1)
                values = [F(1, 2), F(1, 2) + F(1, 256)]
            else:
                continue
            for sign in (-1, 1):
                signed = [sign * value for value in values]
                master_codes = [direct_code(x, maximum, master) for x in signed]
                answers = [direct_code(x, maximum, query) for x in signed]
                assert master_codes[0] == master_codes[1] and answers[0] != answers[1]
                collisions.append({"kind": kind, "master_width": master,
                                   "query_width": query, "maximum": pair(maximum),
                                   "sources": list(map(pair, signed)),
                                   "master_codes": master_codes, "answers": answers})
    lower_sources = [F(x) for x in range(-127, 128)] + [F(85, 4), F(-85, 4)]
    lower_labels = [tuple(direct_code(x, F(127), b) for b in WIDTHS)
                    for x in lower_sources]
    assert len(set(lower_labels)) >= 257
    triples = []
    for sign in (-1, 1):
        values = [sign * x for x in (F(213, 8), F(27), F(109, 4))]
        encodings = [carrier.encode(x, F(127)) for x in values]
        labels = [[carrier.decode(item.class_id, b) for b in WIDTHS]
                  for item in encodings]
        assert len({item.master_code for item in encodings}) == 1
        assert len({tuple(label) for label in labels}) == 3
        triples.append({"maximum": [127, 1], "sources": list(map(pair, values)),
                        "class_ids": [item.class_id for item in encodings],
                        "master_codes": [item.master_code for item in encodings],
                        "local_ranks": [item.local_rank for item in encodings],
                        "labels": labels})
    return {
        "collisions": collisions,
        "lower_witness": {"maximum": [127, 1], "sources": list(map(pair, lower_sources)),
                          "labels": [list(x) for x in lower_labels],
                          "unique_answers": len(set(lower_labels))},
        "three_way_fibres": triples,
        "zero_block": {"maximum": 0, "source": 0, "answers": [0] * 7,
                       "handling": "separate zero-header bypass; no positive-scale payload"},
    }


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    descriptor = build_carrier().as_dict()
    write_json(output / "classes.json", descriptor)
    carrier = carrier_from_dict(json.loads((output / "classes.json").read_text()))
    assert len(carrier.regions) == 465
    assert max(map(len, carrier.fibres.values())) <= 4
    ids, ranks, masters = [], [], bytearray()
    branch_histogram, relation_histogram = Counter(), Counter()
    header_work = defaultdict(lambda: {"cases": 0, "ordered_boundary_queries": 0,
                                      "python_relation_tests": 0})
    # All retained values are encoded before any fresh target labels are read.
    for header, word in sources():
        item = carrier.encode(bf16_value(word), bf16_value(header))
        ids.append(item.class_id)
        ranks.append(item.local_rank)
        masters.append(item.master_code & 255)
        branch_histogram[item.boundary_comparisons] += 1
        relation_histogram[item.relation_tests] += 1
        work = header_work[header]
        work["cases"] += 1
        work["ordered_boundary_queries"] += item.boundary_comparisons
        work["python_relation_tests"] += item.relation_tests
    assert len(ids) == CASES
    (output / "payload9.bin").write_bytes(pack_bits(ids, 9))
    (output / "master8.bin").write_bytes(masters)
    (output / "continuation2.bin").write_bytes(pack_bits(ranks, 2))
    retained_ids = unpack_bits((output / "payload9.bin").read_bytes(), 9, CASES)
    retained_ranks = unpack_bits((output / "continuation2.bin").read_bytes(), 2, CASES)
    retained_master = struct.unpack(f"<{CASES}b", (output / "master8.bin").read_bytes())
    del ids, ranks, masters
    with (output / "records.bin").open("wb") as stream:
        for index, (header, word) in enumerate(sources()):
            class_id, master, rank = (retained_ids[index], retained_master[index],
                                      retained_ranks[index])
            labels = [carrier.decode(class_id, b) for b in WIDTHS]
            assert labels == [carrier.decode_embedded(master, rank, b) for b in WIDTHS]
            stream.write(RECORD.pack(header, word, class_id, master, rank, *labels, 0))
    # This separate pass is validation work, not an active late-query oracle.
    summaries = defaultdict(lambda: {"cases": 0, "class_ids": set(),
                                    "master_fibres": defaultdict(set),
                                    "positive_recoding_checks": 0})
    with (output / "records.bin").open("rb") as stream:
        for header, word in sources():
            row = RECORD.unpack(stream.read(RECORD.size))
            value, maximum = bf16_value(word), bf16_value(header)
            reference = tuple(direct_code(value, maximum, b) for b in WIDTHS)
            assert tuple(row[5:12]) == reference
            info = summaries[header]
            info["cases"] += 1
            info["class_ids"].add(row[2])
            info["master_fibres"][row[3]].add(row[2])
            for master in WIDTHS:
                for query in range(3, master):
                    if (master - 1) % (query - 1) == 0:
                        ratio = (2 ** (master - 1) - 1) // (2 ** (query - 1) - 1)
                        assert nearest_integer(F(reference[master - 2], ratio)) == reference[query - 2]
                        info["positive_recoding_checks"] += 1
        assert not stream.read(1)
    headers = []
    for header in sorted(summaries):
        info = summaries[header]
        headers.append({"maximum_word": header, "cases": info["cases"],
                        "unique_classes": len(info["class_ids"]),
                        "largest_observed_master_fibre": max(map(len, info["master_fibres"].values())),
                        "positive_recoding_checks": info["positive_recoding_checks"],
                        "work": header_work[header]})
    write_json(output / "controls.json", controls(carrier))
    source_files = ["scripts/range_menu_carrier.py", "scripts/probe_range_menu_carrier.py",
                    "scripts/audit_range_menu_carrier.py", ".github/workflows/range-menu-carrier.yml",
                    "scripts/research_log_capsule.py"]
    repository = Path(__file__).resolve().parents[1]
    report = {
        "format": "range-menu-gate-v1", "reference": "exact-real fresh current-range RNE codes",
        "source_head": os.environ.get("GITHUB_SHA"), "cases": CASES, "queries_per_case": 7,
        "regions": len(carrier.regions), "headers": headers,
        "branch_histogram": dict(sorted(branch_histogram.items())),
        "relation_histogram": dict(sorted(relation_histogram.items())),
        "work": {"master_code_evaluations": CASES, "extra_normalized_ratios": CASES,
                 "encoding_fibre_lookups": CASES,
                 "ordered_boundary_queries": sum(k * v for k, v in branch_histogram.items()),
                 "python_relation_tests": sum(k * v for k, v in relation_histogram.items()),
                 "late_code_lookups_per_path": CASES * 7,
                 "late_raw_source_reads": 0, "encoding_source_passes_after_maximum": 1},
        "preparation": {"interval_label_vectors": 463, "boundary_label_vectors": 462,
                        "scalar_label_queries": 7 * (463 + 462),
                        "serialized_descriptor_bytes": (output / "classes.json").stat().st_size},
        "retention": {"scalar_widths": {"raw_bf16": 16, "menu_replacement": 9,
                                       "embedded_master_and_rank": 10, "all_scale_control": 11},
                      "maximum_metadata_bits_per_positive_header": 16,
                      "unknown_maximum_source_lifetime_eliminated": False,
                      "bf16_fallback_preserved": False},
        "baselines": ["raw BF16 plus maximum", "Q8 only: collision controls",
                      "Q8 plus one bit: three-way-fibre obstruction", "Q8 plus two bits",
                      "eleven-bit carrier: stronger all-scale query family",
                      "direct quantization for an early-known single width",
                      "MatQuant/DQT nested shifts: changed numerical contract"],
        "limitations": ["Fraction reference, not a native integer comparator kernel",
                        "master normalization and extra normalized ratio are paid separately",
                        "maximum must already be known; encoding does not remove its source lifetime",
                        "source comparisons and lookups are not device cycles or energy",
                        "no network output quality or native scale arithmetic guarantee"],
        "source_sha256": {name: hashlib.sha256((repository / name).read_bytes()).hexdigest()
                          for name in source_files},
    }
    write_json(output / "report.json", report)
    print(json.dumps({"status": "produced", "cases": CASES, "regions": len(carrier.regions)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
