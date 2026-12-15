"""Independent integer audit; imports neither the carrier nor its producer."""

import argparse
import copy
import hashlib
import json
import math
import os
import struct
from collections import Counter, defaultdict
from pathlib import Path


BOUNDS = (1, 3, 7, 15, 31, 63, 127)
COUNT = 278784
RECORD = struct.Struct("<HHHbB7bB")


def ratio(numerator, denominator):
    divisor = math.gcd(numerator, denominator)
    return [numerator // divisor, denominator // divisor]


def rounded(numerator, denominator):
    sign = -1 if numerator < 0 else 1
    quotient, remainder = divmod(abs(numerator), denominator)
    if remainder > denominator - remainder or (
        remainder == denominator - remainder and quotient & 1
    ):
        quotient += 1
    return sign * quotient


def labels(numerator, denominator):
    return [rounded(bound * numerator, denominator) for bound in BOUNDS]


def units(word):
    if word == 0:
        return 0
    assert 0 <= word < 65536
    exponent, fraction = (word & 32767) // 128, word % 128
    assert 119 <= exponent <= 127
    magnitude = (128 + fraction) << (exponent - 119)
    return -magnitude if word & 32768 else magnitude


def expected_sources():
    for header in range(127 * 128, 128 * 128):
        for word in range(header, 119 * 128 - 1, -1):
            yield header, word + 32768
        yield header, 0
        for word in range(119 * 128, header + 1):
            yield header, word


def reference_descriptor():
    denominator = 2 * math.lcm(*BOUNDS)
    boundaries = sorted({odd * (denominator // (2 * q))
                         for q in BOUNDS for odd in range(-2 * q + 1, 2 * q, 2)})
    assert len(boundaries) == 462
    endpoints = [-denominator, *boundaries, denominator]
    intervals = [{"lower": ratio(left, denominator), "upper": ratio(right, denominator),
                  "lower_closed": index == 0,
                  "upper_closed": index == len(endpoints) - 2,
                  "kind": "interval", "codes": labels(left + right, 2 * denominator)}
                 for index, (left, right) in enumerate(zip(endpoints, endpoints[1:]))]
    points = {}
    for index, position in enumerate(boundaries):
        answer = labels(position, denominator)
        if answer == intervals[index]["codes"]:
            intervals[index]["upper_closed"] = True
        elif answer == intervals[index + 1]["codes"]:
            intervals[index + 1]["lower_closed"] = True
        else:
            points[index] = {"lower": ratio(position, denominator),
                             "upper": ratio(position, denominator),
                             "lower_closed": True, "upper_closed": True,
                             "kind": "singleton", "codes": answer}
    regions = []
    for index, interval in enumerate(intervals):
        regions.append(interval)
        if index in points:
            regions.append(points[index])
    fibres = defaultdict(list)
    for index, region in enumerate(regions):
        fibres[str(region["codes"][-1])].append(index)
    assert len(regions) == 465 and len(fibres) == 255
    assert max(map(len, fibres.values())) <= 4
    assert len({tuple(region["codes"]) for region in regions}) == 465
    return {"format": "current-range-menu-v1", "widths": list(range(2, 9)),
            "semantics": "integer RNE(q_b*x/A), exact real normalization",
            "regions": regions, "fibres": dict(fibres)}


def validate_descriptor(actual, expected):
    assert actual == expected, "descriptor/endpoint/lookup mismatch"


def validate_controls(actual, expected):
    assert actual == expected, "semantic control evidence mismatch"


def validate_record_length(records):
    assert len(records) == COUNT * RECORD.size, "complete record length mismatch"


def payload_size(data, width, count):
    assert len(data) == (width * count + 7) // 8, "payload length mismatch"
    remainder = width * count % 8
    assert not remainder or data[-1] >> remainder == 0, "nonzero payload padding"


def bits(data, width, index):
    result = 0
    for bit in range(width):
        position = index * width + bit
        if data[position // 8] & (1 << (position % 8)):
            result |= 1 << bit
    return result


def validate_case(row, header, word, index, payloads, descriptor, by_labels):
    assert row[0:2] == (header, word), "case key/order mismatch"
    assert row[-1] == 0, "reserved byte"
    source, maximum = units(word), units(header)
    assert maximum > 0 and abs(source) <= maximum
    answer = labels(source, maximum)
    class_id = by_labels[tuple(answer)]
    master = answer[-1]
    choices = descriptor["fibres"][str(master)]
    local_rank = choices.index(class_id)
    assert row[2:5] == (class_id, master, local_rank), "retained code mismatch"
    assert list(row[5:12]) == answer, "late answers mismatch"
    assert bits(payloads[0], 9, index) == class_id, "packed ID mismatch"
    retained_master = payloads[1][index]
    if retained_master >= 128:
        retained_master -= 256
    assert retained_master == master and bits(payloads[2], 2, index) == local_rank
    left, right, branches, relations = 0, len(choices) - 1, 0, 0
    while left < right:
        middle = (left + right) // 2
        region = descriptor["regions"][choices[middle]]
        upper_n, upper_d = region["upper"]
        difference = source * upper_d - maximum * upper_n
        branches += 1
        relations += 1 if difference < 0 else 2
        if difference < 0 or difference == 0 and region["upper_closed"]:
            right = middle
        else:
            left = middle + 1
    assert left == local_rank
    recodings = 0
    for master_width in range(2, 9):
        for width in range(3, master_width):
            if (master_width - 1) % (width - 1) == 0:
                factor = BOUNDS[master_width - 2] // BOUNDS[width - 2]
                assert rounded(answer[master_width - 2], factor) == answer[width - 2]
                recodings += 1
    return class_id, master, branches, relations, recodings


def reference_controls(descriptor, by_labels):
    collisions = []
    for master_width, bound in enumerate(BOUNDS, 2):
        for query in range(2, master_width):
            coarse = BOUNDS[query - 2]
            if bound % coarse:
                kind, maximum = "nondivisibility", coarse
                values = [[127, 256], [129, 256]]
            elif query == 2:
                kind, maximum = "two_bit_tie", 1
                values = [[1, 2], [129, 256]]
            else:
                continue
            for sign in (-1, 1):
                sources = [[sign * n, d] for n, d in values]
                masters = [rounded(bound * n, d * maximum) for n, d in sources]
                answers = [rounded(coarse * n, d * maximum) for n, d in sources]
                assert masters[0] == masters[1] and answers[0] != answers[1]
                collisions.append({"kind": kind, "master_width": master_width,
                                   "query_width": query, "maximum": [maximum, 1],
                                   "sources": sources, "master_codes": masters,
                                   "answers": answers})
    lower_sources = [[x, 1] for x in range(-127, 128)] + [[85, 4], [-85, 4]]
    lower_labels = [labels(n, d * 127) for n, d in lower_sources]
    unique = len({tuple(answer) for answer in lower_labels})
    assert unique >= 257
    triples = []
    for sign in (-1, 1):
        sources = [[sign * 213, 8], [sign * 27, 1], [sign * 109, 4]]
        answers = [labels(n, d * 127) for n, d in sources]
        ids = [by_labels[tuple(answer)] for answer in answers]
        masters = [answer[-1] for answer in answers]
        ranks = [descriptor["fibres"][str(master)].index(class_id)
                 for master, class_id in zip(masters, ids)]
        assert len(set(masters)) == 1 and len(set(ids)) == 3
        triples.append({"maximum": [127, 1], "sources": sources, "class_ids": ids,
                        "master_codes": masters, "local_ranks": ranks, "labels": answers})
    return {"collisions": collisions,
            "lower_witness": {"maximum": [127, 1], "sources": lower_sources,
                              "labels": lower_labels, "unique_answers": unique},
            "three_way_fibres": triples,
            "zero_block": {"maximum": 0, "source": 0, "answers": [0] * 7,
                           "handling": "separate zero-header bypass; no positive-scale payload"}}


def rejected(function):
    try:
        function()
    except (AssertionError, ValueError, IndexError, KeyError):
        return True
    raise AssertionError("corruption was not rejected")


def audit(directory):
    descriptor = json.loads((directory / "classes.json").read_text())
    expected = reference_descriptor()
    validate_descriptor(descriptor, expected)
    by_labels = {tuple(region["codes"]): index for index, region in enumerate(expected["regions"])}
    controls = json.loads((directory / "controls.json").read_text())
    expected_controls = reference_controls(expected, by_labels)
    validate_controls(controls, expected_controls)
    payloads = [(directory / name).read_bytes()
                for name in ("payload9.bin", "master8.bin", "continuation2.bin")]
    for data, width in zip(payloads, (9, 8, 2)):
        payload_size(data, width, COUNT)
    records = (directory / "records.bin").read_bytes()
    validate_record_length(records)
    branch_histogram, relation_histogram = Counter(), Counter()
    summary = defaultdict(lambda: {"cases": 0, "ids": set(), "fibres": defaultdict(set),
                                   "recodings": 0, "branches": 0, "relations": 0})
    processed = 0
    for index, (header, word) in enumerate(expected_sources()):
        row = RECORD.unpack_from(records, index * RECORD.size)
        class_id, master, branches, relations, recodings = validate_case(
            row, header, word, index, payloads, expected, by_labels)
        info = summary[header]
        info["cases"] += 1
        info["ids"].add(class_id)
        info["fibres"][master].add(class_id)
        info["recodings"] += recodings
        info["branches"] += branches
        info["relations"] += relations
        branch_histogram[branches] += 1
        relation_histogram[relations] += 1
        processed += 1
    assert processed == COUNT
    headers = [{"maximum_word": header, "cases": item["cases"],
                "unique_classes": len(item["ids"]),
                "largest_observed_master_fibre": max(map(len, item["fibres"].values())),
                "positive_recoding_checks": item["recodings"],
                "work": {"cases": item["cases"], "ordered_boundary_queries": item["branches"],
                         "python_relation_tests": item["relations"]}}
               for header, item in sorted(summary.items())]
    repository = Path(__file__).resolve().parents[1]
    files = ["scripts/range_menu_carrier.py", "scripts/probe_range_menu_carrier.py",
             "scripts/audit_range_menu_carrier.py", ".github/workflows/range-menu-carrier.yml",
             "scripts/research_log_capsule.py"]
    expected_report = {
        "format": "range-menu-gate-v1", "reference": "exact-real fresh current-range RNE codes",
        "source_head": os.environ.get("GITHUB_SHA"), "cases": COUNT, "queries_per_case": 7,
        "regions": 465, "headers": headers,
        "branch_histogram": {str(k): v for k, v in sorted(branch_histogram.items())},
        "relation_histogram": {str(k): v for k, v in sorted(relation_histogram.items())},
        "work": {"master_code_evaluations": COUNT, "extra_normalized_ratios": COUNT,
                 "encoding_fibre_lookups": COUNT,
                 "ordered_boundary_queries": sum(k * v for k, v in branch_histogram.items()),
                 "python_relation_tests": sum(k * v for k, v in relation_histogram.items()),
                 "late_code_lookups_per_path": COUNT * 7,
                 "late_raw_source_reads": 0, "encoding_source_passes_after_maximum": 1},
        "preparation": {"interval_label_vectors": 463, "boundary_label_vectors": 462,
                        "scalar_label_queries": 7 * (463 + 462),
                        "serialized_descriptor_bytes": (directory / "classes.json").stat().st_size},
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
                          for name in files},
    }
    assert json.loads((directory / "report.json").read_text()) == expected_report
    damaged = copy.deepcopy(descriptor)
    damaged["regions"][0]["codes"][0] += 1
    faults = {"wrong_class_label": rejected(lambda: validate_descriptor(damaged, expected))}
    tie = copy.deepcopy(descriptor)
    tie["regions"][0]["upper_closed"] = not tie["regions"][0]["upper_closed"]
    faults["wrong_endpoint_owner"] = rejected(lambda: validate_descriptor(tie, expected))
    collapse = copy.deepcopy(controls)
    collapse["three_way_fibres"][0]["local_ranks"][2] = collapse["three_way_fibres"][0]["local_ranks"][0]
    faults["collapsed_continuation"] = rejected(lambda: validate_controls(collapse, expected_controls))
    first = RECORD.unpack_from(records)
    header, word = next(expected_sources())
    faults["missing_case"] = rejected(lambda: validate_record_length(records[:-RECORD.size]))
    second_key = next(key for i, key in enumerate(expected_sources()) if i == 1)
    faults["duplicated_case"] = rejected(lambda: validate_case(
        first, *second_key, 1, payloads, expected, by_labels))
    wrong = (header + 1, *first[1:])
    faults["wrong_source_binding"] = rejected(lambda: validate_case(
        wrong, header, word, 0, payloads, expected, by_labels))
    association = copy.deepcopy(descriptor)
    fibre = next(ids for ids in association["fibres"].values() if len(ids) > 1)
    fibre.reverse()
    faults["wrong_master_rank_association"] = rejected(
        lambda: validate_descriptor(association, expected))
    malformed = bytearray(payloads[0])
    malformed[0] = 255
    malformed[1] |= 1
    faults["malformed_packed_id"] = rejected(lambda: validate_case(
        first, header, word, 0, [malformed, *payloads[1:]], expected, by_labels))
    result = {"status": "PASSED", "cases": COUNT, "regions": 465,
              "fresh_queries": COUNT * 7,
              "positive_recoding_checks": sum(x["positive_recoding_checks"] for x in headers),
              "damage_controls": faults, "independent": "integer oracle, common-denominator boundaries, bitwise unpacking; no candidate imports",
              "scope": "finite normalized BF16 code family only; general proof/native fidelity/energy unverified"}
    (directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    audit(parser.parse_args().directory)
