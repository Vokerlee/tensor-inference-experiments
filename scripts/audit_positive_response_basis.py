"""Independent exact reference, factorization, circuit and certificate audit.

No candidate compiler/circuit/producer or old future-carrier implementation is
imported. Earlier immutable rational IEEE primitives supply rounding only.
"""

import argparse
import base64
from bisect import bisect_left, bisect_right
from collections import Counter
import copy
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from audit_prepared_probability import bf16_word, power, value, w32, words
from audit_response_words import ETA, U, WordGraph, decode_array, gamma, operation
from response_capsule_io import read_json


Q = power(-17)
ROOT = Path(__file__).resolve().parents[1]
PREMISE = "reports/statistics/2026-12-13-future-rescale/evidence.zip"
PREMISE_SHA = "2df382415841f2237b180a9c4e4597f22a0ab5e4ae103f4631173faec44ec7b6"
METHODS = ("positive", "dictionary", "fresh", "signed", "proportional")


def ceil_word(x):
    result = w32(F(x))
    return result + (value(result) < x)


def real_bf16(x):
    code = bf16_word(x)
    return 0x8000 if x < 0 and code == 0 else code


def cast_bf16(word):
    code = real_bf16(value(word))
    return 0x8000 if word & 0x80000000 and code == 0 else code


def book_for(mode):
    assert mode in ("cap1", "finite-sat")
    values = []
    for code in range(121 if mode == "cap1" else 127):
        exponent, fraction = divmod(code, 8)
        values.append((F(fraction, 512) if not exponent else F(8 + fraction, 8) * power(exponent - 7)) / 256)
    midpoints = [(a + b) / 2 for a, b in zip(values, values[1:])]
    owners = [(i + 1) % 2 == 0 for i in range(len(midpoints))]
    identity = sha256(json.dumps([[str(x) for x in values], owners], separators=(",", ":")).encode()).hexdigest()
    return values, midpoints, owners, identity


def quantize(x, book):
    assert x >= 0
    _, midpoints, owners, _ = book
    code = bisect_left(midpoints, x)
    return code + (code < len(midpoints) and x == midpoints[code] and owners[code])


def critical_points(ceiling, book):
    thresholds = {}
    for r in range(20):
        for midpoint, owner in zip(book[1], book[2], strict=True):
            threshold = midpoint * power(r)
            if threshold < ceiling:
                assert thresholds.get(threshold, owner) == owner
                thresholds[threshold] = owner
    return sorted(thresholds), thresholds


def class_code(x, critical, owners):
    index = bisect_left(critical, x)
    return index + (index < len(critical) and x == critical[index] and owners[x])


def factor_check(record, ceiling, mode):
    compiled, responses = record["compiled"], record["response_codes"]
    book = book_for(mode)
    critical, owners = critical_points(ceiling, book)
    assert len(critical) == (239 if ceiling == 1 else 255)
    ends = [F(0)] + critical + [F(ceiling)]
    representatives = [bf16_word((a + b) / 2) for a, b in zip(ends, ends[1:])]
    assert compiled["representatives"] == representatives
    assert compiled["identity"] == book[3] and compiled["ceiling"] == ceiling and compiled["mode"] == mode
    requests, features = (18, 35) if ceiling == 1 else (19, 36)
    assert compiled["requests"] == requests and compiled["feature_count"] == features
    expected_decoder = []
    for r in range(18):
        row = [Q * power(j - r) if r <= j else F(0) for j in range(18)]
        row += [Q if r == j else F(0) for j in range(1, 18)]
        expected_decoder.append(row)
    if ceiling == 2:
        expected_decoder = [[F(1)] + [F(0)] * 35] + [[F(0)] + row for row in expected_decoder]
    assert [[F(x) for x in row] for row in compiled["decoder"]] == expected_decoder
    assert len(responses) == len(representatives) == len(compiled["features"]) == len(compiled["descriptions"])
    for code, rep in enumerate(representatives):
        source = value(rep << 16)
        assert class_code(source, critical, owners) == code
        feature = list(map(F, compiled["features"][code]))
        assert len(feature) == features and min(feature) >= 0
        positive = feature[int(ceiling == 2):]
        assert all(x in (0, 1, 2) for x in positive) and sum(positive) <= 9
        assert compiled["descriptions"][code]["copies"] == sum(positive)
        if ceiling == 2:
            assert feature[0] == book[0][quantize(source, book)]
        assert len(responses[code]) == 20
        for r in range(20):
            result = sum((a * b for a, b in zip(feature, expected_decoder[r], strict=True)), F(0)) if r < requests else F(0)
            target = quantize(source * power(-r), book)
            assert result == book[0][target] and responses[code][r] == target
    return book, representatives, expected_decoder, critical, owners


def check_old_bindings(record, factors):
    raw = (ROOT / PREMISE).read_bytes()
    assert sha256(raw).hexdigest() == record["sha256"] == PREMISE_SHA and record["archive"] == PREMISE
    with zipfile.ZipFile(ROOT / PREMISE) as archive:
        assert record["members"] == {name: sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
        sources = json.loads(archive.read("sources.json"))
        native = json.loads(archive.read("native.json"))
    query_count = 0
    for name in ("bf16", "fp32_boundary"):
        source_words = words(sources[name]["words"])
        codes = base64.b64decode(sources[name]["code8"], validate=True)
        products = words(native[name]["products"])
        entry = record["sources"][name]
        assert entry["source_count"] == len(source_words) == len(codes)
        assert entry["query_count"] == len(products) == 20 * len(source_words)
        assert entry["h1_source_count"] == sum(w <= 0x3f800000 for w in source_words)
        critical, owners = critical_points(2, book_for("cap1"))
        if name == "bf16":
            assert source_words == [w << 16 for w in range(0x4001)]
        else:
            assert source_words == sorted({0, w32(F(2))} | {w32(t) + d for t in critical for d in (-1, 0, 1)})
        assert all(code == class_code(value(word), critical, owners) for word, code in zip(source_words, codes, strict=True))
        for mode in ("cap1", "finite-sat"):
            answers = base64.b64decode(entry["answers"][mode], validate=True)
            assert len(answers) == len(products)
            book = book_for(mode)
            for i, product in enumerate(products):
                source_index, request = divmod(i, 20)
                expected = quantize(value(product), book)
                assert answers[i] == expected == factors[f"2-{mode}"]["response_codes"][codes[source_index]][request]
                if source_words[source_index] <= 0x3f800000:
                    assert expected == factors[f"1-{mode}"]["response_codes"][codes[source_index]][request]
        query_count += len(products)
    assert query_count == 343040
    return query_count


def check_input(case, representatives):
    data = case["input"]
    ceiling, kind = data["ceiling"], data["kind"]
    if kind == "counter":
        weights = [bf16_word(F(1, 2))] * 4096 + [bf16_word(F(ceiling))]
        lost = list(map(F, [1, -1, 1, 1, F(1, 2), -F(1, 2), 0, 0]))
        tail = [power(-13), -power(-13), F(0), power(-12), power(-14), -power(-14), F(1), -F(1)]
        values = [[bf16_word(x) for x in lost] for _ in range(4096)] + [[bf16_word(x) for x in tail]]
    else:
        assert kind == "classes"
        weights = representatives
        values = [[bf16_word(F((3 * c + 5 * t) % 33 - 16, 16)) for t in range(8)] for c in range(len(weights))]
    binding = dict(ceiling=ceiling, kind=kind, weights_bf16=weights, values_bf16=values,
                   physical_columns=128, column_alias=[j % 8 for j in range(128)])
    assert data == dict(**binding, epoch=sha256(json.dumps(binding, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
    return weights, [[w << 16 for w in row] for row in values]


def check_mass(graph, mass, weights, book, epoch):
    units = [int(x / Q) for x in weights]
    assert all(x / Q == n and 0 <= n < 2**32 for x, n in zip(weights, units, strict=True))
    total = sum(units)
    assert total < 2**32 and mass["integer"] == total and mass["units"] == units
    assert mass["book"] == book[3] and mass["epoch"] == epoch
    converted = w32(F(total))
    assert mass["converted"] == converted and mass["rounded_integer"] == int(value(converted))
    residual = abs(total - int(value(converted)))
    assert mass["residual_integer"] == residual
    assert mass["denominator"] == operation("mul", w32(Q), converted)
    assert value(mass["upper"]) >= total * Q
    assert value(mass["delta"]) >= (F(residual) / value(converted) if total else 0)
    if not residual:
        assert mass["delta"] == 0
    allowed = {0, w32(Q), converted, ceil_word(F(total)), ceil_word(F(residual))}
    trace = graph.trace(mass, allowed)
    outputs = {item[-1] for item in trace}
    assert {mass["denominator"], mass["upper"], mass["delta"]} <= outputs | {0}


def check_copies(graph, record, values, copies):
    spans = []
    for i, count in enumerate(copies):
        if count:
            if spans and spans[-1][1] == i and spans[-1][2] == count:
                spans[-1][1] += 1
            else:
                spans.append([i, i + 1, count])
    assert record["bindings"] == spans and record["count"] == sum(copies)
    indices = [i for i, count in enumerate(copies) for _ in range(count)]
    for column in range(8):
        root, depth = graph.tree_binding(record["trees"][column], [values[i][column] for i in indices])
        assert record["roots"][column] == root and record["depth"] == depth


def check_weighted(graph, record, values, weights):
    coefficients = [w32(x) for x in weights]
    assert list(graph.arrays[record["weights"]]) == coefficients and record["count"] == len(values)
    assert len(record["columns"]) == 8 and len(record["roots"]) == 8
    for column, item in enumerate(record["columns"]):
        products = graph.product_binding(item["product"], coefficients, [row[column] for row in values])
        root, depth = graph.tree_binding(item["tree"], products)
        assert item["root"] == record["roots"][column] == root
        assert item["depth"] == record["depth"] == depth


def meta_check(graph, metadata, mass, a, b, constants):
    assert metadata["book"] == mass["book"] and metadata["epoch"] == mass["epoch"]
    assert metadata["mass_integer"] == mass["integer"]
    assert value(metadata["a"]) >= a and value(metadata["b"]) >= b
    allowed = {0, 1, w32(F(1)), w32(U), mass["upper"]} | set(constants)
    outputs = {instruction[-1] for instruction in graph.trace(metadata, allowed)}
    assert {metadata["a"], metadata["b"]} <= outputs


def direct_meta_check(graph, metadata, mass, count, depth):
    assert metadata["kind"] == "direct-bf16-e4m3" and metadata["count"] == count and metadata["depth"] == depth
    assert metadata["gamma"] == ceil_word(gamma(depth))
    meta_check(graph, metadata, mass, gamma(depth) * sum(F(n) * Q for n in mass["units"]),
               (1 + gamma(depth)) * count * ETA, [ceil_word(gamma(depth)), ceil_word(F(count))])


def feature_meta_check(graph, metadata, mass, features, general):
    count = len(features)
    depth = (count - 1).bit_length() if count else 0
    g = gamma(depth)
    assert metadata["kind"] == "positive-features" and metadata["general_products"] == general
    assert metadata["features"] == [list(item) for item in features] and metadata["decode_depth"] == depth
    assert metadata["gamma_decode"] == ceil_word(g)
    error, constants = F(0), [ceil_word(g), ceil_word(F(count))]
    for coefficient, n, h in features:
        error += value(coefficient) * n * ((1 + U) * gamma(h) + U if general else gamma(h))
        constants += [coefficient, ceil_word(F(n)), ceil_word(gamma(h))]
    meta_check(graph, metadata, mass, (1 + g) * error + g * mass["integer"] * Q,
               (1 + g) * count * ETA, constants)


def decode_check(graph, circuit, prepared, active, coefficients):
    assert circuit["active"] == active and len(circuit["columns"]) == 8
    for column, item in enumerate(circuit["columns"]):
        products = graph.product_binding(item["product"], coefficients, [prepared[f]["roots"][column] for f in active])
        root, _ = graph.tree_binding(item["tree"], products)
        assert root == item["root"] == circuit["roots"][column]


def query_check(graph, record, numerator, maximum, mass, metadata, reference, book, epoch):
    if not mass["integer"]:
        assert not record["accepted"] and record["reason"] == "zero-mass" and not record["operation_ids"]
        return
    center = operation("div", numerator, mass["denominator"])
    assert record["center"] == center
    allowed = {0, 1, w32(U), numerator, numerator & 0x7fffffff, maximum,
               metadata["a"], metadata["b"], mass["denominator"], mass["delta"]}
    trace = graph.trace(record, allowed)
    outputs = {item[-1] for item in trace}
    assert center in outputs
    if maximum == 0:
        assert numerator & 0x7fffffff == 0 and reference == 0
        assert record["accepted"] and record["reason"] == "source-zero-range" and record["code"] == 0
        return
    error = value(metadata["a"]) * value(maximum) + value(metadata["b"])
    assert value(record["numerator_error"]) >= error
    required = (value(record["numerator_error"]) + U * abs(value(numerator))) / value(mass["denominator"])
    required += value(mass["delta"]) * value(maximum) + ETA
    assert value(record["radius"]) >= required
    assert {record[key] for key in ("numerator_error", "radius", "low", "high")} <= outputs
    assert value(record["low"]) <= value(center) - value(record["radius"])
    assert value(record["high"]) >= value(center) + value(record["radius"])
    assert value(record["low"]) <= reference <= value(record["high"])
    codes = [cast_bf16(record[key]) for key in ("low", "high")]
    accepted = codes[0] == codes[1]
    assert record["accepted"] == accepted
    assert record["reason"] == ("one-bf16-cell" if accepted else "cell-crossing")
    assert record["code"] == (codes[0] if accepted else None)
    if accepted:
        assert record["code"] == real_bf16(reference)


def case_check(graph, case, fact, compiled_features):
    ceiling, mode = case["input"]["ceiling"], case["mode"]
    book, reps, decoder, critical, owners = fact
    assert case["book"] == book[3]
    source_words, values = check_input(case, reps)
    codes = [class_code(value(w << 16), critical, owners) for w in source_words]
    assert codes == case["codes"]
    epoch = case["input"]["epoch"]
    ranges = [w32(max(abs(value(row[column])) for row in values)) for column in range(8)]
    assert case["ranges"] == ranges
    requests = 18 if ceiling == 1 else 19
    assert len(case["queries"]) == requests
    source_quantized = {}
    for word in sorted(set(source_words)):
        item = case["rescale"][str(word)]
        products = [operation("mul", word << 16, w32(power(-r))) for r in range(requests)]
        assert item["products"] == products
        instructions = graph.trace(item)
        assert instructions == [["mul", word << 16, w32(power(-r)), products[r]] for r in range(requests)]
        source_quantized[word] = [book[0][quantize(value(product), book)] for product in products]
        assert list(map(F, item["weights"])) == source_quantized[word]
    weights = [[source_quantized[word][r] for word in source_words] for r in range(requests)]
    positive = case["positive_preparation"]
    assert len(positive) == (35 if ceiling == 1 else 36)
    # A factor may choose any positive attaining preparation; its complete
    # source binding and exact response matrix were checked independently.
    for f, item in enumerate(positive):
        if ceiling == 2 and f == 0:
            check_weighted(graph, item, values, weights[0])
        else:
            copies = [int(F(compiled_features[code][f])) for code in codes]
            check_copies(graph, item, values, copies)
    dictionary = case["dictionary_preparation"]
    assert [item["code"] for item in dictionary] == sorted(set(codes) - {0})
    for item in dictionary:
        check_copies(graph, item, values, [int(code == item["code"]) for code in codes])
    accepted = Counter()
    previous_signed = previous_mass = None
    for r, query in enumerate(case["queries"]):
        assert query["request"] == r
        mass = query["mass"]
        check_mass(graph, mass, weights[r], book, epoch)
        fresh = query["fresh"]
        check_weighted(graph, fresh, values, weights[r])
        direct_meta_check(graph, fresh["metadata"], mass, len(values), fresh["depth"])
        for method, prepared in (("positive", positive), ("dictionary", dictionary)):
            circuit = query[method]
            if method == "positive" and ceiling == 2 and r == 0:
                assert circuit["initial_feature"] == 0 and circuit["roots"] == positive[0]["roots"]
                direct_meta_check(graph, circuit["metadata"], mass, len(values), positive[0]["depth"])
                continue
            coeffs = decoder[r] if method == "positive" else [book[0][quantize(value(reps[item["code"]] << 16) * power(-r), book)] for item in dictionary]
            active = [f for f, coefficient in enumerate(coeffs) if coefficient and prepared[f]["count"]]
            coefficient_words = [w32(coeffs[f]) for f in active]
            decode_check(graph, circuit, prepared, active, coefficient_words)
            feature_meta_check(graph, circuit["metadata"], mass,
                               [(w32(coeffs[f]), prepared[f]["count"], prepared[f]["depth"]) for f in active], method == "dictionary")
        signed = query["signed"]
        if r == 0:
            assert signed["initial_fresh_request"] == 0 and signed["roots"] == fresh["roots"]
            assert signed["metadata"] == fresh["metadata"]
        else:
            correction = [(new - old / 2) * 2**18 for old, new in zip(weights[r - 1], weights[r], strict=True)]
            assert all(x.denominator == 1 for x in correction)
            indices = [i for i, x in enumerate(correction) if x]
            units = [int(correction[i]) for i in indices]
            assert signed["indices"] == indices and signed["units"] == units
            if indices:
                check_weighted(graph, signed["sums"], [values[i] for i in indices], list(map(F, units)))
            else:
                assert not any(signed["sums"]["roots"]) and signed["sums"]["depth"] == 0
                assert signed["sums"]["count"] == 0 and signed["sums"]["columns"] == []
                for tree in signed["sums"]["empty_trees"]:
                    graph.tree_binding(tree, [])
            instructions = graph.trace(signed)
            expected = []
            for column, old in enumerate(previous_signed["roots"]):
                half = operation("mul", old, w32(F(1, 2)))
                changed = operation("mul", w32(Q / 2), signed["sums"]["roots"][column])
                root = operation("add", half, changed)
                expected += [["mul", old, w32(F(1, 2)), half], ["mul", w32(Q / 2), signed["sums"]["roots"][column], changed], ["add", half, changed, root]]
                assert signed["roots"][column] == root
            assert instructions == expected
            absolute, h = sum(map(abs, units)), signed["sums"]["depth"]
            ternary = all(abs(x) <= 1 for x in units)
            source_a = absolute * (gamma(h) if ternary else (1 + U) * gamma(h) + U)
            source_b = F(0) if ternary else (1 + gamma(h)) * len(units) * ETA
            old_meta = previous_signed["metadata"]
            a = (1 + U) * (value(old_meta["a"]) / 2 + Q / 2 * source_a)
            a += U * (previous_mass["integer"] * Q / 2 + Q / 2 * absolute)
            b = (1 + U) * (value(old_meta["b"]) / 2 + Q / 2 * source_b + 2 * ETA)
            assert signed["metadata"]["absolute_units"] == absolute and signed["metadata"]["ternary"] == ternary
            assert signed["metadata"]["kind"] == "signed-repair"
            assert signed["metadata"]["correction_count"] == len(units) and signed["metadata"]["depth"] == h
            constants = [ceil_word(gamma(h)), ceil_word(F(absolute)), ceil_word(F(len(units))),
                         w32(F(1, 2)), w32(Q / 2), w32(F(2)), old_meta["a"], old_meta["b"], previous_mass["upper"]]
            meta_check(graph, signed["metadata"], mass, a, b, constants)
        prop = query["proportional"]
        scale = power(-r)
        assert prop["roots"] == [operation("mul", root, w32(scale)) for root in case["queries"][0]["fresh"]["roots"]]
        assert graph.trace(prop) == [["mul", root, w32(scale), output] for root, output in zip(case["queries"][0]["fresh"]["roots"], prop["roots"], strict=True)]
        mismatch = sum((abs(new - old * scale) for old, new in zip(weights[0], weights[r], strict=True)), F(0))
        initial = case["queries"][0]["fresh"]["metadata"]
        assert F(prop["metadata"]["exact_coefficient_mismatch"]) == mismatch
        meta_check(graph, prop["metadata"], mass, scale * value(initial["a"]) + mismatch,
                   scale * value(initial["b"]) + ETA, [w32(scale), initial["a"], initial["b"], ceil_word(mismatch)])
        for column in range(8):
            pairs = Counter((weights[r][i], values[i][column]) for i in range(len(values)))
            real_numerator = sum((weight * value(word) * n for (weight, word), n in pairs.items()), F(0))
            reference = real_numerator / (mass["integer"] * Q) if mass["integer"] else F(0)
            for method in METHODS:
                circuit = query[method]
                metadata = circuit["metadata"]
                assert abs(value(circuit["roots"][column]) - real_numerator) <= value(metadata["a"]) * value(ranges[column]) + value(metadata["b"])
                cert = circuit["certificates"][column]
                query_check(graph, cert, circuit["roots"][column], ranges[column], mass, metadata, reference, book, epoch)
                accepted[method] += cert["accepted"]
        previous_signed, previous_mass = signed, mass
    ledger = case["ledger"]
    assert ledger["source_classifications"] == len(values)
    assert ledger["input_argument_payload_bytes"] == len(values) * 129 * 2
    assert ledger["positive_bare_state_bytes"] == len(positive) * 129 * 4
    assert ledger["dictionary_bare_state_bytes"] == len(dictionary) * 129 * 4
    for method in METHODS:
        assert ledger["query_scalar_bound_instructions"][method] == 16 * sum(len(item[method]["certificates"][column]["operation_ids"]) for item in case["queries"] for column in range(8))
        assert ledger["fallback_columns_required"][method] == 16 * (requests * 8 - accepted[method])
    if ceiling == 1 and case["input"]["kind"] == "counter":
        last = case["queries"][17]
        assert last["signed"]["roots"][0] == last["signed"]["roots"][1] == 0
        assert last["positive"]["certificates"][0]["accepted"] and last["positive"]["certificates"][1]["accepted"]
        assert value(last["fresh"]["roots"][0]) / value(last["mass"]["denominator"]) == power(-13)
    return dict(ceiling=ceiling, mode=mode, kind=case["input"]["kind"], accepted=dict(accepted))


def reject(function):
    try:
        function()
    except (AssertionError, KeyError, ValueError, IndexError, TypeError):
        return True
    raise AssertionError("A declared corruption was not rejected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    load = lambda name: read_json(folder / name)
    sources = load("sources.json")
    for name, digest in sources["files"].items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == digest
    factors = load("factors.json")
    facts = {f"{ceiling}-{mode}": factor_check(factors[f"{ceiling}-{mode}"], ceiling, mode)
             for ceiling in (1, 2) for mode in ("cap1", "finite-sat")}
    source_queries = check_old_bindings(load("bindings.json"), factors)
    graph_record = load("circuits.json")
    graph = WordGraph(graph_record)
    cases, summaries = [], []
    for ceiling in (1, 2):
        for mode in ("cap1", "finite-sat"):
            for kind in ("counter", "classes"):
                case = load(f"case-{ceiling}-{mode}-{kind}.json")
                summaries.append(case_check(graph, case, facts[f"{ceiling}-{mode}"],
                                            factors[f"{ceiling}-{mode}"]["compiled"]["features"]))
                cases.append(case)
    first, first_fact = cases[0], facts["1-cap1"]
    corrupt_input = copy.deepcopy(first)
    corrupt_input["input"]["column_alias"][0] = 1
    corrupt_book = copy.deepcopy(factors["1-cap1"])
    corrupt_book["compiled"]["identity"] = "wrong"
    corrupt_factor = copy.deepcopy(factors["1-cap1"])
    corrupt_factor["compiled"]["features"][0][0] = 1
    corrupt_array = copy.deepcopy(graph_record["arrays"][0])
    corrupt_array["runs"][0][1] += 1
    corrupt_metadata = copy.deepcopy(first["queries"][0]["fresh"]["metadata"])
    corrupt_metadata["a"] = 0
    corrupt_mass = copy.deepcopy(first["queries"][0]["mass"])
    corrupt_mass["epoch"] = "wrong"
    first_weights = [first_fact[0][0][quantize(value(w << 16), first_fact[0])] for w in first["input"]["weights_bf16"]]
    corruption = {
        "source-column-binding": reject(lambda: check_input(corrupt_input, first_fact[1])),
        "book-tie-identity": reject(lambda: factor_check(corrupt_book, 1, "cap1")),
        "positive-factor": reject(lambda: factor_check(corrupt_factor, 1, "cap1")),
        "wordtrace-rle": reject(lambda: decode_array(corrupt_array)),
        "certificate-constant": reject(lambda: direct_meta_check(graph, corrupt_metadata, first["queries"][0]["mass"], 4097, 13)),
        "mass-epoch": reject(lambda: check_mass(graph, corrupt_mass, first_weights, first_fact[0], first["input"]["epoch"])),
    }
    assert graph.referenced_instructions == set(range(len(graph.instructions)))
    report = dict(status="independent-audit-passed", cases=summaries, source_queries_per_book=source_queries,
                  corruption_rejections=corruption, all_scalar_words_and_trees_replayed=True,
                  old_source_products_recomputed=False, no_candidate_imports=True,
                  no_model_quality_or_device_performance_claim=True)
    (folder / "audit.json").write_text(json.dumps(report, separators=(",", ":")) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
