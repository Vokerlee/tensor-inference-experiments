"""Independent integer IEEE audit; no producer imports or float conversions."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import traceback


PATHS = ("scripts/probe_native_gram_fidelity.py", "scripts/audit_native_gram_fidelity.py",
         ".github/workflows/native-gram-fidelity.yml")
EXPONENTS = (0, 1, 2, 8, 16, 22, 24, 26)
SIGNS = ((1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode()


def save(path, value):
    path.write_bytes(canonical(value) + b"\n")


def decode16(word, bits):
    require(type(word) is int and 0 <= word < 65536, "BF16 word domain")
    if word & 32767 == 0:
        return 0
    exponent = (word >> 7) & 255
    require(0 < exponent < 255, "normal finite BF16 or zero")
    integer, shift = 128 + (word & 127), exponent - 134 + bits
    if shift < 0:
        require(integer % (1 << -shift) == 0, "declared dyadic grid")
        integer //= 1 << -shift
    else:
        integer <<= shift
    return -integer if word >> 15 else integer


def encode32(integer, bits):
    if integer == 0:
        return 0
    value = abs(integer)
    trailing = (value & -value).bit_length() - 1
    significand = value >> trailing
    width, exponent = significand.bit_length(), value.bit_length() - 1 - bits
    require(width <= 24 and -126 <= exponent <= 127, "exact normal FP32 encoding")
    return ((integer < 0) << 31) | ((exponent + 127) << 23) | ((significand << (24 - width)) - (1 << 23))


def encode16(integer, bits):
    value = encode32(integer, bits)
    require(value & 65535 == 0, "exact BF16 encoding")
    return value >> 16


def round24(integer):
    magnitude = abs(integer)
    shift = max(0, magnitude.bit_length() - 24)
    if not shift:
        return integer
    quotient, remainder = divmod(magnitude, 1 << shift)
    if 2 * remainder > (1 << shift) or (2 * remainder == (1 << shift) and quotient % 2):
        quotient += 1
    return (-1 if integer < 0 else 1) * (quotient << shift)


def native(matrix, source):
    result = {}
    for order in ("forward", "reverse"):
        outputs, events = [], []
        for i, row in enumerate(matrix):
            products = [round24(a * b) for a, b in zip(row, source, strict=True)]
            total = 0
            indices = list(range(len(row)))
            if order == "reverse":
                indices.reverse()
            for j in indices:
                exact = total + products[j]
                rounded = round24(exact)
                if rounded != exact:
                    events.append(dict(row=i, column=j, before_word=encode32(total, 3), operand_word=encode32(products[j], 3),
                                       after_word=encode32(rounded, 3), exact_units=exact, rounded_units=rounded))
                total = rounded
            outputs.append(total)
        result[order] = dict(words32=[encode32(value, 3) for value in outputs], units=outputs, events=events)
    return result


def decoded(matrix, source):
    return [sum(a * b for a, b in zip(row, source, strict=True)) for row in matrix]


def gram(matrix):
    columns = list(zip(*matrix, strict=True))
    return [[sum(a * b for a, b in zip(left, right, strict=True)) for right in columns] for left in columns]


def squared(left, right):
    return sum((a - b) ** 2 for a, b in zip(left, right, strict=True))


def cache_expected(words, version):
    n, k = len(words), len(words[0])
    header = dict(shape=[n, k], format="bf16", version=version)
    prefix = canonical(header) + b"\0"
    digest = sha256(prefix)
    for row in words:
        for word in row:
            digest.update(word.to_bytes(2, "little"))
    rows = []
    for row in words:
        exponents = [((word >> 7) & 255) - 127 for word in row if word & 32767]
        rows.append(dict(live=len(exponents), emin=min(exponents) if exponents else None, emax=max(exponents) if exponents else None))
    low = [row["emin"] for row in rows if row["live"]]
    high = [row["emax"] for row in rows if row["live"]]
    identity = dict(**header, weights_sha256=digest.hexdigest())
    payload = dict(identity=identity, global_scope=dict(live=k if low else 0, emin=min(low) if low else None,
                                                      emax=max(high) if high else None), rows=rows)
    return dict(**payload, accounting=dict(weight_words=n * k, hash_bytes=len(prefix) + 2 * n * k,
                                          cached_range_fields=2 * (n + 1), cached_live_fields=n + 1,
                                          serialized_payload_bytes=len(canonical(payload))))


def observe_expected(words):
    prefix = b"bf16/vector" + len(words).to_bytes(4, "little")
    exponents = [((word >> 7) & 255) - 127 for word in words if word & 32767]
    digest = sha256(prefix + b"".join(word.to_bytes(2, "little") for word in words))
    return dict(length=len(words), format="bf16", nonzero=len(exponents), emin=min(exponents) if exponents else None,
                emax=max(exponents) if exponents else None, words_sha256=digest.hexdigest(), word_reads=len(words),
                hash_bytes=len(prefix) + 2 * len(words))


def scope_expected(scope, observation):
    if not scope["live"] or not observation["nonzero"]:
        return dict(span=None, unit_exponent=None, bound=0, exact=True, reason="zero")
    low = scope["emin"] + observation["emin"] - 14
    high = scope["emax"] + observation["emax"] - 14
    span = high - low
    bound = scope["live"] * (256 - 1) * (256 - 1) * (1 << span)
    exact = bound.bit_length() <= 24 and -126 <= low <= 104
    return dict(span=span, unit_exponent=low, bound=bound, exact=exact,
                reason="sufficient" if exact else "unresolved")


def guard_expected(cache, observation):
    return dict(identity=cache["identity"], source_sha256=observation["words_sha256"],
                global_scope=scope_expected(cache["global_scope"], observation),
                rows=[scope_expected(row, observation) for row in cache["rows"]],
                accounting=dict(global_tests=1, row_tests=len(cache["rows"]), receiving_products=0))


def check_fidelity(guard, traces, exact):
    exact_rows = [all(traces[order]["units"][i] == value for order in ("forward", "reverse")) for i, value in enumerate(exact)]
    require(not guard["global_scope"]["exact"] or all(exact_rows), "global guard must imply actual decoded equality")
    require(all(not scope["exact"] or truth for scope, truth in zip(guard["rows"], exact_rows, strict=True)), "row guard must imply actual decoded equality")
    return dict(global_guard=guard["global_scope"]["exact"], guarded_rows=[scope["exact"] for scope in guard["rows"]], actual_exact_rows=exact_rows)


def expected_matrix(n, exponent, kind):
    result = []
    for i in range(n):
        row = []
        for j in range(n):
            if kind == 0:
                value = 2 ** (exponent + 1) if i == j == 0 else 2 if i == j else 0
            elif i < 4 and j < 4:
                value = SIGNS[i][j] * (2 ** exponent if j == 0 else 1)
            else:
                value = 2 if i == j else 0
            row.append(value)
        result.append(row)
    return result


def check_pair(pair):
    n, exponent = pair["n"], pair["exponent"]
    require(n in (4, 128) and exponent in EXPONENTS, "fixed pair domain")
    require((pair["product_unit_bits"], pair["loss_unit_bits"], pair["budget_units"]) == (3, 6, 2), "product/loss/budget units")
    require(pair["observation_reuse"] == "three vector scans shared by the two alternative receivers", "observation reuse declaration")
    require([item["precision"] for item in pair["inputs"]] == [None, 2, 3], "complete original/Q2/Q3 inputs")
    sources, observations = [], []
    source = [4, 5] + [4] * (n - 2)
    for item in pair["inputs"]:
        precision = item["precision"]
        expected = source if precision is None else [value - value % (2 ** (3 - precision)) for value in source]
        require(item["words16"] == [encode16(value, 2) for value in expected], "full BF16 source/reconstruction")
        actual_source = [decode16(word, 2) for word in item["words16"]]
        require(actual_source == expected, "independent BF16 source decoding")
        observation = observe_expected(item["words16"])
        require(item["observation"] == observation and item["quantization_word_reads"] == (0 if precision is None else n), "current observation and quantization passes")
        sources.append(actual_source)
        observations.append(observation)
    require(len(pair["receivers"]) == 2, "both paired receivers retained")
    outcomes, grams = [], []
    for kind, receiver in enumerate(pair["receivers"]):
        matrix = expected_matrix(n, exponent, kind)
        require(receiver["matrix16"] == [[encode16(value, 1) for value in row] for row in matrix], "complete fixed BF16 matrix")
        actual = [[decode16(word, 1) for word in row] for row in receiver["matrix16"]]
        require(actual == matrix, "independent BF16 matrix decoding")
        g = gram(actual)
        require(receiver["gram_units"] == g and receiver["gram_unit_bits"] == 2, "direct actual Gram entries")
        grams.append(g)
        cache = cache_expected(receiver["matrix16"], f"n{n}/e{exponent}/W{kind}")
        require(receiver["prepared"] == cache, "static metadata and weight identity binding")
        guards = [guard_expected(cache, observation) for observation in observations]
        reference = receiver["reference"]
        target, original = decoded(actual, sources[0]), native(actual, sources[0])
        require(reference["decoded_units"] == target and reference["native"] == original and reference["guard"] == guards[0], "unrounded decoded reference versus native reference")
        require(reference["arithmetic_sse"] == {order: squared(trace["units"], target) for order, trace in original.items()}, "reference-only arithmetic error")
        outcomes.append(dict(pair=pair["id"], receiver=kind, input=None, **check_fidelity(guards[0], original, target)))
        require([profile["precision"] for profile in receiver["profiles"]] == [2, 3], "both candidate profiles")
        for index, profile in enumerate(receiver["profiles"], start=1):
            exact, traced = decoded(actual, sources[index]), native(actual, sources[index])
            require(profile["decoded_units"] == exact and profile["native"] == traced, "full native words and all rounding events")
            require(profile["guard"] == guards[index], "metadata-only candidate guard")
            ideal, losses = squared(exact, target), {}
            for order, trace in traced.items():
                changed, absolute = squared(trace["units"], original[order]["units"]), squared(trace["units"], target)
                losses[order] = dict(native_sse=changed, decoded_sse=absolute, native_accept=changed <= 2, decoded_accept=absolute <= 2)
            require(profile["source_sse_unit_bits"] == 4 and profile["source_sse_units"] == squared(sources[index], source), "source SSE scale")
            require(profile["ideal_sse"] == ideal and profile["ideal_accept"] == (ideal <= 2) and profile["losses"] == losses, "all three losses and budget flags")
            joint = dict(global_usable=guards[0]["global_scope"]["exact"] and guards[index]["global_scope"]["exact"],
                         row_usable=[left["exact"] and right["exact"] for left, right in zip(guards[0]["rows"], guards[index]["rows"], strict=True)])
            require(profile["joint_guard"] == joint, "original AND candidate model validity")
            if joint["global_usable"] or all(joint["row_usable"]):
                require(all(ideal == value["native_sse"] == value["decoded_sse"] for value in losses.values()), "guarded three-reference equality")
            if index == 2:
                require(all(value["native_sse"] == 0 for value in losses.values()), "exact-operand fallback preserves native baseline")
            outcomes.append(dict(pair=pair["id"], receiver=kind, input=index + 1, **check_fidelity(guards[index], traced, exact)))
    require(pair["gram_equal"] and grams[0] == grams[1], "same actual Gram matrix")
    if exponent == 26:
        first, second = pair["receivers"]
        require(first["profiles"][0]["ideal_sse"] == second["profiles"][0]["ideal_sse"] == 4, "same ideal quantization loss")
        for order in ("forward", "reverse"):
            require(first["profiles"][0]["losses"][order]["native_sse"] == 4 and second["profiles"][0]["losses"][order]["native_sse"] == 0, "same-Gram opposite native admission witness")
            require(all(profile["losses"][order]["decoded_sse"] == 228 for profile in second["profiles"]), "native zero change versus 57/16 decoded-reference error")
    return outcomes


def check_control(control):
    kind = control["id"]
    require(kind in ("zero_weights", "zero_source"), "zero primitive id")
    matrix = [[0, 0], [0, 0]] if kind == "zero_weights" else [[2, 0], [0, 2]]
    source = [4, 4] if kind == "zero_weights" else [0, 0]
    require(control["matrix16"] == [[encode16(value, 1) for value in row] for row in matrix] and control["source16"] == [encode16(value, 2) for value in source], "zero primitive words")
    cache, observation = cache_expected(control["matrix16"], kind), observe_expected(control["source16"])
    require(control["prepared"] == cache and control["observation"] == observation, "zero metadata without fabricated binade")
    guard, traced = guard_expected(cache, observation), native(matrix, source)
    require(control["guard"] == guard and control["native"] == traced and control["decoded_units"] == [0, 0], "zero primitive guard and exact output")
    return dict(pair=kind, receiver=0, input=None, **check_fidelity(guard, traced, [0, 0]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--schema-sha256", required=True)
    args = parser.parse_args()
    counts = dict(pairs=0, receivers=0, profiles=0, guard_controls=0)
    try:
        provenance = json.loads((args.directory / "provenance.json").read_text())
        require(provenance["protocol_sha256"] == args.protocol_sha256 and provenance["schema_sha256"] == args.schema_sha256, "protocol/schema hashes")
        require(provenance["source_hashes"] == {path: sha256(Path(path).read_bytes()).hexdigest() for path in PATHS}, "three-source hashes")
        pairs = [json.loads(line) for line in (args.directory / "pairs.jsonl").read_text().splitlines()]
        require([(row["n"], row["exponent"]) for row in pairs] == [(n, exponent) for n in (4, 128) for exponent in EXPONENTS], "complete ordered paired corpus")
        outcomes = []
        accounting = dict(weight_words=0, current_vector_words=0, quantization_word_reads=0, guard_global_tests=0, guard_row_tests=0, guard_receiving_products=0)
        for identifier, pair in enumerate(pairs):
            require(pair["id"] == identifier, "pair ids")
            outcomes.extend(check_pair(pair))
            counts["pairs"] += 1
            counts["receivers"] += len(pair["receivers"])
            for item in pair["inputs"]:
                accounting["current_vector_words"] += item["observation"]["word_reads"]
                accounting["quantization_word_reads"] += item["quantization_word_reads"]
            for receiver in pair["receivers"]:
                accounting["weight_words"] += receiver["prepared"]["accounting"]["weight_words"]
                counts["profiles"] += len(receiver["profiles"])
                for guard in [receiver["reference"]["guard"], *(profile["guard"] for profile in receiver["profiles"])]:
                    for key in ("global_tests", "row_tests", "receiving_products"):
                        accounting["guard_" + key] += guard["accounting"][key]
        controls = json.loads((args.directory / "guard-controls.json").read_text())
        require([control["id"] for control in controls] == ["zero_weights", "zero_source"], "both zero primitive controls")
        for control in controls:
            outcomes.append(check_control(control))
        counts["guard_controls"] = len(controls)
        require(json.loads((args.directory / "producer.json").read_text()) == dict(status="recorded", **counts), "producer summary")
        summary = dict(global_certified=0, global_unresolved_exact=0, global_unresolved_inexact=0,
                       rows_certified=0, rows_unresolved_exact=0, rows_unresolved_inexact=0, row_refinement_resolves_global=0)
        for item in outcomes:
            truth = all(item["actual_exact_rows"])
            summary["global_certified" if item["global_guard"] else "global_unresolved_exact" if truth else "global_unresolved_inexact"] += 1
            for guard, actual in zip(item["guarded_rows"], item["actual_exact_rows"], strict=True):
                summary["rows_certified" if guard else "rows_unresolved_exact" if actual else "rows_unresolved_inexact"] += 1
            summary["row_refinement_resolves_global"] += int(not item["global_guard"] and all(item["guarded_rows"]))
        save(args.directory / "audit-observations.json", outcomes)
        save(args.directory / "controller-accounting.json", dict(scope="paired-corpus logical counts; zero primitives excluded; not device time/energy", **accounting))
        faults = []

        def reject(name, mutate):
            damaged = deepcopy(pairs[7])
            mutate(damaged)
            try:
                check_pair(damaged)
            except ValueError as error:
                faults.append(dict(id=name, unit=damaged, rejected=True, message=str(error)))
                return
            raise ValueError("accepted damaged unit: " + name)

        reject("missing_receiver", lambda unit: unit["receivers"].pop())
        reject("gram_entry", lambda unit: unit["receivers"][0]["gram_units"][0].__setitem__(0, 1))
        reject("native_flag", lambda unit: unit["receivers"][1]["profiles"][0]["losses"]["forward"].update(native_accept=False))
        reject("decoded_loss", lambda unit: unit["receivers"][1]["profiles"][1]["losses"]["forward"].update(decoded_sse=0))
        reject("cached_row", lambda unit: unit["receivers"][1]["prepared"]["rows"][0].update(live=0))
        reject("cached_version", lambda unit: unit["receivers"][1]["prepared"]["identity"].update(version="stale"))
        reject("rounding_event", lambda unit: unit["receivers"][1]["reference"]["native"]["forward"]["events"][0].update(rounded_units=1))
        reject("output_word", lambda unit: unit["receivers"][1]["profiles"][0]["native"]["forward"]["words32"].__setitem__(0, 0))
        reject("guard_flag", lambda unit: unit["receivers"][1]["reference"]["guard"]["global_scope"].update(exact=True))
        save(args.directory / "faults.json", faults)
        save(args.directory / "audit.json", dict(status="passed", **counts, observation_cases=len(outcomes), guard_summary=summary, fault_rejections=len(faults)))
        print(json.dumps(dict(status="passed", **counts, observation_cases=len(outcomes), guard_summary=summary, fault_rejections=len(faults))))
    except Exception:
        save(args.directory / "audit-failure.json", dict(status="failed", **counts, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
