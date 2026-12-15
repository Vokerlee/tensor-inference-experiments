"""Record native/decoded references separately from a metadata-only model guard."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import struct
import traceback


PATHS = ("scripts/probe_native_gram_fidelity.py", "scripts/audit_native_gram_fidelity.py",
         ".github/workflows/native-gram-fidelity.yml")
EXPONENTS = (0, 1, 2, 8, 16, 22, 24, 26)
HADAMARD = ((1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1))


def canonical(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode()


def save(path, value):
    path.write_bytes(canonical(value) + b"\n")


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def word32(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def word16(value):
    word = word32(value)
    assert word & 65535 == 0
    return word >> 16


def binade(word):
    if word & 32767 == 0:
        return None
    exponent = (word >> 7) & 255
    if exponent in (0, 255):
        raise ValueError("guard requires normal finite BF16 or zero")
    return exponent - 127


def prepare_weight_metadata(words, version):
    """One static scan; hash updates share that scan. No receiving products."""
    n, width = len(words), len(words[0])
    header = dict(shape=[n, width], format="bf16", version=version)
    prefix = canonical(header) + b"\0"
    digest = sha256(prefix)
    rows, exponents, reads = [], [], 0
    for row in words:
        live, low, high = 0, None, None
        for word in row:
            digest.update(word.to_bytes(2, "little"))
            reads += 1
            exponent = binade(word)
            if exponent is not None:
                live += 1
                low = exponent if low is None else min(low, exponent)
                high = exponent if high is None else max(high, exponent)
        rows.append(dict(live=live, emin=low, emax=high))
        if live:
            exponents.extend((low, high))
    identity = dict(**header, weights_sha256=digest.hexdigest())
    global_scope = dict(live=width if exponents else 0, emin=min(exponents) if exponents else None,
                        emax=max(exponents) if exponents else None)
    payload = dict(identity=identity, global_scope=global_scope, rows=rows)
    return dict(**payload, accounting=dict(weight_words=reads, hash_bytes=len(prefix) + 2 * reads,
                                          cached_range_fields=2 * (n + 1), cached_live_fields=n + 1,
                                          serialized_payload_bytes=len(canonical(payload))))


def observe_words(words):
    """One current-vector scan, reusable for alternative cached receivers."""
    prefix = b"bf16/vector" + len(words).to_bytes(4, "little")
    digest = sha256(prefix)
    live, low, high, reads = 0, None, None, 0
    for word in words:
        digest.update(word.to_bytes(2, "little"))
        reads += 1
        exponent = binade(word)
        if exponent is not None:
            live += 1
            low = exponent if low is None else min(low, exponent)
            high = exponent if high is None else max(high, exponent)
    return dict(length=len(words), format="bf16", nonzero=live, emin=low, emax=high,
                words_sha256=digest.hexdigest(), word_reads=reads, hash_bytes=len(prefix) + 2 * reads)


def certify_scope(scope, observation):
    if scope["live"] == 0 or observation["nonzero"] == 0:
        return dict(span=None, unit_exponent=None, bound=0, exact=True, reason="zero")
    span = scope["emax"] - scope["emin"] + observation["emax"] - observation["emin"]
    unit = scope["emin"] + observation["emin"] - 14
    bound = scope["live"] * 255 ** 2 * 2 ** span
    exact = bound < 2 ** 24 and -126 <= unit <= 104
    return dict(span=span, unit_exponent=unit, bound=bound, exact=exact,
                reason="sufficient" if exact else "unresolved")


def certify(prepared, observation, expected_identity):
    """Scalar metadata only: deliberately separate from all oracle matvecs."""
    if prepared["identity"] != expected_identity:
        raise ValueError("stale cached weight identity")
    if observation["format"] != "bf16" or observation["length"] != expected_identity["shape"][1]:
        raise ValueError("current source format/shape")
    return dict(identity=expected_identity, source_sha256=observation["words_sha256"],
                global_scope=certify_scope(prepared["global_scope"], observation),
                rows=[certify_scope(row, observation) for row in prepared["rows"]],
                accounting=dict(global_tests=1, row_tests=len(prepared["rows"]), receiving_products=0))


def native_matvec(matrix, source):
    result = {}
    for order in ("forward", "reverse"):
        values, events = [], []
        for i, row in enumerate(matrix):
            products = [f32(weight * value) for weight, value in zip(row, source, strict=True)]
            total = 0.0
            indices = range(len(row)) if order == "forward" else reversed(range(len(row)))
            for j in indices:
                exact = total + products[j]
                rounded = f32(exact)
                if rounded != exact:
                    events.append(dict(row=i, column=j, before_word=word32(total), operand_word=word32(products[j]),
                                       after_word=word32(rounded), exact_units=int(exact * 8), rounded_units=int(rounded * 8)))
                total = rounded
            values.append(total)
        result[order] = dict(words32=[word32(value) for value in values], units=[int(value * 8) for value in values], events=events)
    return result


def decoded_matvec(matrix, source):
    result = []
    for row in matrix:
        value = sum((Fraction.from_float(weight) * Fraction.from_float(item) for weight, item in zip(row, source, strict=True)), Fraction(0)) * 8
        assert value.denominator == 1
        result.append(value.numerator)
    return result


def sse(left, right):
    return sum((a - b) ** 2 for a, b in zip(left, right, strict=True))


def actual_gram(matrix):
    integer = [[int(value * 2) for value in row] for row in matrix]
    return [[sum(row[i] * row[j] for row in integer) for j in range(len(integer[0]))] for i in range(len(integer[0]))]


def receiver(matrix, inputs, version):
    words = [[word16(value) for value in row] for row in matrix]
    prepared = prepare_weight_metadata(words, version)
    identity = prepared["identity"]
    guards = [certify(prepared, item["observation"], identity) for item in inputs]
    references = dict(decoded_units=decoded_matvec(matrix, inputs[0]["values"]),
                      native=native_matvec(matrix, inputs[0]["values"]), guard=guards[0])
    references["arithmetic_sse"] = {order: sse(trace["units"], references["decoded_units"]) for order, trace in references["native"].items()}
    profiles = []
    for index, item in enumerate(inputs[1:], start=1):
        decoded, native = decoded_matvec(matrix, item["values"]), native_matvec(matrix, item["values"])
        guard = guards[index]
        ideal = sse(decoded, references["decoded_units"])
        losses = {}
        for order, trace in native.items():
            changed = sse(trace["units"], references["native"][order]["units"])
            absolute = sse(trace["units"], references["decoded_units"])
            losses[order] = dict(native_sse=changed, decoded_sse=absolute,
                                 native_accept=changed <= 2, decoded_accept=absolute <= 2)
        profiles.append(dict(precision=item["precision"], decoded_units=decoded, native=native, guard=guard,
                             source_sse_units=sum((int(value * 4) - int(original * 4)) ** 2 for value, original in zip(item["values"], inputs[0]["values"], strict=True)),
                             source_sse_unit_bits=4, ideal_sse=ideal, ideal_accept=ideal <= 2, losses=losses,
                             joint_guard=dict(global_usable=guard["global_scope"]["exact"] and references["guard"]["global_scope"]["exact"],
                                              row_usable=[left["exact"] and right["exact"] for left, right in zip(guard["rows"], references["guard"]["rows"], strict=True)])))
    return dict(matrix16=words, prepared=prepared, gram_units=actual_gram(matrix), gram_unit_bits=2,
                reference=references, profiles=profiles)


def make_inputs(n):
    source = [1.0, 1.25] + [1.0] * (n - 2)
    inputs = [dict(precision=None, values=source, quantization_word_reads=0)]
    for p in (2, 3):
        multiplier = 2 ** (p - 1)
        inputs.append(dict(precision=p, values=[int(value * multiplier) / multiplier for value in source], quantization_word_reads=n))
    for item in inputs:
        item["words16"] = [word16(value) for value in item["values"]]
        item["observation"] = observe_words(item["words16"])
    return inputs


def pair(identifier, n, exponent):
    inputs = make_inputs(n)
    matrices = [[[2.0 ** exponent if i == j == 0 else 1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]]
    matrices.append([[HADAMARD[i][j] * (2.0 ** exponent if j == 0 else 1.0) / 2 if i < 4 and j < 4 else 1.0 if i == j else 0.0 for j in range(n)] for i in range(n)])
    receivers = [receiver(matrix, inputs, f"n{n}/e{exponent}/W{index}") for index, matrix in enumerate(matrices)]
    recorded_inputs = [{key: value for key, value in item.items() if key != "values"} for item in inputs]
    return dict(id=identifier, n=n, exponent=exponent, inputs=recorded_inputs, receivers=receivers,
                gram_equal=receivers[0]["gram_units"] == receivers[1]["gram_units"],
                product_unit_bits=3, loss_unit_bits=6, budget_units=2, observation_reuse="three vector scans shared by the two alternative receivers")


def guard_control(identifier, matrix, source):
    words, source_words = [[word16(value) for value in row] for row in matrix], [word16(value) for value in source]
    prepared, observation = prepare_weight_metadata(words, identifier), observe_words(source_words)
    return dict(id=identifier, matrix16=words, source16=source_words, prepared=prepared, observation=observation,
                guard=certify(prepared, observation, prepared["identity"]), decoded_units=decoded_matvec(matrix, source), native=native_matvec(matrix, source))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--schema-sha256", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "provenance.json", dict(schema="native-gram-fidelity-v1", protocol_sha256=args.protocol_sha256, schema_sha256=args.schema_sha256,
                                              source_hashes={path: sha256(Path(path).read_bytes()).hexdigest() for path in PATHS},
                                              scope="Finite reference/guard verification; not new conic/rounding theory, trained prevalence or target energy"))
    counts = dict(pairs=0, receivers=0, profiles=0, guard_controls=0)
    try:
        with (args.output / "pairs.jsonl").open("w") as stream:
            for n in (4, 128):
                for exponent in EXPONENTS:
                    value = pair(counts["pairs"], n, exponent)
                    stream.write(json.dumps(value, separators=(",", ":")) + "\n")
                    counts["pairs"] += 1
                    counts["receivers"] += len(value["receivers"])
                    counts["profiles"] += sum(len(item["profiles"]) for item in value["receivers"])
        controls = [guard_control("zero_weights", [[0.0, 0.0], [0.0, 0.0]], [1.0, 1.0]),
                    guard_control("zero_source", [[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0])]
        save(args.output / "guard-controls.json", controls)
        counts["guard_controls"] = len(controls)
        save(args.output / "producer.json", dict(status="recorded", **counts))
        print(json.dumps(dict(status="recorded", **counts)))
    except Exception:
        save(args.output / "producer-failure.json", dict(status="failed", **counts, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
