"""Produce the frozen, lossless positive response/native arithmetic evidence.

Run only in the bounded hosted gate. This is a fixed synthetic arithmetic test;
it does not measure neural-network quality, accelerator latency or energy.
"""

import argparse
import base64
from bisect import bisect_left
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import platform
import struct
import subprocess
import zipfile

from directed_packing import bf16_word, from_bf16, from_word32, word32
from future_rescale_carrier import encode_word
from positive_response_basis import compile_basis, exact_response, make_book, power_of_two
from positive_response_native import certify, direct_metadata, prepare_mass
from prepared_probability import encode
from response_basis_circuits import (decode_dictionary, decode_positive, prepare_dictionary,
                                    prepare_positive, proportional, signed_repair, weighted_sums)
from response_word_trace import TreeArchive, WordTrace
from response_capsule_io import write_json


ROOT = Path(__file__).resolve().parents[1]
PREMISE = "reports/statistics/2026-12-13-future-rescale/evidence.zip"
PREMISE_SHA = "2df382415841f2237b180a9c4e4597f22a0ab5e4ae103f4631173faec44ec7b6"
FILES = ["scripts/positive_response_basis.py", "scripts/response_word_trace.py",
         "scripts/positive_response_native.py", "scripts/response_basis_circuits.py",
         "scripts/probe_positive_response_basis.py", "scripts/audit_positive_response_basis.py",
         "scripts/audit_response_words.py",
         "scripts/response_capsule_io.py",
         "scripts/preserve_response_capsule.py",
         "tests/test_positive_response_basis.py", ".github/workflows/positive-response-basis.yml",
         "scripts/future_rescale_carrier.py", "scripts/compiled_observer.py",
         "scripts/directed_packing.py", "scripts/prepared_probability.py",
         "scripts/audit_prepared_probability.py", "scripts/audit_packing_comparison.py",
         "scripts/research_log_capsule.py", PREMISE]


def save(path: Path, value) -> None:
    write_json(path, encode(value))


def unpack(text: str, width: int = 4) -> list[int]:
    data = base64.b64decode(text, validate=True)
    if len(data) % width:
        raise ValueError("An archived scalar word array is truncated")
    return list(struct.unpack("<" + ("I" if width == 4 else "H") * (len(data) // width), data))


def b64(values: list[int]) -> str:
    return base64.b64encode(bytes(values)).decode()


class ScalarArchive:
    """Intern complete scalar instructions without dropping trace order."""

    def __init__(self) -> None:
        self.instructions, self._ids = [], {}

    def intern(self, value):
        if isinstance(value, dict):
            output = {key: self.intern(item) for key, item in value.items() if key != "operations"}
            if "operations" in value:
                ids = []
                for instruction in value["operations"]:
                    key = tuple(instruction)
                    if key not in self._ids:
                        self._ids[key] = len(self.instructions)
                        self.instructions.append(instruction)
                    ids.append(self._ids[key])
                output["operation_ids"] = ids
            return output
        if isinstance(value, list):
            return [self.intern(item) for item in value]
        return value


def factorization(compiled: dict) -> list[list[int]]:
    book = make_book(compiled["mode"])
    by_value = {value: i for i, value in enumerate(book.values)}
    output = []
    for code, word in enumerate(compiled["representatives"]):
        source = Fraction(from_bf16(word))
        row = []
        for request in range(20):
            result = exact_response(compiled, code, request)
            assert result == book.quantize(source * power_of_two(-request))
            row.append(by_value[result])
        output.append(row)
    return output


def old_source_bindings(compiled: dict, responses: dict) -> dict:
    path = ROOT / PREMISE
    assert sha256(path.read_bytes()).hexdigest() == PREMISE_SHA
    with zipfile.ZipFile(path) as archive:
        members = {name: sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
        sources = json.loads(archive.read("sources.json"))
        native = json.loads(archive.read("native.json"))
    result = dict(archive=PREMISE, sha256=PREMISE_SHA, members=members, sources={})
    for name in ("bf16", "fp32_boundary"):
        words = unpack(sources[name]["words"])
        codes = base64.b64decode(sources[name]["code8"], validate=True)
        products = unpack(native[name]["products"])
        assert len(products) == len(words) * 20
        answer_record = dict(source_count=len(words), query_count=len(products),
                             h1_source_count=sum(word <= 0x3f800000 for word in words), answers={})
        for mode in ("cap1", "finite-sat"):
            book = make_book(mode)
            midpoints = list(map(float, book.midpoints))
            answers = []
            for i, product in enumerate(products):
                value = from_word32(product)
                code = bisect_left(midpoints, value)
                if code < len(midpoints) and value == midpoints[code] and book.owners[code]:
                    code += 1
                source_index, request = divmod(i, 20)
                retained = codes[source_index]
                assert code == responses[(2, mode)][retained][request]
                if words[source_index] <= 0x3f800000:
                    assert code == responses[(1, mode)][retained][request]
                answers.append(code)
            answer_record["answers"][mode] = b64(answers)
        result["sources"][name] = answer_record
    return result


def geometry(ceiling: int, kind: str, compiled: dict) -> dict:
    if kind == "counter":
        weights = [bf16_word(0.5)] * 4096 + [bf16_word(float(ceiling))]
        lost = [1, -1, 1, 1, 0.5, -0.5, 0, 0]
        tail = [2**-13, -2**-13, 0, 2**-12, 2**-14, -2**-14, 1, -1]
        values = [list(map(bf16_word, lost)) for _ in range(4096)] + [list(map(bf16_word, tail))]
    else:
        assert kind == "classes"
        weights = compiled["representatives"]
        values = [[bf16_word(((3 * c + 5 * t) % 33 - 16) / 16) for t in range(8)]
                  for c in range(len(weights))]
    binding = dict(ceiling=ceiling, kind=kind, weights_bf16=weights,
                   values_bf16=values, physical_columns=128, column_alias=[j % 8 for j in range(128)])
    epoch = sha256(json.dumps(binding, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(**binding, epoch=epoch)


def certificates(circuit: dict, ranges: list[int], mass: dict, book: str, epoch: str) -> list[dict]:
    return [certify(root, bound, mass, circuit["metadata"], book=book, epoch=epoch, range_epoch=epoch)
            for root, bound in zip(circuit["roots"], ranges, strict=True)]


def resource_ledger(case: dict, positive: list[dict], dictionary: list[dict], queries: list[dict]) -> dict:
    count, width = len(case["weights_bf16"]), 128
    copy_count = sum(item["count"] for item in positive[int(case["ceiling"] == 2):])
    padded_adds = lambda n: (1 << (n - 1).bit_length()) - 1 if n else 0
    return dict(
        unit="algorithmic service requests and bytes; not hardware cycles or energy",
        source_classifications=count, initial_quantizations=count,
        source_range_absolute_operations=count * width, source_range_max_operations=(count - 1) * width,
        positive_copy_contributions=copy_count, positive_copy_scalar_leaf_writes=copy_count * width,
        positive_feature_count=len(positive), positive_bare_state_bytes=len(positive) * (width + 1) * 4,
        positive_final_feature_scalar_writes=len(positive) * width,
        positive_query_metadata_bytes_per_row=len(queries) * 20,
        range_metadata_bytes_shared_across_query_rows=width * 4,
        epoch_and_book_binding_bytes_shared=64,
        positive_dense_decoder_fp32_bytes=len(queries) * len(positive) * 4,
        representative_bf16_table_bytes=(240 if case["ceiling"] == 1 else 256) * 2,
        positive_padded_additions=sum(padded_adds(item["count"]) for item in positive) * width,
        positive_initial_product_multiplications=(count * width if case["ceiling"] == 2 else 0),
        dictionary_class_count=len(dictionary), dictionary_bare_state_bytes=len(dictionary) * (width + 1) * 4,
        dictionary_copy_contributions=sum(item["count"] for item in dictionary),
        dictionary_copy_scalar_leaf_writes=sum(item["count"] for item in dictionary) * width,
        dictionary_final_feature_scalar_writes=len(dictionary) * width,
        dictionary_padded_additions=sum(padded_adds(item["count"]) for item in dictionary) * width,
        exact_mass_source_additions=len(queries) * count,
        future_source_quantizations=len(queries) * count,
        mass_metadata_scalar_instructions=sum(len(query["mass"]["operations"]) for query in queries),
        bound_metadata_scalar_instructions={method: sum(len(query[method]["metadata"]["operations"])
                                                       for query in queries)
                                             for method in ("positive", "dictionary", "fresh", "signed", "proportional")},
        fresh_product_multiplications=len(queries) * count * width,
        fresh_padded_additions=len(queries) * padded_adds(count) * width,
        query_scalar_bound_instructions={method: 16 * sum(len(item["operations"]) for query in queries
                                           for item in query[method]["certificates"])
                                         for method in ("positive", "dictionary", "fresh", "signed", "proportional")},
        decode_multiplications={method: width * sum(len(query[method].get("active", [])) for query in queries)
                                for method in ("positive", "dictionary")},
        decoder_scalar_state_reads={method: width * sum(len(query[method].get("active", [])) for query in queries)
                                    for method in ("positive", "dictionary")},
        decoder_padded_additions={method: width * sum(padded_adds(len(query[method].get("active", [])))
                                                    for query in queries)
                                  for method in ("positive", "dictionary")},
        signed_nonzero_correction_products=width * sum(len(query["signed"].get("indices", [])) for query in queries),
        signed_correction_padded_additions=width * sum(padded_adds(len(query["signed"].get("indices", []))) for query in queries),
        signed_recurrence_scalar_operations=width * 3 * (len(queries) - 1),
        signed_retained_numerator_bytes=len(queries) * width * 4,
        proportional_coefficient_difference_acquisition=len(queries) * count,
        fallback_columns_required={method: 16 * sum(not item["accepted"] for query in queries
                                                  for item in query[method]["certificates"])
                                   for method in ("positive", "dictionary", "fresh", "signed", "proportional")},
        fallback_policy="Abstain; exact reference is audited separately. No zero-cost or implemented device fallback claim.",
        input_argument_payload_bytes=count * (width + 1) * 2,
        argument_capacity_bytes=2 * 1024**2, output_fp32_scalars=128,
        lhs_bf16_values_per_issue=128, lhs_fp8_values_per_issue=256,
        lhs_bytes_per_issue=256, output_bytes_per_vector=512,
        excluded_claims=["free source gathering", "spare RHS ports", "native integer feature ISA",
                         "metadata-free capacity", "state-fit implies throughput", "GPU time equals device time",
                         "Python object layout is a native hardware state encoding"],
    )


def native_case(archive: TreeArchive, compiled: dict, kind: str) -> dict:
    case = geometry(compiled["ceiling"], kind, compiled)
    book, epoch = make_book(compiled["mode"]), case["epoch"]
    words = case["weights_bf16"]
    codes = [encode_word(word << 16, compiled["ceiling"]) for word in words]
    values = [[word << 16 for word in row] for row in case["values_bf16"]]
    ranges = [word32(max(abs(from_bf16(row[column])) for row in case["values_bf16"])) for column in range(8)]
    rescale, weight_table = {}, {}
    for source in sorted(set(words)):
        trace = WordTrace()
        products = [trace.binary("mul", source << 16, word32(2.0**-r)) for r in range(compiled["requests"])]
        weight_table[source] = [book.quantize(Fraction(from_word32(product))) for product in products]
        rescale[str(source)] = dict(products=products, operations=trace.operations,
                                    weights=weight_table[source])
    all_weights = [[weight_table[word][r] for word in words] for r in range(compiled["requests"])]
    positive = prepare_positive(archive, compiled, codes, values, all_weights[0])
    dictionary = prepare_dictionary(archive, codes, values)
    queries, previous_signed, initial = [], None, None
    for request, weights in enumerate(all_weights):
        mass = prepare_mass(weights, book.identity, epoch)
        fresh = weighted_sums(archive, values, weights)
        fresh["metadata"] = direct_metadata(mass, fresh["count"], fresh["depth"])
        if request == 0:
            signed = dict(roots=fresh["roots"], metadata=fresh["metadata"], initial_fresh_request=0)
            initial = fresh
        else:
            signed = signed_repair(archive, previous_signed["roots"], previous_signed["metadata"],
                                   queries[-1]["mass"], mass, all_weights[request - 1], weights, values)
        methods = dict(positive=decode_positive(archive, compiled, positive, request, mass),
                       dictionary=decode_dictionary(archive, compiled, dictionary, request, mass, book),
                       fresh=fresh, signed=signed,
                       proportional=proportional(initial["roots"], initial["metadata"], all_weights[0],
                                                 weights, request, mass))
        for circuit in methods.values():
            circuit["certificates"] = certificates(circuit, ranges, mass, book.identity, epoch)
        queries.append(dict(request=request, mass=mass, **methods))
        previous_signed = signed
    return dict(input=case, mode=compiled["mode"], book=book.identity, codes=codes, ranges=ranges,
                rescale=rescale, positive_preparation=positive, dictionary_preparation=dictionary,
                queries=queries, ledger=resource_ledger(case, positive, dictionary, queries))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    folder = parser.parse_args().output
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / "sources.json", dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
         python=platform.python_version(), files={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES}))
    compiled = {(ceiling, mode): compile_basis(ceiling, mode)
                for ceiling in (1, 2) for mode in ("cap1", "finite-sat")}
    responses = {key: factorization(value) for key, value in compiled.items()}
    save(folder / "factors.json", {f"{ceiling}-{mode}": dict(compiled=value, response_codes=responses[(ceiling, mode)])
                                 for (ceiling, mode), value in compiled.items()})
    save(folder / "bindings.json", old_source_bindings(compiled, responses))
    archive, scalars, summaries = TreeArchive(), ScalarArchive(), []
    for (ceiling, mode), value in compiled.items():
        for kind in ("counter", "classes"):
            case = native_case(archive, value, kind)
            name = f"case-{ceiling}-{mode}-{kind}.json"
            save(folder / name, scalars.intern(case))
            summaries.append(dict(file=name, ledger=case["ledger"], accepted={method: sum(
                item["accepted"] for query in case["queries"] for item in query[method]["certificates"])
                for method in ("positive", "dictionary", "fresh", "signed", "proportional")}))
    save(folder / "circuits.json", dict(**archive.export(), scalar_instructions=scalars.instructions))
    save(folder / "report.json", dict(status="producer-complete; independent audit still required", cases=summaries,
         physical_columns=128, distinct_value_types=8, trained_models=False, performance_or_energy_claim=False))
    raw_bytes = sum(path.stat().st_size for path in folder.glob("*.json"))
    assert raw_bytes <= 8 * 1024**2, ("Frozen raw capsule budget exceeded", raw_bytes)
    print(json.dumps(dict(cases=len(summaries), raw_bytes=raw_bytes, numerical_audit_pending=True)))


if __name__ == "__main__":
    main()
