"""Independent rational replay of the fixed receiving-description collision.

No producer, quantizer or envelope implementation is imported. Positive
upward encodings use ordered-word search; RN32 uses the independent rational
codec from the controller audit. Both already have explicit finite domains.
"""

import argparse
from fractions import Fraction as F
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import struct

from audit_monotone_controller import number, power, rounded_word
from audit_norm_summary_native import least_word, require


ROOT = Path(__file__).resolve().parents[1]


@cache
def upper(value, square=False):
    return least_word(F(value), square=square)


def reference_columns(name):
    columns = [[F(0)] * 128 for _ in range(128)]
    columns[0][0] = F(1)
    columns[1][:2] = [F(3, 4), F(3, 4)]
    if name != "zero":
        columns[2][:2] = [F(1), F(1, 4) if name == "quarter" else F(1, 2)]
    return columns


@cache
def reference_receiver(name):
    columns = reference_columns(name)
    sorted_columns = [sorted(map(abs, column), reverse=True) for column in columns]
    prefixes = []
    for column in sorted_columns:
        prefix = [F(0)]
        for value in column:
            prefix.append(prefix[-1] + value)
        prefixes.append(prefix)
    f = [max(prefix[rank] for prefix in prefixes) for rank in range(129)]
    v = [max(column[rank] for column in sorted_columns) if rank < 128 else F(0) for rank in range(129)]
    ranks = [1, 2, 4, 8, 16, 32, 64, 128]
    descriptor = dict(K=128, N=128, weights="BF16", outputs="FP32",
        F=list(map(upper, f)), V=list(map(upper, v)), dyadic_ranks=ranks,
        dyadic_F=[upper(f[rank]) for rank in ranks], dyadic_V=[upper(v[rank]) for rank in ranks])
    nonzero = [[row, output, rounded_word(value)] for output, column in enumerate(columns)
               for row, value in enumerate(column) if value]
    matrix_bytes = b"".join(struct.pack("<I", rounded_word(columns[j][k])) for k in range(128) for j in range(128))
    norms = [[upper(sum(column)), upper(max(column)), upper(sum(value * value for value in column), True)]
             for column in sorted_columns]
    return dict(name=name, descriptor=descriptor,
        verification_only=dict(nonzero_weights=nonzero, full_weight_word_sha256=sha256(matrix_bytes).hexdigest(),
                               per_column_norm_words=norms))


def reference_source(bits):
    x = [F(1), F(1, 2), F(8 if bits == 4 else 128)] + [F(0)] * 125
    codes, exponents, quantized = [], [], []
    limit = 2**(bits - 1) - 1
    for start in range(0, 128, 32):
        group = x[start:start + 32]
        maximum = max(map(abs, group))
        exponent = 0
        if maximum:
            while maximum > limit * power(exponent):
                exponent += 1
            while maximum <= limit * power(exponent - 1):
                exponent -= 1
        exponents.append(exponent)
        for value in group:
            code = max(-limit, min(limit, round(value / power(exponent))))
            codes.append(code)
            quantized.append(code * power(exponent))
    error = [a - b for a, b in zip(x, quantized)]
    return dict(bits=bits, groups=4, channels_per_group=32,
        original_words=list(map(rounded_word, x)), quantized_words=list(map(rounded_word, quantized)),
        residual_words=list(map(rounded_word, error)), codes=codes, exponents=exponents,
        source_norm_words=[upper(sum(map(abs, error))), upper(max(map(abs, error))),
                           upper(sum(value * value for value in error), True)])


@cache
def reference_trace(source_words, column):
    accumulator = F(0)
    products, partials = [], []
    for raw, weight in zip(source_words, column, strict=True):
        exact_product = number(raw) * weight
        product = rounded_word(exact_product)
        require(number(product) == exact_product, "fixed witness product unexpectedly rounded")
        exact_sum = accumulator + number(product)
        partial = rounded_word(exact_sum)
        require(number(partial) == exact_sum, "fixed witness sum unexpectedly rounded")
        accumulator = number(partial)
        products.append(product)
        partials.append(partial)
    return dict(products=products, partials=partials, output_word=rounded_word(accumulator))


def expected_witness():
    receivers = [reference_receiver(name) for name in ("zero", "quarter", "half")]
    sources = [reference_source(bits) for bits in (4, 8)]
    traces, trace_index, cases = [], {}, []
    for source in sources:
        for receiver in receivers:
            name = receiver["name"]
            columns = reference_columns(name)
            contractions = {}
            for label, field in (("original", "original_words"), ("quantized", "quantized_words"), ("residual", "residual_words")):
                refs, output_words = [], []
                for column in columns:
                    trace = reference_trace(tuple(source[field]), tuple(column))
                    key = tuple(trace["products"] + trace["partials"] + [trace["output_word"]])
                    if key not in trace_index:
                        trace_index[key] = len(traces)
                        traces.append(trace)
                    refs.append(trace_index[key])
                    output_words.append(trace["output_word"])
                contractions[label] = dict(trace_indices=refs, output_words=output_words)
            difference = [rounded_word(number(a) - number(b)) for a, b in zip(
                contractions["original"]["output_words"], contractions["quantized"]["output_words"])]
            s, a, c = source["source_norm_words"]
            aa, ss = number(a), number(s)
            q = int(ss // aa)
            residual_mass = ss - q * aa
            sharp = max(aa * sum(sorted(column, reverse=True)[:q])
                        + residual_mass * sorted(column, reverse=True)[q] for column in columns)
            desc = receiver["descriptor"]
            right = next(rank for rank in desc["dyadic_ranks"] if aa * rank >= ss)
            left = right if aa * right == ss else right // 2
            step = upper(aa * number(desc["F"][right]))
            base = upper(aa * number(desc["F"][left]))
            remainder = upper(ss - aa * left)
            tail = upper(number(remainder) * number(desc["V"][left]))
            majorant = upper(number(base) + number(tail))
            norms = receiver["verification_only"]["per_column_norm_words"]
            t2 = max(min(upper(aa * number(d)), upper(ss * number(m))) for d, m, _ in norms)
            cases.append(dict(bits=source["bits"], receiver=name, contractions=contractions,
                difference_words=difference, maximum_word=max(difference), sharp_real_upper_word=upper(sharp),
                current_prefix=dict(step=step, left=majorant, combined=min(step, majorant)),
                full_T2=t2, source_A=a, source_S=s, source_C=c))
    return dict(receivers=receivers, sources=sources, cases=cases, unique_traces=traces,
        contract=dict(K=128, N=128, source_groups=4, source_group_size=32,
                      input_type="BF16", weight_type="BF16", output_type="FP32", product="RN32",
                      reduction="128 ordered RN32 additions from positive zero",
                      difference="RN32 original output minus quantized output",
                      runtime_receiving_information="dimensions/types and pooled all-integer F/V only",
                      verification_metadata_is_runtime_information=False, receiving_products_are_offline=True,
                      hardware_timing=False, energy=False),
        collision=dict(first="quarter", second="half", lower_gap_ratio=[10, 9],
                       scope="specified receiving descriptor, not arbitrary metadata or source information"))


def verify_witness(report):
    expected = expected_witness()
    require({name: report[name] for name in expected} == expected, "fixed witness descriptor, source, output or trace changed")
    descriptors = [item["descriptor"] for item in report["receivers"]]
    require(all(item == descriptors[0] for item in descriptors), "receiver description is not identical")
    masks = [{tuple(value[:2]) for value in item["verification_only"]["nonzero_weights"]}
             for item in report["receivers"]]
    require(masks[1] == masks[2], "quarter/half sparsity masks differ")
    require(report["sources"][0]["residual_words"] == report["sources"][1]["residual_words"], "cross-encoding residual differs")
    for case in report["cases"]:
        target = F(5, 4) if case["receiver"] == "half" else F(9, 8)
        require(number(case["maximum_word"]) == target == number(case["sharp_real_upper_word"]), "fixed target failed")
        require(case["difference_words"] == case["contractions"]["residual"]["output_words"], "fixed linearity check failed")
        require(number(case["current_prefix"]["combined"]) == F(11, 8), "fixed prefix prediction failed")
    require(len(report["unique_traces"]) == 5, "unexpected trace interning")
    return dict(status="complete", cases=6, receivers=3, input_encodings=2, all_integer_ranks=129,
                identical_pooled_F_V=True, quarter_half_masks_equal=True,
                actual_maxima={"zero": "9/8", "quarter": "9/8", "half": "5/4"},
                specified_descriptor_relative_gap="10/9", current_prefix="11/8", full_T2_zero="9/8",
                unique_traces=5, exact_operations_in_unique_traces=1280,
                logical_scalar_operations=589824, output_words=2304,
                all_products_and_sums_exact_in_fixed_RN32_contract=True,
                producer_algorithm_imports=False, hardware_or_neural_quality_claim=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    report = json.loads((directory / "report.json").read_text())
    require(report["status"] == "complete", "incomplete producer result")
    for name, digest in report["provenance"]["source_sha256"].items():
        require(sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == digest, "source changed")
    result = verify_witness(report)
    (directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
