"""One fixed BF16/POT collision for pooled receiving-weight descriptions.

This is a software arithmetic witness, not a model benchmark. Explicit RN32
products and sequential sums are OFFLINE verification work. Shared traces are
interned without dropping any output lane or operation.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np

from experiment_evidence import save_report, source_provenance
from norm_summary_bounds import fp32_word, rn32
from norm_summary_native import multiply, profile as source_profile
from receiving_prefix_envelope import exact_query, native_query, prepare, scaled_word
from sana_prefix_source import quantize


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("probe_prepared_profile_collision.py", "audit_prepared_profile_collision.py",
           "receiving_prefix_envelope.py", "sana_prefix_source.py", "norm_summary_bounds.py",
           "norm_summary_native.py", "experiment_evidence.py", "array_evidence_audit.py",
           "audit_monotone_controller.py", "audit_norm_summary_native.py")


def receiving_columns(name):
    if name not in ("zero", "quarter", "half"):
        raise ValueError("a frozen receiving witness is required")
    columns = [[0] * 128 for _ in range(128)]  # Exact units of 1/4.
    columns[0][0] = 4
    columns[1][:2] = [3, 3]
    if name != "zero":
        columns[2][:2] = [4, 1 if name == "quarter" else 2]
    return columns


def describe(columns):
    prepared = prepare(columns, -2)
    f = [max(prefix[rank] for prefix in prepared.prefixes) for rank in range(129)]
    v = [max(column[rank] for column in prepared.columns) if rank < 128 else 0 for rank in range(129)]
    descriptor = dict(K=128, N=128, weights="BF16", outputs="FP32",
        F=[scaled_word(value, -2) for value in f], V=[scaled_word(value, -2) for value in v],
        dyadic_ranks=list(prepared.ranks), dyadic_F=list(prepared.maximum_words),
        dyadic_V=list(prepared.tail_words))
    return prepared, descriptor


def encoded_source(bits):
    source = np.zeros((4, 32, 1, 1), dtype=np.float32)
    source[0, :3, 0, 0] = (1, .5, 8 if bits == 4 else 128)
    reconstructed, exponents = quantize(source, bits)
    codes = np.ldexp(reconstructed, -exponents[:, None]).astype(np.int32)
    error = source - reconstructed
    record = dict(bits=bits, groups=4, channels_per_group=32,
        original_words=source.reshape(128).view(np.uint32).tolist(),
        quantized_words=reconstructed.reshape(128).view(np.uint32).tolist(),
        residual_words=error.reshape(128).view(np.uint32).tolist(),
        codes=codes.reshape(128).tolist(), exponents=exponents.reshape(4).tolist(),
        source_norm_words=source_profile(error.reshape(128).view(np.uint32).tolist()))
    return record


def column_trace(source_words, column):
    source = np.array(source_words, dtype=np.uint32).view(np.float32)
    accumulator = 0.0
    products, partials = [], []
    for left, right in zip(source, column, strict=True):
        product = rn32(float(left) * (right / 4))
        accumulator = rn32(accumulator + product)
        products.append(fp32_word(product))
        partials.append(fp32_word(accumulator))
    return dict(products=products, partials=partials, output_word=fp32_word(accumulator))


def make_witness():
    traces, trace_index = [], {}
    receivers, cases = [], []
    prepared = {}
    for name in ("zero", "quarter", "half"):
        columns = receiving_columns(name)
        item, descriptor = describe(columns)
        prepared[name] = item
        nonzero = [[row, output, fp32_word(value / 4)] for output, column in enumerate(columns)
                   for row, value in enumerate(column) if value]
        words = np.array(columns, dtype=np.float32).T / np.float32(4)
        receivers.append(dict(name=name, descriptor=descriptor,
            verification_only=dict(nonzero_weights=nonzero,
                                   full_weight_word_sha256=sha256(words.astype("<f4").tobytes()).hexdigest(),
                                   per_column_norm_words=[list(row) for row in item.norm_words])))
    sources = [encoded_source(bits) for bits in (4, 8)]
    for source in sources:
        for receiver in receivers:
            name = receiver["name"]
            columns = receiving_columns(name)
            contractions = {}
            for label, field in (("original", "original_words"), ("quantized", "quantized_words"), ("residual", "residual_words")):
                refs, outputs = [], []
                for column in columns:
                    trace = column_trace(source[field], column)
                    key = tuple(trace["products"] + trace["partials"] + [trace["output_word"]])
                    if key not in trace_index:
                        trace_index[key] = len(traces)
                        traces.append(trace)
                    refs.append(trace_index[key])
                    outputs.append(trace["output_word"])
                contractions[label] = dict(trace_indices=refs, output_words=outputs)
            original = np.array(contractions["original"]["output_words"], dtype=np.uint32).view(np.float32)
            quantized = np.array(contractions["quantized"]["output_words"], dtype=np.uint32).view(np.float32)
            difference = (original - quantized).view(np.uint32).tolist()
            s, a, c = source["source_norm_words"]
            item = prepared[name]
            ideal = exact_query(item, a, s)
            native = native_query(item, a, s)
            t2 = max(min(multiply(a, d), multiply(s, m)) for d, m, _ in item.norm_words)
            cases.append(dict(bits=source["bits"], receiver=name, contractions=contractions,
                difference_words=difference, maximum_word=max(difference),
                sharp_real_upper_word=scaled_word(ideal["phi"], -151),
                current_prefix=native, full_T2=t2, source_A=a, source_S=s, source_C=c))
    return dict(receivers=receivers, sources=sources, cases=cases, unique_traces=traces,
        contract=dict(K=128, N=128, source_groups=4, source_group_size=32,
                      input_type="BF16", weight_type="BF16", output_type="FP32",
                      product="RN32", reduction="128 ordered RN32 additions from positive zero",
                      difference="RN32 original output minus quantized output",
                      runtime_receiving_information="dimensions/types and pooled all-integer F/V only",
                      verification_metadata_is_runtime_information=False,
                      receiving_products_are_offline=True, hardware_timing=False, energy=False),
        collision=dict(first="quarter", second="half", lower_gap_ratio=[10, 9],
                       scope="specified receiving descriptor, not arbitrary metadata or source information"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    directory = parser.parse_args().output
    directory.resolve().relative_to(ROOT / "results")
    directory.mkdir(parents=True, exist_ok=False)
    report = dict(schema=1, status="running", provenance=source_provenance(ROOT, SOURCES),
                  python=platform.python_version(), numpy=np.__version__)
    save_report(directory / "report.json", report)
    report.update(make_witness())
    report["status"] = "complete"
    save_report(directory / "report.json", report)
    print(dict(status="complete", cases=len(report["cases"]), unique_traces=len(report["unique_traces"])), flush=True)


if __name__ == "__main__":
    main()
