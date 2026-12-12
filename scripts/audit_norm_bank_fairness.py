"""Independent complete replay of norm-bank fairness from archived words.

No producer grouping or bound implementation is imported. Positive FP32
products are reconstructed by the separate integer-significand oracle from
the original prefix audit. Complete derived arrays are verified by canonical
value hashes instead of storing a second copy of deterministic results.
"""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from audit_receiving_prefix_envelope import integer149, products, require


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = "reports/statistics/2026-12-12-receiving-prefix-envelope/evidence.zip"
INPUT_SHA = "d9030a445c22239ae5a5a59845c455d5ef4597b129d6965bab82235fae4683d2"
INF = 0x7F800000


def identity(values):
    values = np.ascontiguousarray(values)
    return dict(dtype=values.dtype.str, shape=list(values.shape), sha256=sha256(values.tobytes()).hexdigest())


def ceil_ratio_level(numerator, denominator):
    require(numerator > 0 and denominator > 0, "positive shape coordinates required")
    level = numerator.bit_length() - denominator.bit_length()
    covered = numerator <= denominator << level if level >= 0 else numerator << -level <= denominator
    return level if covered else level + 1


def bank_reference(norms):
    require(bool(norms), "empty norm bank")
    for column in norms:
        require(len(column) == 3, "three norm coordinates required")
        for word in column:
            integer149(word)
        require(not any(column) or all(column), "partially zero norm profile")
    groups = []
    for dimensions in (2, 3):
        partition = {}
        for index, column in enumerate(norms):
            if not column[0]:
                continue
            d, m, q = map(integer149, column)
            cell = (ceil_ratio_level(d, m),)
            if dimensions == 3:
                cell += (ceil_ratio_level(d, q),)
            partition.setdefault(cell, []).append(index)
        groups.append([dict(cell=list(cell), members=members,
                            maxima=[max(norms[index][i] for index in members) for i in range(dimensions)])
                       for cell, members in sorted(partition.items())])
    return dict(columns=len(norms), global_two_maxima=[max(column[i] for column in norms) for i in range(2)],
                groups2=groups[0], groups3=groups[1],
                scalar_fields=dict(R2=2, T2=2 * len(norms), G2=2 * len(groups[0]), T3=3 * len(norms),
                                   G3=3 * len(groups[1]), prefix=15),
                field_budget_excludes="headers, cell indices, alignment, preparation and table service")


def query(coefficients, columns):
    if not columns:
        return np.zeros(len(coefficients), dtype=np.uint32)
    result = np.zeros(len(coefficients), dtype=np.uint32)
    # Process one prepared coordinate at a time; the uint64 oracle uses exact
    # significands rather than the producer's binary64-product conversion.
    matrix = np.array(columns, dtype=np.uint32)
    minimum = np.full((len(coefficients), len(columns)), INF, dtype=np.uint32)
    for coordinate in range(matrix.shape[1]):
        minimum = np.minimum(minimum, products(coefficients[:, coordinate, None], matrix[None, :, coordinate]))
    return np.maximum(result, minimum.max(axis=1))


def reference_methods(coefficients, columns, bank):
    return dict(R2=query(coefficients[:, :2], [bank["global_two_maxima"]]),
                T2=query(coefficients[:, :2], [column[:2] for column in columns]),
                G2=query(coefficients[:, :2], [group["maxima"] for group in bank["groups2"]]),
                T3=query(coefficients, columns),
                G3=query(coefficients, [group["maxima"] for group in bank["groups3"]]))


def descriptive_ratio(a, b):
    x = a.view(np.float32).astype(np.float64).ravel()
    y = b.view(np.float32).astype(np.float64).ravel()
    selected = np.logical_and.reduce((y > 0, np.isfinite(x), np.isfinite(y)))
    ratios = x[selected] / y[selected]
    quantiles = None
    if ratios.size:
        values = np.quantile(ratios, [0, .5, .9, 1])
        quantiles = {label: float(values[index]) for index, label in enumerate(("min", "median", "p90", "max"))}
    return dict(cases=int(x.size), finite_positive_denominator_cases=int(ratios.size),
                numerator_zero=int(np.count_nonzero(x == 0)), denominator_zero=int(np.count_nonzero(y == 0)),
                numerator_infinite=int(np.count_nonzero(np.isinf(x))),
                denominator_infinite=int(np.count_nonzero(np.isinf(y))), quantiles=quantiles)


def comparison_reference(methods):
    pairs = []
    for left in sorted(methods):
        for right in sorted(methods):
            if left >= right:
                continue
            a, b = methods[left], methods[right]
            pairs.append(dict(numerator=left, denominator=right,
                below=int(np.count_nonzero(a < b)), equal=int(np.count_nonzero(a == b)),
                above=int(np.count_nonzero(a > b)), ratio=descriptive_ratio(a, b)))
    doubled = {}
    for full, grouped in (("T2", "G2"), ("T3", "G3")):
        targets = methods[full]
        finite = targets < INF
        ceiling = np.full(targets.shape, INF, dtype=np.uint32)
        ceiling[finite] = products(np.uint32(0x40000000), targets[finite])
        doubled[full] = dict(finite_headroom=int(np.count_nonzero(ceiling < INF)),
                             vacuous=int(np.count_nonzero(ceiling == INF)),
                             grouped_above_doubled=int(np.count_nonzero(methods[grouped] > ceiling)))
    return dict(pairwise=pairs, zero_counts={name: int(np.count_nonzero(a == 0)) for name, a in methods.items()},
                infinite_counts={name: int(np.count_nonzero(a == INF)) for name, a in methods.items()},
                doubled_full_bounds=doubled)


def verify_report(report):
    require(report["status"] == "complete" and report["case_count"] == 393216, "incomplete result")
    expected_input = dict(path=INPUT_PATH, bytes=4239616, sha256=INPUT_SHA)
    require(report["input"] == expected_input, "changed input identity")
    payload = (ROOT / INPUT_PATH).read_bytes()
    require(len(payload) == 4239616 and sha256(payload).hexdigest() == INPUT_SHA, "input capsule changed")
    for name, digest in report["provenance"]["source_sha256"].items():
        require(sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == digest, "source changed")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        require(set(archive.namelist()) == {"report.json", "audit.json", "summary.json", "arrays.npz"}, "changed input members")
        original = json.loads(archive.read("report.json"))
        original_audit = json.loads(archive.read("audit.json"))
        container = archive.read("arrays.npz")
    require(original["status"] == original_audit["status"] == "complete", "incomplete original result")
    require(original_audit["per_row_bounds"] == 393216, "changed original case count")
    require(sha256(container).hexdigest() == original["arrays_sha256"], "original array bytes changed")
    with np.load(io.BytesIO(container), allow_pickle=False) as archive:
        old = {name: archive[name] for name in ("phi", "three_norm", "step", "left", "source_statistics")}
    for name, value in old.items():
        expected = (2, 4, 32, 32, 3, 3) if name == "source_statistics" else (2, 2, 4, 32, 32, 3, 8)
        require(value.shape == expected and value.dtype == np.dtype("<u4"), "changed array layout")
    profiles = {(item["context"], item["Kpart"], item["Ntile"]): item for item in report["profiles"]}
    chunks = {(item["context"], item["bits"], item["Kpart"], item["Ntile"]): item for item in report["chunks"]}
    require(len(profiles) == len(report["profiles"]) == 48, "incomplete prepared banks")
    require(len(chunks) == len(report["chunks"]) == 96, "incomplete per-chunk hashes")
    full = {name: np.zeros_like(old["phi"]) for name in ("R2", "T2", "G2", "G3")}
    cases = 0
    for profile in original["profiles"]:
        context, part, tile = (profile[name] for name in ("context", "part", "tile"))
        bank = bank_reference(profile["norm_words"])
        expected = dict(context=context, Kpart=part, Ntile=tile, **bank)
        require(expected == profiles[context, part, tile], "prepared membership/maxima/field budget changed")
        for bit_index, bits in enumerate((4, 8)):
            coefficients = old["source_statistics"][bit_index, ..., part, :].reshape(-1, 3)
            methods = reference_methods(coefficients, profile["norm_words"], bank)
            phi = old["phi"][context, bit_index, ..., part, tile].ravel()
            prefix = np.minimum(old["step"][context, bit_index, ..., part, tile], old["left"][context, bit_index, ..., part, tile]).ravel()
            require(bool(np.all(phi <= methods["T2"]) and np.all(methods["T2"] <= methods["G2"])
                         and np.all(methods["G2"] <= methods["R2"]) and np.all(methods["T3"] <= methods["G3"])), "ordering failed")
            require(np.array_equal(methods["T3"], old["three_norm"][context, bit_index, ..., part, tile].ravel()), "archived T3 differs")
            expected_chunk = dict(context=context, bits=bits, Kpart=part, Ntile=tile,
                                  identities={name: identity(values) for name, values in methods.items()},
                                  phi=identity(phi), prefix=identity(prefix))
            require(expected_chunk == chunks[context, bits, part, tile], "per-chunk full-word identity changed")
            for name in full:
                full[name][context, bit_index, ..., part, tile] = methods[name].reshape(4, 32, 32)
            cases += 4096
    groups = []
    for context in range(2):
        for bit_index, bits in enumerate((4, 8)):
            for part in range(3):
                methods = {name: values[context, bit_index, ..., part, :] for name, values in full.items()}
                methods["T3"] = old["three_norm"][context, bit_index, ..., part, :]
                methods["prefix"] = np.minimum(old["step"][context, bit_index, ..., part, :], old["left"][context, bit_index, ..., part, :])
                groups.append(dict(context=context, bits=bits, Kpart=part, cases=32768, **comparison_reference(methods)))
    require(groups == report["groups"], "descriptive comparisons/counters changed")
    require({name: identity(values) for name, values in full.items()} == report["arrays"], "whole-array value identity changed")
    require(cases == 393216, "incomplete replay")
    return dict(status="complete", case_count=cases, derived_bound_words=1572864,
                recomputed_archived_T3_words=393216, profiles=48, chunks=96, summary_groups=12,
                complete_array_hashes=True, producer_algorithm_imports=False,
                input_capsule_sha256=INPUT_SHA,
                preserved_results="all derived words regenerate from old input capsule and frozen source; output capsule stores hashes and complete statistics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    report = json.loads((directory / "report.json").read_text())
    result = verify_report(report)
    (directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
