"""Frozen complete-forward-receiver discrimination; no model/package loading."""

import argparse
import ast
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import zipfile

from partial_gram_contrast import (K, N, LEVELS, binary, controls, decoded,
                                   encodings, evaluate, integer_units, prepare,
                                   rounded_word, source_state)


ROOT = Path(__file__).resolve().parents[1]
BASE = Path("reports/statistics/2026-12-04-packet-heldout/cpu-grn-heldout-fine8-200-holdout-20261204")
FILES = {
    "fixed-weight-vectors.npz": "7bdd14b59236e894dc119b923519913cfddc69cb98f6746920194e72df52baca",
    "fine8-sources-000.npz": "2db144367f8151c39aa9f716c53da3dfc0f10b1a3dcbde9d5f3f8bfcf1467238",
    "report.json.gz": "9ce61626f288c1b4d067b644b2023e9b1c691eb53a586c5db91dc8309e2dfe90",
}
STATIC_WORK = {"retained_source_words_bytes", "source_residual_pass_values",
               "level_descriptor_payload", "direct_products", "dense_residual_products"}


def member(archive, name, dtype, shape):
    info = archive.getinfo(name)
    if not 0 < info.file_size < 128 * 1024:
        raise ValueError("frozen selected member size exceeded")
    with archive.open(info) as stream:
        if stream.read(6) != b"\x93NUMPY":
            raise ValueError("NPY magic differs")
        version = stream.read(2)
        if version not in (b"\x01\x00", b"\x02\x00"):
            raise ValueError("unsupported NPY version")
        size = 2 if version[0] == 1 else 4
        length = int.from_bytes(stream.read(size), "little")
        if not 0 < length < 65536:
            raise ValueError("invalid header length")
        header = ast.literal_eval(stream.read(length).decode("latin1"))
        if header != dict(descr=dtype, fortran_order=False, shape=shape):
            raise ValueError("frozen source dtype/shape/order differs")
        data = stream.read()
    count = 1
    for dimension in shape:
        count *= dimension
    code = {"|i1": "b", "<f4": "I", "<i8": "q"}[dtype]
    if len(data) != count * struct.calcsize(code):
        raise ValueError("NPY payload length differs")
    return tuple(value[0] for value in struct.iter_unpack("<" + code, data))


def inputs(root):
    for name, expected in FILES.items():
        path = root / BASE / name
        if path.stat().st_size > 32 * 1024**2 or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("bound source archive changed: " + name)
    with zipfile.ZipFile(root / BASE / "fixed-weight-vectors.npz") as weights, \
            zipfile.ZipFile(root / BASE / "fine8-sources-000.npz") as sources:
        for block in (0, 1, 2):
            layer = f"stages.0.blocks.{block}.mlp.fc2"
            prefix = f"grn_{block:05d}"
            codes = member(weights, layer + ".codes.npy", "|i1", (N, 2, 256))
            steps = member(weights, layer + ".steps.npy", "<f4", (N, 2))
            if any(not 0x00800000 <= word < 0x7F800000 for word in steps):
                raise ValueError("invalid fixed weight scale")
            if any(codes[j * 512 + i] for j in range(N) for i in range(K, 512)):
                raise ValueError("weight padding differs")
            matrix = tuple(tuple(rounded_word(F(codes[j * 512 + i]) * decoded(steps[j * 2 + i // 256]))
                                 for i in range(K)) for j in range(N))
            words = member(sources, prefix + "_sample_result.npy", "<f4", (4, K))
            indices = member(sources, prefix + "_sample_indices.npy", "<i8", (4,))
            if indices != (0, 1045, 2090, 3135):
                raise ValueError("first-image spatial source association differs")
            yield layer, matrix, tuple(words[i * K:(i + 1) * K] for i in range(4)), indices


def save(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def direct_labels(weight_words, state):
    values, exponent = integer_units(decoded(w) for row in weight_words for w in row)
    fine, coarse = [], []
    for j in range(N):
        row = values[j * K:(j + 1) * K]
        fine.append(sum(v * a for v, a in zip(row, state["a"])))
        coarse.append(sum(v * c for v, c in zip(row, state["c"])))
    return dict(fine_outputs=fine, coarse_outputs=coarse,
                fine_energy=sum(v * v for v in fine),
                coarse_energy=sum(v * v for v in coarse),
                output_exponent=exponent + state["exponent"])


def run(output):
    output = output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(schema="partial-gram-forward-contrast-v1", status="running",
                  source_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  files=FILES, data_base=BASE.as_posix(), levels=list(LEVELS),
                  scope="Three full N96/K384 reconstructed-fixed-weight operators; four spatial rows from one frozen image; decoded-real losses only",
                  claims=dict(novelty=False, native_arithmetic=False, network_quality=False,
                              target_energy=False, practical_speed=False),
                  arithmetic="Exact dyadic/rational reference including binary32 code/store and descriptor conversions; no online full receiver",
                  layers=[], cases=[])
    report_path = output / "report.json"
    save(report_path, report)
    pending = []
    try:
        for block, (layer, matrix, sources, indices) in enumerate(inputs(ROOT)):
            prepared = prepare(matrix)
            descriptor = output / f"layer{block}.rows.bin"
            with descriptor.open("xb") as stream:
                for row in prepared["rows"]:
                    for j, word, _ in row:
                        stream.write(struct.pack("<HI", j, word))
            radius_path = output / f"layer{block}.radii.bin"
            radius_path.write_bytes(b"".join(struct.pack("<I", w) for count in LEVELS
                                           for w in prepared["radius_words"][count]))
            report["layers"].append(dict(layer=layer, shape=[N, K], gram_exponent=prepared["exponent"],
                row_mass=prepared["row_mass"], gamma=prepared["gamma"],
                preparation_products=prepared["preparation_products"],
                preparation_work=dict(weight_reconstruction_products=N*K,
                    weight_scale_reads=N*K, padded_weight_code_values=N*512,
                    gram_products=prepared["preparation_products"],
                    gram_accumulations=prepared["preparation_products"],
                    coefficient_rounds=K*K, radius_rounds=K*len(LEVELS),
                    magnitude_sort_keys=K*(K-1),
                    additional="Sorting comparisons, absolute/tail bookkeeping and exact-arithmetic internals are not timed or mapped to hardware"),
                distinct_output_rows=prepared["distinct_output_rows"],
                distinct_input_columns=prepared["distinct_input_columns"],
                descriptors=dict(path=descriptor.name, sha256=sha256(descriptor.read_bytes()).hexdigest(), bytes=descriptor.stat().st_size),
                radii=dict(path=radius_path.name, sha256=sha256(radius_path.read_bytes()).hexdigest(), bytes=radius_path.stat().st_size)))
            for source_row, words in enumerate(sources):
                for bits in (4, 6):
                    encoding = encodings(words, bits)
                    state = source_state(words, encoding)
                    cheap = controls(state, prepared["row_mass"], prepared["gamma"])
                    outcomes, cumulative = [], {}
                    lower = upper = None
                    for count in LEVELS:
                        prefix = tuple(row[:count] for row in prepared["rows"])
                        result = evaluate(state, prefix, prepared["radii"][count], count)
                        lower = result["raw_lower"] if lower is None else max(lower, result["raw_lower"])
                        upper = result["raw_upper"] if upper is None else min(upper, result["raw_upper"])
                        if lower > upper:
                            raise ValueError("empty active cascade interval")
                        if count == 0:
                            cheap["paired_zero"] = result["raw_upper"]
                        control = min(cheap.values())
                        for key, value in result["work"].items():
                            cumulative[key] = value if key in STATIC_WORK else cumulative.get(key, 0) + value
                        result.update(count=count, lower=lower, upper=upper, control_upper=control,
                            nonnegative_unique_interval=[max(0, upper), control] if max(0, upper) < control else None,
                            no_increase_admitted=upper <= 0, cumulative_work=dict(cumulative))
                        outcomes.append(result)
                    case = dict(layer=layer, source_row=source_row, spatial_index=indices[source_row],
                                input_index=0, bits=bits, source_words=words, encoding=encoding,
                                state=state, contrast_exponent=prepared["exponent"] + 2 * state["exponent"],
                                setup_work=dict(source_words=K, source_magnitudes=K,
                                    maximum_comparisons=K-2, scale_upward_conversions=2,
                                    source_divisions=K, quotient_rounds=K,
                                    integer_rounds=2*K, reconstruction_products=2*K,
                                    reconstruction_rounds=2*K, residual_add_subtracts=4*K,
                                    cheap_control_products=3*K+1,
                                    cheap_control_accumulations=2*K,
                                    scope="Literal per-query logical ledger; fine trial is repeated for both queries; not host/device cost"),
                                controls=cheap, outcomes=outcomes)
                    report["cases"].append(case)
                    pending.append((matrix, state, case))
            del prepared
            save(report_path, report)
        # All active records exist before the first full receiving label.
        report["active_complete_before_labels"] = True
        save(report_path, report)
        for matrix, state, case in pending:
            truth = direct_labels(matrix, state)
            truth["contrast"] = truth["coarse_energy"] - truth["fine_energy"]
            case["truth"] = truth
        if len(report["cases"]) != 24 or sum(len(c["outcomes"]) for c in report["cases"]) != 240:
            raise ValueError("incomplete frozen inventory")
        report["status"] = "complete"
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        save(report_path, report)
    print(json.dumps(dict(status=report["status"], cases=24, levels=240,
                         source_revision=report["source_revision"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
