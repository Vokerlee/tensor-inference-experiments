"""Execute prefix rejection and full-consumer-width budgets on frozen operators."""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from adaptive_sign_extension_packet import pack, unpack
from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from prefix_refinement import RATIOS, degree_budget, encode as stream_encode
from probe_activation_high_correction import encoded_weights
from probe_opportunistic_precision import SOURCES as OLD_SOURCES
from probe_spatial_digit_quality import error_record
from sparse_sign_extension import restore_codes
from winograd_error_observer import restore_products, subtile_inputs
from winograd_precision_control import encode


ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "prefix_refinement.py",
            "adaptive_sign_extension_packet.py",
            "sparse_sign_extension.py",
            *OLD_SOURCES,
        )
    )
)
POLICIES = (("fixed-s8", None), *((f"width-ratio{r}", r) for r in RATIOS))


def receiving_counts(codes, weight, header_lengths):
    flags = (codes < -128) | (codes > 127)
    counts = dict(
        matrix_vectors=0,
        padded_low_input_bytes=0,
        repeated_header_bytes=0,
        repair_opportunities=0,
        nonzero_weight_repair_products=0,
        conditional_compact_tail_inband_transactions=0,
    )
    for p in range(codes.shape[0]):
        active = np.any(codes[p] != 0, axis=-1)
        d = flags[p].sum(axis=-1, dtype=np.int64)
        for first in range(0, weight.shape[-1], 128):
            w = weight[p, :, first : first + 128]
            if not np.any(w):
                continue
            counts["matrix_vectors"] += int(active.sum())
            counts["padded_low_input_bytes"] += 256 * int(active.sum())
            counts["repeated_header_bytes"] += int(header_lengths[p, active].sum())
            counts["repair_opportunities"] += w.shape[-1] * int(d[active].sum())
            nnz = np.count_nonzero(w, axis=-1)
            counts["nonzero_weight_repair_products"] += int(
                np.sum(flags[p, active] * nnz[None, :], dtype=np.int64)
            )
            counts["conditional_compact_tail_inband_transactions"] += int(
                ((codes.shape[-1] + header_lengths[p, active] + 255) // 256).sum()
            )
    return counts


def execute(values, weights, bias, prepared, policy, saved):
    name, ratio = policy
    accumulated = None
    groups = []
    for g, ((coarse, fine), (weight, weight_step)) in enumerate(
        zip(prepared, weights, strict=True)
    ):
        value = values[:, :, 256 * g : 256 * (g + 1)]
        n = weight.shape[-1]
        budget = 8 if ratio is None else degree_budget(value.shape[-1], n, ratio)
        source = stream_encode(
            value, coarse.steps, fine.steps, threshold=budget, lanes=128
        )
        # Offline full-row oracle only; the causal encoder does not consume
        # these complete candidate codes or receiving products to select a mode.
        fine_degree = np.count_nonzero(
            (fine.codes < -128) | (fine.codes > 127), axis=-1
        )
        chosen = (fine_degree > 0) & (fine_degree <= budget)
        expected = np.where(chosen[..., None], fine.codes, coarse.codes).astype(
            np.int32
        )
        np.testing.assert_array_equal(source.refined, chosen)
        np.testing.assert_array_equal(source.codes, expected)
        np.testing.assert_array_equal(
            source.steps, np.where(chosen, fine.steps, coarse.steps)
        )
        headers = []
        lengths = np.empty(source.steps.shape, np.uint16)
        for row, (q, step) in enumerate(
            zip(
                source.codes.reshape(-1, value.shape[-1]),
                source.steps.flat,
                strict=True,
            )
        ):
            packet = pack(q, step)
            low, mask, decoded = unpack(packet)
            np.testing.assert_array_equal(restore_codes(low, mask), q)
            assert decoded.view(np.uint32) == step.view(np.uint32)
            headers.append(packet.header)
            lengths.flat[row] = len(packet.header)
        # This native-wide numerical control is one receiving product. For the
        # bounded integer operands every FP32 partial sum is exact (<2**24),
        # irrespective of BLAS summation order. It is not target performance.
        fp32 = source.codes.astype(np.float32) @ weight.astype(np.float32)
        integer = fp32.astype(np.int32)
        np.testing.assert_array_equal(fp32, integer.astype(np.float32))
        oracle = (source.codes.astype(np.float64) @ weight.astype(np.float64)).astype(
            np.int32
        )
        np.testing.assert_array_equal(integer, oracle)
        partial = (fp32 * source.steps[:, :, None]) * weight_step[:, None, :]
        accumulated = partial if accumulated is None else accumulated + partial
        saved[f"{name}_g{g}_refined"] = source.refined
        saved[f"{name}_g{g}_fine_visits"] = source.fine_visits
        saved[f"{name}_g{g}_degree_seen"] = source.degree_seen
        saved[f"{name}_g{g}_headers"] = np.frombuffer(b"".join(headers), np.uint8)
        errors = np.square(
            source.codes.astype(np.float64) * source.steps[:, :, None]
            - value.astype(np.float64)
        ).sum(axis=-1)
        saved[f"{name}_g{g}_source_error_squared"] = errors
        groups.append(
            dict(
                threshold=budget,
                full_output_width=n,
                source_codes=array_identity(source.codes),
                source_steps=array_identity(source.steps),
                integer_output_identity=array_identity(integer),
                source_error_squared=float(errors.sum()),
                source_header_bytes=int(lengths.sum()),
                encoder=source.statistics,
                **receiving_counts(source.codes, weight, lengths),
            )
        )
    result = restore_products(torch.from_numpy(accumulated), 2).numpy()
    if bias is not None:
        result += bias[None, :, None, None]
    return result, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    old = json.loads(args.source.read_text())
    audit = json.loads(args.audit.read_text())
    assert old["status"] == audit["status"] == "complete" and audit[
        "source_report_sha256"
    ] == digest(args.source)
    affinepath = ROOT / old["affine_report"]
    assert digest(affinepath) == old["affine_report_sha256"]
    affine = json.loads(affinepath.read_text())
    adaptivepath = ROOT / affine["adaptive_report"]
    assert digest(adaptivepath) == affine["adaptive_report_sha256"]
    adaptive = json.loads(adaptivepath.read_text())
    producerpath = ROOT / adaptive["source_report"]
    assert digest(producerpath) == adaptive["source_report_sha256"]
    producer = json.loads(producerpath.read_text())
    precisionpath = ROOT / producer["precision_report"]
    assert digest(precisionpath) == producer["precision_report_sha256"]
    precision = json.loads(precisionpath.read_text())
    workpath = ROOT / precision["source_report"]
    assert digest(workpath) == precision["source_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        audit_report=str(args.audit.resolve().relative_to(ROOT)),
        audit_report_sha256=digest(args.audit),
        operators=[],
        limitations=[
            "Same48 frozen sources/W8/fixed FP32 inverse. FixedS8 is actually replayed; other historical controls are hash-bound inherited evidence, not re-executed here.",
            "Trial A9 codes are actually evaluated in 128-value chunks until the degree exceeds the budget. Rejected rows are actually re-encoded in A8 chunks from retained original source. Both containing range steps are supplied by old reference encodings; the causal path does not consume their codes.",
            "The width budget floor(ratio*K/fullN) is a global hypothetical full-trial cost surrogate, not calibrated chip energy or an optimum when early rejection/metadata/LOW activity are included.",
            "No extra receiving product selects a mode. Native-wide FP32 integer GEMM and separate binary64 oracle verify outputs, not target ISA, cycles, energy or complete-network quality.",
            "Range collection, counter/control/metadata service, FP32 row retention, trial state, weight programming, partial forwarding and queues need separate hardware analysis. Compact-tail transaction counts assume an appropriate frontend and all headers inline; common dynamic scales are charged to the baseline too.",
        ],
    )
    for i, (identity, data, weight, bias) in enumerate(operators(ROOT, workpath)):
        prior = old["operators"][i]
        assert (
            all(prior[k] == v for k, v in identity.items())
            and audit["operators"][i]["passed"]
        )
        historic = next(
            c
            for c in producer["operators"][i]["cases"]
            if c["key"] == "exact-producer-trim"
        )
        weights = encoded_weights(weight, historic["groups"])
        values = subtile_inputs(torch.from_numpy(data["patches"]), 2).numpy()
        prepared = []
        for g, first in enumerate(range(0, values.shape[-1], 256)):
            pair = (
                encode(values[:, :, first : first + 256], 8),
                encode(values[:, :, first : first + 256], 9),
            )
            for name, encoding in zip(["fixed8", "fixed9"], pair):
                previous = next(c for c in prior["cases"] if c["name"] == name)[
                    "groups"
                ][g]
                assert (
                    array_identity(encoding.codes) == previous["source_codes"]
                    and array_identity(encoding.steps) == previous["source_steps"]
                )
            prepared.append(pair)
        cases = []
        saved = {}
        for policy in POLICIES:
            result, groups = execute(values, weights, bias, prepared, policy, saved)
            metrics, region = error_record(result, data["reference_fp64"])
            saved[policy[0] + "_region_error_squared"] = region
            if policy[0] == "fixed-s8":
                golden = next(c for c in prior["cases"] if c["name"] == "adaptive9-s8")
                assert (
                    metrics == golden["metrics"]
                    and array_identity(result) == golden["output_identity"]
                )
                for group, previous in zip(groups, golden["groups"], strict=True):
                    for field in [
                        "source_codes",
                        "source_steps",
                        "integer_output_identity",
                    ]:
                        assert group[field] == previous[field]
                    assert group["matrix_vectors"] == previous["issued_vectors"]
            cases.append(
                dict(
                    name=policy[0],
                    ratio=policy[1],
                    groups=groups,
                    metrics=metrics,
                    output_identity=array_identity(result),
                )
            )
        path = output / f"operator{i:03d}.npz"
        np.savez_compressed(path, **saved)
        report["operators"].append(
            dict(
                **identity,
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
                inherited_controls=[
                    c
                    for c in prior["cases"]
                    if c["name"] in ["fixed8", "fixed9", "adaptive9-s8", "zero-point8"]
                ],
                cases=cases,
            )
        )
        if (i + 1) % 12 == 0:
            save_report(output / "report.json", report)
        print(json.dumps(dict(operator=i, passed=True)), flush=True)
    assert len(report["operators"]) == 48
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - started,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
