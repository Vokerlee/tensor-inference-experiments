"""Independent dense replay of header-endpoint LTX outputs and work.

No endpoint producer, sparse receiver or producer metrics are imported. Direct
FP32 queries choose the representation; dense FP64 integer dots are exact under
the bounded domain. All additional products are offline verification only.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_bounded_ltx_refinement import (
    check_metrics,
    containing,
    direct_sources,
    stored,
)
from bounded_bf16_parameters import Parameters
from experiment_evidence import local_checkpoint, save_report, source_provenance
from partial_storage_audit import Audit as PartialStorageAudit
from early_partial_audit import Audit as EarlyPartialAudit

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "array_evidence_audit.py",
    "audit_bounded_ltx_refinement.py",
    "bounded_bf16_parameters.py",
    "experiment_evidence.py",
    "partial_storage_audit.py",
    "early_partial_audit.py",
)


def direct_codes(values, *, extra_coarse_center=False):
    coarse, step, coarse_center = direct_sources(values)["zero-point8"]
    q = np.rint((values / step[..., None]) * np.float32(2)).astype(np.int32)
    lo, hi = np.minimum(q.min(-1), 0), np.maximum(q.max(-1), 0)
    balanced = (q + 128) // 256
    active = np.any(values != 0, axis=-1)
    keep = active & (np.count_nonzero(balanced, axis=-1) <= 4)
    lower_count = np.count_nonzero(q > lo[..., None] + 255, axis=-1)
    upper_count = np.count_nonzero(q < hi[..., None] - 255, axis=-1)
    lower = (
        active
        & ~keep
        & (hi - lo <= 511)
        & (lower_count <= 4)
        & (lower_count <= upper_count)
    )
    upper = active & ~keep & ~lower & (hi - lo <= 511) & (upper_count <= 4)
    refined = keep | lower | upper
    formats = np.where(upper, 3, np.where(lower, 2, np.where(keep, 1, 0))).astype(
        np.uint8
    )
    centers = np.where(
        lower, lo + 128, np.where(upper, hi - 127, np.where(keep, 0, coarse_center))
    ).astype(np.int16)
    if extra_coarse_center:
        candidate = 2 * coarse_center
        outside = (q < candidate[..., None] - 128) | (q > candidate[..., None] + 127)
        added = active & ~refined & (outside.sum(axis=-1) <= 4)
        formats[added] = 4
        centers = np.where(added, candidate, centers).astype(np.int16)
        refined |= added
    full = np.where(
        refined[..., None], q, coarse.astype(np.int32) + coarse_center[..., None]
    )
    high = np.where(
        refined[..., None], (q - centers[..., None] + 128) // 256, 0
    ).astype(np.int8)
    low = (full - centers[..., None] - 256 * high.astype(np.int32)).astype(np.int8)
    steps = np.where(refined, np.ldexp(step, -1), step).astype(np.float32)
    return dict(
        low=low, high=high, centers=centers, steps=steps, formats=formats, full=full
    )


def count_work(source, g, weights):
    low, high, centers = (
        source["low"][:, g],
        source["high"][:, g],
        source["centers"][:, g],
    )
    active = bool(np.any(weights))
    sums = weights.sum(axis=0, dtype=np.int32)
    degree = np.count_nonzero(high, axis=-1)
    assert degree.max(initial=0) <= 4
    offsets = (centers != 0) & bool(np.any(sums))
    count = int(offsets.sum())
    entries = int(degree.sum()) if active else 0
    return dict(
        matrix_low_vectors=int(np.any(low != 0, axis=-1).sum()) if active else 0,
        matrix_high_vectors=0,
        sparse_correction_vectors=int(np.count_nonzero(degree)) if active else 0,
        padded_vector_correction_steps=entries,
        rhs_row_read_bytes=128 * entries,
        offset_correction_vectors=count,
        offset_padded_components=128 * count,
        offset_nonzero_sumw_components=int(np.count_nonzero(sums)) * count,
        offset_once_per_context_sum_read_bytes=256 * bool(count),
        coexisting_offset_high_vectors=(
            int(np.count_nonzero(offsets & (degree > 0))) if active else 0
        ),
        maximum_sparse_coefficient=int(np.abs(high).max(initial=0)) if active else 0,
        maximum_center_magnitude=int(np.abs(centers[offsets]).max(initial=0)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    source = json.loads(args.source.read_text())
    assert (
        source["status"] == "complete"
        and source["full_predeclared_coverage"]
        and len(source["calls"]) == 12
    )
    for name, sha in source["source_sha256"].items():
        assert (
            hashlib.sha256(
                subprocess.check_output(
                    [
                        "git",
                        "show",
                        source["experiments"]["commit"] + ":scripts/" + name,
                    ],
                    cwd=ROOT,
                )
            ).hexdigest()
            == sha
        )
    parent_path = ROOT / source["parent_report"]
    assert digest(parent_path) == source["parent_report_sha256"]
    parent = json.loads(parent_path.read_text())
    assert digest(ROOT / source["source_report"]) == source["source_report_sha256"]
    capture_path = ROOT / parent["capture_report"]
    assert digest(capture_path) == parent["capture_report_sha256"]
    capture = json.loads(capture_path.read_text())
    storage = source.get("partial_storage", {})
    storage_cases = (
        {(c["block"], c["operation"], c["step"]): c for c in storage.get("calls", [])}
        if storage.get("enabled")
        else {}
    )
    early = source.get("early_partial_storage", {})
    early_cases = (
        {
            (c["block"], c["operation"], c["step"]): c["case"]
            for c in early.get("calls", [])
        }
        if early.get("enabled")
        else {}
    )
    reader = Parameters(
        local_checkpoint(parent["repository"], parent["revision"]) / "transformer",
        index_sha256=capture["checkpoint_files_sha256"][
            "transformer/diffusion_pytorch_model.safetensors.index.json"
        ],
    )
    checked = []
    for record in parent["weights"]:
        key = record["checkpoint_key"]
        metadata = next(w for w in capture["weights"] if w["checkpoint_key"] == key)
        tensor = reader.tensor(key, shape=metadata["shape"])
        bias_tensor = reader.tensor(metadata["bias_key"], shape=(4096,))
        cases = []
        for call in source["calls"]:
            if call["checkpoint_key"] != key:
                continue
            path = capture_path.parent / call["arrays"]
            assert digest(path) == call["arrays_sha256"]
            with np.load(path, allow_pickle=False) as data:
                x, native, gate = (
                    data["source_rows"],
                    data["native_projection_rows"],
                    data["gate_rows"],
                )
            assert array_identity(x) == call["source_identity"]
            codes = direct_codes(
                x.reshape(4, -1, 256),
                extra_coarse_center=source.get("extra_coarse_center", False),
            )
            for name in ("low", "high", "centers", "steps", "formats"):
                assert (
                    array_identity(codes[name])
                    == call["source_policy_identities"][name]
                ), name
            cases.append(
                dict(
                    call=call,
                    x=x,
                    native=native,
                    gate=gate,
                    codes=codes,
                    output=np.empty(native.shape, np.float32),
                    reference=np.empty(native.shape, np.float64),
                    hashes={
                        k: hashlib.sha256()
                        for k in ("integer", "source_scaled", "weight_scaled")
                    },
                    work={},
                    integer_words=0,
                    early_audit=(
                        EarlyPartialAudit(
                            early_cases[call["block"], call["operation"], call["step"]],
                            native.shape,
                        )
                        if early_cases
                        else None
                    ),
                    storage_audit=(
                        PartialStorageAudit(
                            storage_cases[
                                call["block"], call["operation"], call["step"]
                            ]["cases"],
                            native.shape,
                        )
                        if storage_cases
                        else None
                    ),
                )
            )
        assert len(cases) == 2
        full_hash = hashlib.sha256()
        bank_hashes = {k: hashlib.sha256() for k in ("codes", "steps")}
        for i, first in enumerate(range(0, 4096, 128)):
            weight, raw_hash = reader.rows(tensor, first, 128)
            bias, bias_hash = reader.rows(bias_tensor, first, 128)
            assert record["payload_blocks"][i] == dict(
                first=first, weight_bf16_sha256=raw_hash, bias_bf16_sha256=bias_hash
            )
            full_hash.update(memoryview(weight).cast("B"))
            for j, case in enumerate(cases):
                reference = (
                    case["x"].astype(np.float64) @ weight.astype(np.float64).T
                    + bias.astype(np.float64)[None]
                )
                case["reference"][:, first : first + 128] = reference
                accumulated = np.zeros((4, 128), np.float32)
                for g in range(case["codes"]["steps"].shape[1]):
                    native_w = weight[:, g * 256 : (g + 1) * 256]
                    step = containing(np.abs(native_w).max(-1), 127)
                    qweight = np.rint(native_w / step[:, None]).astype(np.int8).T
                    if j == 0:
                        bank_hashes["codes"].update(
                            np.ascontiguousarray(qweight).tobytes()
                        )
                        bank_hashes["steps"].update(step.tobytes())
                    if case["early_audit"] is not None:
                        case["early_audit"].before_product(
                            first,
                            g,
                            case["codes"]["steps"].shape[1],
                            case["codes"],
                            qweight,
                            step,
                        )
                    exact = case["codes"]["full"][:, g].astype(
                        np.float64
                    ) @ qweight.astype(np.float64)
                    integer = exact.astype(np.int32)
                    np.testing.assert_array_equal(exact, integer.astype(np.float64))
                    scaled = (
                        integer.astype(np.float32) * case["codes"]["steps"][:, g, None]
                    )
                    weighted = scaled * step[None]
                    if g == 0:
                        accumulated[:] = weighted
                    else:
                        np.add(accumulated, weighted, out=accumulated)
                    if case["storage_audit"] is not None:
                        case["storage_audit"].consume(
                            first,
                            g,
                            case["codes"]["steps"].shape[1],
                            weighted,
                            accumulated,
                        )
                    if case["early_audit"] is not None:
                        case["early_audit"].consume(
                            first,
                            g,
                            case["codes"]["steps"].shape[1],
                            weighted,
                            accumulated,
                        )
                    for kind, value in (
                        ("integer", integer),
                        ("source_scaled", scaled),
                        ("weight_scaled", weighted),
                    ):
                        case["hashes"][kind].update(
                            np.ascontiguousarray(value).tobytes()
                        )
                    for field, value in count_work(case["codes"], g, qweight).items():
                        case["work"][field] = (
                            max(case["work"].get(field, 0), value)
                            if field.startswith("maximum_")
                            else case["work"].get(field, 0) + value
                        )
                    case["integer_words"] += integer.size
                case["output"][:, first : first + 128] = accumulated + bias[None]
                if case["storage_audit"] is not None:
                    case["storage_audit"].finish_panel(first, bias)
                if case["early_audit"] is not None:
                    case["early_audit"].finish_panel(first, bias)
        assert full_hash.hexdigest() == record["native_weight_identity"]["sha256"]
        assert {k: h.hexdigest() for k, h in bank_hashes.items()} == record[
            "prepared_bank_chain"
        ]
        for case in cases:
            expected = case["call"]["case"]
            assert array_identity(case["output"]) == expected["output_identity"]
            assert {k: h.hexdigest() for k, h in case["hashes"].items()} == expected[
                "product_chain"
            ]
            assert case["work"] == expected["work"]
            assert case["integer_words"] == expected["checked_integer_words"]
            assert (
                expected["fixed_array_egress_bytes"]
                == 512 * case["work"]["matrix_low_vectors"]
            )
            check_metrics(
                case["output"], case["reference"], expected["pre_store"], case["gate"]
            )
            check_metrics(
                stored(case["output"]),
                stored(case["reference"]),
                expected["bf16_store_vs_reference"],
            )
            check_metrics(
                stored(case["output"]), case["native"], expected["bf16_store_vs_native"]
            )
            checked.append(
                dict(
                    **{k: case["call"][k] for k in ("step", "block", "operation")},
                    **(
                        {
                            "early_partial_storage": case["early_audit"].finish(
                                case["output"],
                                case["reference"],
                                case["native"],
                                case["gate"],
                            )
                        }
                        if case["early_audit"] is not None
                        else {}
                    ),
                    all_source_queries_outputs_chains_metrics_work_match=True,
                    output_words_checked=case["output"].size,
                    integer_words_checked=case["integer_words"],
                    **(
                        {
                            "partial_storage": case["storage_audit"].finish(
                                case["output"],
                                case["reference"],
                                case["native"],
                                case["gate"],
                            )
                        }
                        if case["storage_audit"] is not None
                        else {}
                    ),
                )
            )
    assert "torch" not in sys.modules
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="complete",
        **provenance,
        source_report=str(args.source),
        source_report_sha256=digest(args.source),
        calls=checked,
        whole_weight_hashes_verified=6,
        output_words_checked=sum(c["output_words_checked"] for c in checked),
        integer_words_checked=sum(c["integer_words_checked"] for c in checked),
        limitations=[
            "Direct source queries/dense integer products, independent of endpoint producer, sparse receiver and producer metrics. Shared bounded reader/older independent arithmetic helpers.",
            "Offline validation only; no new neural trajectory or hardware implementation.",
        ],
    )
    save_report(output / "report.json", result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("status", "output_words_checked", "integer_words_checked")
            }
        )
    )


if __name__ == "__main__":
    main()
