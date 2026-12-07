"""Actual bounded LTX projections with header endpoints and signed sparse repair.

Replays all six old policies through the independent oracle; adds the new
coexisting-HIGH/offset receiver on the same weights and four sampled rows.
All extra comparator products are offline validation, never source decisions.
"""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from array_evidence_audit import array_identity, digest, round_bf16
from audit_bounded_ltx_refinement import MODES as BASELINE_MODES, finish, panel, state
from bounded_bf16_parameters import Parameters
from bounded_projection_refinement import weight_bank
from endpoint_affine_refinement import prepare
from endpoint_projection_product import multiply
from experiment_evidence import local_checkpoint, save_report, source_provenance
from probe_bounded_ltx_refinement import SOURCES as RECEIVER_SOURCES, add_work, metrics
from probe_header_endpoint_refinement import SOURCES as HEADER_SOURCES
from partial_storage_probe import Probe as PartialStorageProbe
from early_partial_probe import Probe as EarlyPartialProbe

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "endpoint_projection_product.py",
            "fp32_integer_retirement.py",
            "partial_storage_probe.py",
            "early_partial_probe.py",
            "early_partial_header.py",
            "partial_exponent_envelope.py",
            "partial_state_storage.py",
            "projection_error_factors.py",
            *HEADER_SOURCES,
            *RECEIVER_SOURCES,
        )
    )
)


def prepare_case(observed, source_entry, *, extra_coarse_center=False):
    call = observed["call"]
    assert (
        digest(ROOT / source_entry["source_arrays"])
        == source_entry["source_arrays_sha256"]
        == call["arrays_sha256"]
    )
    values = observed["x"].reshape(4, -1, 256)
    assert len(source_entry["groups"]) == 1
    previous = source_entry["groups"][0]
    assert array_identity(values) == previous["source_identity"]
    selected = prepare(values, endpoint_provider="header")
    for field in ("low", "high", "centers", "steps", "formats"):
        assert (
            array_identity(getattr(selected, field)) == previous[field + "_identity"]
        ), field
    assert array_identity(selected.full_codes()) == previous["full_codes_identity"]
    assert selected.statistics == previous["statistics"]
    if extra_coarse_center:
        selected = prepare(values, endpoint_provider="header", extra_coarse_center=True)
    groups = [
        replace(
            selected,
            **{
                field: getattr(selected, field)[:, g][None]
                for field in ("low", "high", "centers", "steps", "formats", "refined")
            },
        )
        for g in range(values.shape[1])
    ]
    return dict(
        observed=observed,
        policy_name=(
            "header-coarse-center-s4" if extra_coarse_center else "header-endpoint-s4"
        ),
        groups=groups,
        source_identities={
            field: array_identity(getattr(selected, field))
            for field in ("low", "high", "centers", "steps", "formats")
        },
        source_statistics=selected.statistics,
        output=np.empty(observed["native"].shape, np.float32),
        hashes={
            k: hashlib.sha256() for k in ("integer", "source_scaled", "weight_scaled")
        },
        work={},
        integer_words=0,
    )


def receive(
    case, weight, bias, first, *, retirement="int32", observer=None, early_observer=None
):
    accumulated = np.zeros((4, 128), np.float32)
    for g, source in enumerate(case["groups"]):
        bank, steps = weight_bank(weight[:, g * 256 : (g + 1) * 256])
        if early_observer is not None:
            early_observer.before_product(
                first, g, len(case["groups"]), source, bank, steps
            )
        part, integer, work = multiply(source, bank, retirement=retirement)
        source_scaled = part[0]
        weighted = np.multiply(source_scaled, steps[None], dtype=np.float32)
        if g == 0:
            accumulated[:] = weighted
        else:
            np.add(accumulated, weighted, out=accumulated)
        if observer is not None:
            product_view, reference_view = weighted.view(), accumulated.view()
            product_view.flags.writeable = reference_view.flags.writeable = False
            observer.consume(
                first, g, len(case["groups"]), product_view, reference_view
            )
        if early_observer is not None:
            early_observer.consume(first, g, len(case["groups"]), weighted, accumulated)
        for key, value in (
            ("integer", integer[0]),
            ("source_scaled", source_scaled),
            ("weight_scaled", weighted),
        ):
            case["hashes"][key].update(np.ascontiguousarray(value).tobytes())
        add_work(case["work"], work)
        case["integer_words"] += integer.size
    case["output"][:, first : first + 128] = accumulated + bias[None]
    if observer is not None:
        observer.finish_panel(first, bias)
    if early_observer is not None:
        early_observer.finish_panel(first, bias)


def finish_case(case):
    observed = case["observed"]
    verified = finish(observed)
    value, reference = case["output"], observed["reference"]
    assert np.isfinite(value).all()
    work = case["work"]
    new = dict(
        name=case["policy_name"],
        output_identity=array_identity(value),
        product_chain={k: h.hexdigest() for k, h in case["hashes"].items()},
        pre_store=metrics(value, reference, observed["gate"]),
        bf16_store_vs_reference=metrics(
            round_bf16(value), round_bf16(reference.astype(np.float32))
        ),
        bf16_store_vs_native=metrics(round_bf16(value), observed["native"]),
        work=work,
        checked_integer_words=case["integer_words"],
        low_array_vectors=work["matrix_low_vectors"],
        high_array_vectors=0,
        fixed_array_egress_bytes=512 * work["matrix_low_vectors"],
        source_scale_products=4 * 4096 * len(case["groups"]),
        weight_scale_products=4 * 4096 * len(case["groups"]),
    )
    return dict(
        **{
            k: observed["call"][k]
            for k in (
                "step",
                "block",
                "operation",
                "checkpoint_key",
                "arrays",
                "arrays_sha256",
            )
        },
        source_identity=observed["call"]["source_identity"],
        source_policy_identities=case["source_identities"],
        source_group_statistics=case["source_statistics"],
        baselines=observed["call"]["cases"],
        case=new,
        baseline_verification=verified,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--retirement", choices=("int32", "fp32"), default="int32")
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--partial-storage", action="store_true")
    parser.add_argument("--extra-coarse-center", action="store_true")
    parser.add_argument("--baseline-partial-storage", choices=BASELINE_MODES)
    parser.add_argument("--early-partial-storage", action="store_true")
    parser.add_argument(
        "--state-bound-source", choices=("decoded", "metadata"), default="decoded"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(args.parent.read_text())
    assert parent["status"] == "complete" and parent["full_predeclared_coverage"]
    assert len(parent["weights"]) == 6 and len(parent["calls"]) == 12
    expected = {
        (b, o, s)
        for b in (0, 23, 47)
        for o in ("self_attention_out", "ffn_last")
        for s in (0, 49)
    }
    assert {
        (c["block"], c["operation"], c["step"]) for c in parent["calls"]
    } == expected
    compared = json.loads(args.compare.read_text()) if args.compare else None
    if compared is not None:
        assert (
            compared["status"] == "complete" and compared["full_predeclared_coverage"]
        )
        assert compared["parent_report_sha256"] == digest(args.parent)
        assert compared["source_report_sha256"] == digest(args.sources)
    sources = json.loads(args.sources.read_text())
    assert (
        sources["status"] == "complete"
        and sources["all_original_source_fields_and_nonservice_statistics_match"]
    )
    lookup = {
        (e["block"], e["operation"], e["step"]): e
        for e in sources["entries"]
        if e["family"] == "ltx-denoiser-projection"
        and (e["block"], e["operation"], e["step"]) in expected
    }
    assert len(lookup) == 12
    del sources
    capture_path = ROOT / parent["capture_report"]
    assert digest(capture_path) == parent["capture_report_sha256"]
    capture = json.loads(capture_path.read_text())
    reader = Parameters(
        local_checkpoint(parent["repository"], parent["revision"]) / "transformer",
        index_sha256=capture["checkpoint_files_sha256"][
            "transformer/diffusion_pytorch_model.safetensors.index.json"
        ],
    )
    calls = []
    storage_calls = []
    baseline_storage_calls = []
    early_calls = []
    for record in parent["weights"]:
        key = record["checkpoint_key"]
        metadata = next(w for w in capture["weights"] if w["checkpoint_key"] == key)
        tensor = reader.tensor(key, shape=metadata["shape"])
        bias_tensor = reader.tensor(metadata["bias_key"], shape=(4096,))
        cases = [
            prepare_case(
                state(c, capture_path.parent),
                lookup[c["block"], c["operation"], c["step"]],
                extra_coarse_center=args.extra_coarse_center,
            )
            for c in parent["calls"]
            if c["checkpoint_key"] == key
        ]
        assert len(cases) == 2
        observers = [
            PartialStorageProbe(c["output"].shape) if args.partial_storage else None
            for c in cases
        ]
        baseline_observers = [
            (
                PartialStorageProbe(c["output"].shape)
                if args.baseline_partial_storage
                else None
            )
            for c in cases
        ]
        early_observers = [
            (
                EarlyPartialProbe(
                    c["output"].shape, bound_source=args.state_bound_source
                )
                if args.early_partial_storage
                else None
            )
            for c in cases
        ]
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
                panel(
                    case["observed"],
                    weight,
                    bias,
                    first,
                    bank_hashes if j == 0 else None,
                    observers=(
                        {args.baseline_partial_storage: baseline_observers[j]}
                        if args.baseline_partial_storage
                        else None
                    ),
                )
                receive(
                    case,
                    weight,
                    bias,
                    first,
                    retirement=args.retirement,
                    observer=observers[j],
                    early_observer=early_observers[j],
                )
        assert full_hash.hexdigest() == record["native_weight_identity"]["sha256"]
        assert {k: h.hexdigest() for k, h in bank_hashes.items()} == record[
            "prepared_bank_chain"
        ]
        calls.extend(finish_case(c) for c in cases)
        if args.baseline_partial_storage:
            for case, observer in zip(cases, baseline_observers, strict=True):
                observed = case["observed"]
                baseline_storage_calls.append(
                    dict(
                        **{
                            k: observed["call"][k]
                            for k in ("block", "step", "operation")
                        },
                        cases=observer.finish(
                            observed["outputs"][args.baseline_partial_storage],
                            observed["reference"],
                            observed["native"],
                            observed["gate"],
                            metrics,
                        ),
                    )
                )
        if args.partial_storage:
            for case, observer in zip(cases, observers, strict=True):
                observed = case["observed"]
                storage_calls.append(
                    dict(
                        **{
                            k: observed["call"][k]
                            for k in ("block", "step", "operation")
                        },
                        cases=observer.finish(
                            case["output"],
                            observed["reference"],
                            observed["native"],
                            observed["gate"],
                            metrics,
                        ),
                    )
                )
        if args.early_partial_storage:
            for case, observer in zip(cases, early_observers, strict=True):
                observed = case["observed"]
                early_calls.append(
                    dict(
                        **{
                            k: observed["call"][k]
                            for k in ("block", "step", "operation")
                        },
                        case=observer.finish(
                            case["output"],
                            observed["reference"],
                            observed["native"],
                            observed["gate"],
                            metrics,
                        ),
                    )
                )
    assert "torch" not in sys.modules
    if compared is not None:
        # Entire call dictionaries include all source fields, all six old
        # policies, the new output/product hashes, metrics and service counts.
        assert calls == compared["calls"]
        if args.partial_storage and compared.get("partial_storage", {}).get("enabled"):
            assert storage_calls == compared["partial_storage"]["calls"]
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="complete",
        **provenance,
        full_predeclared_coverage=True,
        parent_report=str(args.parent),
        parent_report_sha256=digest(args.parent),
        source_report=str(args.sources),
        source_report_sha256=digest(args.sources),
        retirement=args.retirement,
        extra_coarse_center=args.extra_coarse_center,
        comparison_report=str(args.compare) if args.compare else None,
        comparison_report_sha256=digest(args.compare) if args.compare else None,
        entire_compared_calls_match=compared is not None,
        baseline_partial_storage=dict(
            enabled=args.baseline_partial_storage is not None,
            source_policy=args.baseline_partial_storage,
            calls=baseline_storage_calls,
            limitations=[
                "Uses the same baseline weighted products; no extra matrix operation is introduced by storage observers.",
                "The FP32 control must match its original source-policy output exactly; only nonterminal feedback states are encoded.",
                "This crosses local numerical controls, not full-model quality or demonstrated physical scheduling/energy.",
            ],
        ),
        partial_storage=dict(
            enabled=args.partial_storage,
            calls=storage_calls,
            prefix_record_columns=[
                "output_panel_first",
                "k_group",
                "transferred_sse",
                "local_storage_sse",
                "twice_inner_product",
                "stored_total_sse",
            ],
            limitations=[
                "Storage controls are established baselines, not a new adaptive method or reproduction of HBQ/APSQ.",
                "Only nonterminal feedback states are encoded; every matrix product and original FP32 result remain unchanged.",
                "Logical payload/metadata bytes exclude physical transaction, packing, raw-delay and bank/queue costs.",
                "All four-row local prefix/error diagnostics are offline; no per-network calibration, controller GEMM or full-neural-quality claim.",
            ],
        ),
        early_partial_storage=dict(
            enabled=args.early_partial_storage,
            bound_source=args.state_bound_source,
            calls=early_calls,
            header_record_columns=[
                "output_panel_first",
                "k_group",
                "early_bound_rows",
                "offline_new_state_max_rows",
                "early_exponent_rows",
            ],
            limitations=[
                "Header prediction precedes the multiply; new-state maxima/error factors/actual-max codec comparisons are offline diagnostics.",
                "Old-state reduction and prepared metadata need physical services; no unmeasured latency/energy benefit or novel norm theorem is claimed.",
                "Finite bound/storage failure is unsupported, with no free raw escape.",
            ],
        ),
        calls=calls,
        whole_weight_hashes_verified=6,
        payload_bytes_read=reader.payload_bytes_read,
        peak_payload_block_bytes=reader.peak_payload_block_bytes,
        limitations=[
            "Same twelve local four-row projections, not complete neural trajectories, population quality, full-call traffic or hardware energy/time.",
            "Every source selection matches the full336-entry header campaign; all six old-policy outputs/product chains/work are independently replayed.",
            "All new merged integers match direct INT64 full-code products; extra products are offline verification only.",
            "Native signed I8 and coexisting sparse-HIGH/offset service are proposed hardware contracts; no native U8 requirement or extra controller GEMM.",
            "Bounded full-K N128 weight blocks are host preparation, not a2MiB ARG schedule. Native weight hashes and prepared banks reproduce.",
            "SUMW can be prepared offline and register resident; context byte demands are not assumed per-row SRAM reads.",
            "Header/counter stream feasibility, sparse service ports, packing/holding, output/partial-sum traffic and full-task quality remain to be verified.",
            "FP32 retirement assumes a correct I8 LOW dot encoded as canonical FP32 integers and correctly rounded binary32 correction. Reference input-validation scans and I32 hashes are offline guards/diagnostics, not live port requirements.",
        ],
    )
    save_report(output / "report.json", result)
    print(
        json.dumps(
            dict(
                status="complete",
                calls=len(calls),
                new_integer_words_checked=sum(
                    c["case"]["checked_integer_words"] for c in calls
                ),
            )
        )
    )


if __name__ == "__main__":
    main()
