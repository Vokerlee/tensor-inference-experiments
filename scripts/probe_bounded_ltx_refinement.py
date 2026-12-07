"""Read existing BF16 LTX weights in bounded blocks; test actual local outputs.

Predeclared blocks0/23/47, attention/FFN last projections, steps0/49. All extra
comparators and FP64 products are offline oracles, not runtime selectors.
No complete transformer or Torch is loaded, and no tensor output is copied.
"""

import argparse
import gc
import gzip
import hashlib
import json
from pathlib import Path
import resource
import sys

import numpy as np

from array_evidence_audit import array_identity, digest, round_bf16
from bounded_bf16_parameters import Parameters
from bounded_projection_refinement import (
    POLICIES,
    EXTRA_POLICIES,
    identities,
    prepare_source,
    product,
    weight_bank,
)
from experiment_evidence import local_checkpoint, save_report, source_provenance
from probe_affine_shared_refinement import SOURCES as OLD_SOURCES

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "bounded_bf16_parameters.py",
            "bounded_projection_refinement.py",
            "unsigned_affine9.py",
            *OLD_SOURCES,
        )
    )
)


def verify_weight_capture(path, current, previous):
    payload = path.read_bytes()
    if path.suffix == ".gz":
        payload = gzip.decompress(payload)
    sha = hashlib.sha256(payload).hexdigest()
    if sha != previous["capture_report_sha256"]:
        raise ValueError("historical weight capture identity differs")
    historical = json.loads(payload)
    fields = (
        "repository",
        "revision",
        "settings",
        "checkpoint_files_sha256",
        "weights",
        "calls",
        "final_latent_sha256",
        "repeat_final_latent_sha256",
        "native_repeat_matches_bytes",
    )
    for key in fields:
        if historical[key] != current[key]:
            raise ValueError("historical/current capture data differ: " + key)
    return dict(
        path=str(path),
        file_sha256=digest(path),
        payload_sha256=sha,
        identical_data_fields=list(fields),
    )


def metrics(value, reference, gate=None):
    error = value.astype(np.float64) - reference.astype(np.float64)
    energy = float(np.square(reference.astype(np.float64)).sum())
    result = dict(
        sum_squared_error=float(np.square(error).sum()),
        relative_l2=float(np.linalg.norm(error) / np.sqrt(energy)) if energy else None,
        maximum_absolute_error=float(np.abs(error).max(initial=0)),
        values=value.size,
        per_row_squared_errors=np.square(error).sum(-1).tolist(),
    )
    if gate is not None:
        result["fixed_gate_weighted_squared_error"] = float(
            np.square(error * gate.astype(np.float64)).sum()
        )
    return result


def add_work(total, work):
    for key, value in work.items():
        if type(value) is not int:
            continue
        if key == "threshold":
            assert total.setdefault(key, value) == value
        elif key.startswith("maximum_"):
            total[key] = max(total.get(key, 0), value)
        else:
            total[key] = total.get(key, 0) + value


def source_join(groups, previous):
    result = {}
    for name in ("zero-point8", "old-two-div-hybrid", "shared-affine-half-step-s4"):
        attr = {
            "zero-point8": "coarse",
            "old-two-div-hybrid": "old",
            "shared-affine-half-step-s4": "shared",
        }[name]
        fields = {}
        for field in ("codes", "steps", "centers"):
            values = np.stack(
                [getattr(getattr(g, attr), field)[0] for g in groups], axis=1
            )
            if field == "codes":
                values = values.astype(np.int32)
            fields[field] = array_identity(values)
            assert fields[field] == previous["groups"][0]["policies"][name][field], (
                name,
                field,
            )
        result[name] = fields
    return result


def case_state(call, capture_root, previous, *, affine9=False):
    path = capture_root / call["arrays"]
    assert digest(path) == call["arrays_sha256"]
    assert str(path.relative_to(ROOT)) == previous["source_arrays"]
    assert call["arrays_sha256"] == previous["source_arrays_sha256"]
    with np.load(path, allow_pickle=False) as data:
        source = data["source_rows"]
        native = data["native_projection_rows"]
        gate = data["gate_rows"]
    assert (
        source.dtype == native.dtype == gate.dtype == np.float32
        and source.shape[0] == 4
        and native.shape == gate.shape == (4, 4096)
    )
    assert np.isfinite(source).all() and np.all((source.view(np.uint32) & 65535) == 0)
    groups = prepare_source(source, affine9=affine9)
    modes = (*POLICIES, *EXTRA_POLICIES) if affine9 else POLICIES
    joined = source_join(groups, previous)
    return dict(
        call=call,
        source=source,
        native=native,
        gate=gate,
        groups=groups,
        source_identities=joined,
        reference=np.empty(native.shape, np.float64),
        raw=np.empty_like(native),
        outputs={name: np.empty_like(native) for name in modes},
        work={name: {} for name in modes},
        hashes={
            name: {
                kind: hashlib.sha256()
                for kind in ("integer", "source_scaled", "weight_scaled")
            }
            for name in modes
        },
        checked_integer_words={name: 0 for name in modes},
    )


def evaluate_panel(state, block, bias, first, weight_hashes):
    width = block.shape[0]
    source = state["source"]
    ref = (
        source.astype(np.float64) @ block.astype(np.float64).T
        + bias.astype(np.float64)[None]
    )
    raw = source @ block.T
    np.add(raw, bias[None], out=raw)
    state["reference"][:, first : first + width] = ref
    state["raw"][:, first : first + width] = raw
    partials = {name: np.zeros((4, width), np.float32) for name in state["outputs"]}
    for g, group in enumerate(state["groups"]):
        weights, steps = weight_bank(block[:, g * 256 : (g + 1) * 256])
        if weight_hashes is not None:
            weight_hashes["codes"].update(np.ascontiguousarray(weights).tobytes())
            weight_hashes["steps"].update(steps.tobytes())
        result = {}
        for name in state["outputs"]:
            scaled, integer, source_scaled, work = product(
                group, weights, steps, policy=name
            )
            if g == 0:
                partials[name][:] = scaled
            else:
                np.add(partials[name], scaled, out=partials[name])
            for kind, value in [
                ("integer", integer),
                ("source_scaled", source_scaled),
                ("weight_scaled", scaled),
            ]:
                state["hashes"][name][kind].update(
                    np.ascontiguousarray(value).tobytes()
                )
            add_work(state["work"][name], work)
            state["checked_integer_words"][name] += integer.size
            result[name] = (integer, source_scaled)
        for part in (0, 1):
            np.testing.assert_array_equal(
                result["zero-point8"][part].view(np.uint32),
                result["zero-point8-unsigned"][part].view(np.uint32),
            )
    for name, value in partials.items():
        np.add(value, bias[None], out=value)
        state["outputs"][name][:, first : first + width] = value


def finish_case(state):
    call = state["call"]
    reference = state["reference"]
    raw = state["raw"]
    native = state["native"]
    gate = state["gate"]
    reference_store = round_bf16(reference.astype(np.float32))
    np.testing.assert_array_equal(
        state["outputs"]["zero-point8"].view(np.uint32),
        state["outputs"]["zero-point8-unsigned"].view(np.uint32),
    )
    cases = []
    for name, output in state["outputs"].items():
        work = state["work"][name]
        low = work.get("matrix_vectors", work.get("matrix_low_vectors", 0))
        high = work.get("matrix_high_vectors", 0)
        stored = round_bf16(output)
        cases.append(
            dict(
                name=name,
                output_identity=array_identity(output),
                pre_store=metrics(output, reference, gate),
                bf16_store_vs_reference=metrics(stored, reference_store),
                bf16_store_vs_native=metrics(stored, native),
                work=work,
                checked_integer_words=state["checked_integer_words"][name],
                product_chain={
                    k: v.hexdigest() for k, v in state["hashes"][name].items()
                },
                low_array_vectors=low,
                high_array_vectors=high,
                fixed_array_egress_bytes=512 * (low + high),
                source_scale_products=4 * 4096 * len(state["groups"]),
                weight_scale_products=4 * 4096 * len(state["groups"]),
            )
        )
    return dict(
        **{
            k: call[k]
            for k in (
                "step",
                "block",
                "operation",
                "checkpoint_key",
                "input_shape",
                "output_shape",
                "arrays",
                "arrays_sha256",
            )
        },
        source_identity=array_identity(state["source"]),
        source_identities=state["source_identities"],
        source_group_statistics=[g.statistics for g in state["groups"]],
        source_policy_identities={
            name: identities(state["groups"], name) for name in state["outputs"]
        },
        reference_identity=array_identity(reference),
        raw_fp32_identity=array_identity(raw),
        raw_fp32_vs_fp64=metrics(raw, reference),
        reference_bf16_vs_native=metrics(reference_store, native),
        reference_bf16_native_word_matches=int(
            np.count_nonzero(reference_store.view(np.uint32) == native.view(np.uint32))
        ),
        native_values=native.size,
        contexts=32 * len(state["groups"]),
        cases=cases
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--weight-provenance", type=Path, required=True)
    parser.add_argument("--weight-capture", type=Path, required=True)
    parser.add_argument("--source-provenance", type=Path, required=True)
    parser.add_argument("--affine9", action="store_true")
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--blocks", nargs="+", type=int, default=[0, 23, 47])
    parser.add_argument(
        "--operations",
        nargs="+",
        choices=["self_attention_out", "ffn_last"],
        default=["self_attention_out", "ffn_last"],
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        len(set(args.blocks)) != len(args.blocks)
        or any(b not in (0, 23, 47) for b in args.blocks)
        or len(set(args.operations)) != len(args.operations)
    ):
        parser.error("unique predeclared blocks/operations required")
    capture_root = args.capture.resolve()
    capture_path = capture_root / "report.json"
    capture = json.loads(capture_path.read_text())
    prior = json.loads(args.weight_provenance.read_text())
    sources = json.loads(args.source_provenance.read_text())
    assert (
        capture["status"] == prior["status"] == sources["status"] == "complete"
        and capture["native_repeat_matches_bytes"]
    )
    capture_identity = verify_weight_capture(args.weight_capture, capture, prior)
    oldweights = {w["checkpoint_key"]: w for w in prior["weights"]}
    compared = None
    if args.compare:
        compared = json.loads(args.compare.read_text())
        assert compared["status"] == "complete"
        assert compared["capture_report_sha256"] == digest(capture_path)
        compared = {
            (c["step"], c["block"], c["operation"]): c for c in compared["calls"]
        }
    source_lookup = {
        (e["step"], e["block"], e["operation"]): e
        for e in sources["entries"]
        if e["family"] == "ltx-denoiser-projection"
    }
    checkpoint = local_checkpoint(capture["repository"], capture["revision"])
    index = "transformer/diffusion_pytorch_model.safetensors.index.json"
    reader = Parameters(
        checkpoint / "transformer",
        index_sha256=capture["checkpoint_files_sha256"][index],
    )
    destination = args.output.resolve()
    destination.relative_to(ROOT / "results")
    destination.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **source_provenance(ROOT, SOURCES),
        capture_report=str(capture_path.relative_to(ROOT)),
        capture_report_sha256=digest(capture_path),
        weight_capture_identity=capture_identity,
        weight_provenance=str(args.weight_provenance),
        weight_provenance_sha256=digest(args.weight_provenance),
        source_provenance=str(args.source_provenance),
        source_provenance_sha256=digest(args.source_provenance),
        extra_policies=list(EXTRA_POLICIES) if args.affine9 else [],
        comparison_report=str(args.compare) if args.compare else None,
        comparison_report_sha256=digest(args.compare) if args.compare else None,
        selection=dict(
            blocks=args.blocks,
            operations=args.operations,
            steps=[0, 49],
            sampled_rows=4,
            k_group=256,
            n_panel=128,
        ),
        repository=capture["repository"],
        revision=capture["revision"],
        weight_format="current-independent symmetric W8 per output channel and K256 group; upward normal FP32 max/127 scale",
        product_order="N128 panel outer, K256 group ascending; merge integer correction, source FP32 scale, weight FP32 scale, FP32 group sum, FP32 bias; BF16 store compared separately",
        hash_chain_order="N panel ascending then K group ascending, C-order bytes of each typed block",
        weights=[],
        calls=[],
        limitations=[
            "Local frozen4-row projection outputs, not full neural trajectories, population/video quality, whole-call traffic or measured chip energy/time.",
            "Five comparator products and FP64 reference are offline validation. No receiving GEMM selects precision; source decisions use only current input ranges/queries.",
            "Native signed/unsigned INT8 and sparse correction paths are proposed hardware contracts; U8 affine is an established arithmetic-equivalent strong baseline, not a novelty claim.",
            "At most4MiB raw BF16/8MiB FP32 full-K row block is host offline weight preparation, not a modeled2MiB ARG allocation. Full shards/model are never loaded.",
            "Complete selected weight tensors are streamed and verified against original FP32-value hashes. Full shard payload hashes are not newly computed. Bias blocks/index/header hashes are recorded.",
            "Reference is FP64 local matrix multiplication plus bias. Native GPU reduction and BF16 output rounding may differ; equality is measured rather than assumed.",
            "Fixed-gate-weighted errors are local diagnostics on captured gates, not a simulated residual path or downstream error guarantee.",
        ]
    )
    save_report(destination / "report.json", report)
    for block in args.blocks:
        for operation in args.operations:
            metadata = next(
                w
                for w in capture["weights"]
                if w["block"] == block and w["operation"] == operation
            )
            key = metadata["checkpoint_key"]
            shape = tuple(metadata["shape"])
            assert shape[0] == 4096 and shape[1] in (4096, 16384)
            tensor = reader.tensor(key, shape=shape)
            bias_tensor = reader.tensor(metadata["bias_key"], shape=(4096,))
            calls = [
                next(
                    c
                    for c in capture["calls"]
                    if c["block"] == block
                    and c["operation"] == operation
                    and c["step"] == step
                )
                for step in (0, 49)
            ]
            states = [
                case_state(
                    c,
                    capture_root,
                    source_lookup[c["step"], block, operation],
                    affine9=args.affine9,
                )
                for c in calls
            ]
            native_hash = hashlib.sha256()
            weight_hashes = {k: hashlib.sha256() for k in ("codes", "steps")}
            payload = []
            for first in range(0, 4096, 128):
                values, raw_hash = reader.rows(tensor, first, 128)
                bias, bias_hash = reader.rows(bias_tensor, first, 128)
                native_hash.update(memoryview(values).cast("B"))
                payload.append(
                    dict(
                        first=first,
                        weight_bf16_sha256=raw_hash,
                        bias_bf16_sha256=bias_hash,
                    )
                )
                for i, state in enumerate(states):
                    evaluate_panel(
                        state, values, bias, first, weight_hashes if i == 0 else None
                    )
            expected = oldweights[key]["native_weight_identity"]
            assert (
                expected["dtype"] == "<f4"
                and expected["shape"] == list(shape)
                and native_hash.hexdigest() == expected["sha256"]
            )
            report["weights"].append(
                dict(
                    block=block,
                    operation=operation,
                    checkpoint_key=key,
                    shape=list(shape),
                    native_weight_identity=expected,
                    full_selected_weight_hash_verified=True,
                    shard=tensor.path.name,
                    shard_recorded_sha256=capture["checkpoint_files_sha256"][
                        "transformer/" + tensor.path.name
                    ],
                    shard_payload_hash_newly_verified=False,
                    header_sha256=tensor.header_sha256,
                    payload_blocks=payload,
                    prepared_bank_chain={
                        k: v.hexdigest() for k, v in weight_hashes.items()
                    },
                )
            )
            for state in states:
                row = finish_case(state)
                if compared is not None:
                    original = compared[row["step"], block, operation]
                    for field in (
                        "source_identity",
                        "source_identities",
                        "reference_identity",
                        "raw_fp32_identity",
                        "reference_bf16_native_word_matches",
                    ):
                        assert row[field] == original[field], field
                    current_cases = {c["name"]: c for c in row["cases"]}
                    for old_case in original["cases"]:
                        assert current_cases[old_case["name"]] == old_case, old_case[
                            "name"
                        ]
                    row["previous_cases_exactly_reproduced"] = True
                report["calls"].append(row)
                print(
                    json.dumps(
                        dict(
                            block=block,
                            operation=operation,
                            step=row["step"],
                            native_words_match=row[
                                "reference_bf16_native_word_matches"
                            ],
                            cases=[
                                dict(
                                    name=c["name"],
                                    sse=c["pre_store"]["sum_squared_error"],
                                )
                                for c in row["cases"]
                            ],
                        )
                    ),
                    flush=True,
                )
            save_report(destination / "report.json", report)
            del states, values, bias
            gc.collect()
    assert "torch" not in sys.modules
    report.update(
        status="complete",
        full_predeclared_coverage=len(report["calls"]) == 12,
        offline_checkpoint_payload_bytes_read=reader.payload_bytes_read,
        peak_raw_weight_block_bytes=reader.peak_payload_block_bytes,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(destination / "report.json", report)


if __name__ == "__main__":
    main()
