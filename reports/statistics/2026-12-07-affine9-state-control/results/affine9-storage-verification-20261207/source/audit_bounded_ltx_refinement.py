"""Independent dense integer oracle for bounded LTX receiving and event counts.

Does not import the source encoders, selectors, sparse product implementations
or producer metrics. All additional receiving products are offline validation,
never a runtime precision decision. Original weights are streamed in bounded
blocks and checked against the historical full-tensor hashes again.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys

import numpy as np

from array_evidence_audit import array_identity, digest
from bounded_bf16_parameters import Parameters
from experiment_evidence import local_checkpoint, save_report

ROOT = Path(__file__).resolve().parents[1]
MODES = (
    "zero-point8",
    "zero-point8-unsigned",
    "old-two-div-hybrid",
    "shared-affine-half-step-s4",
    "uniform-symmetric9",
    "uniform-affine9-unsigned",
)


def containing(maximum, limit):
    exact = np.where(maximum > 0, maximum.astype(np.float64) / limit, 1)
    rounded = exact.astype(np.float32)
    return np.where(
        rounded.astype(np.float64) < exact,
        np.nextafter(rounded, np.float32(np.inf)),
        rounded,
    )


def direct_sources(values):
    lower = np.minimum(values.min(-1), np.float32(0))
    upper = np.maximum(values.max(-1), np.float32(0))
    span = upper.astype(np.float64) - lower.astype(np.float64)
    coarse_step = containing(span, 255)
    zero = np.clip(np.rint(-lower / coarse_step), 0, 255).astype(np.int16)
    zero = np.where(span == 0, 128, zero).astype(np.int16)
    normalized = values / coarse_step[..., None]
    coarse = (np.clip(np.rint(normalized) + zero[..., None], 0, 255) - 128).astype(
        np.int32
    )
    center = (128 - zero).astype(np.int16)
    symmetric_step = containing(np.abs(values).max(-1), 255)
    symmetric = np.rint(values / symmetric_step[..., None]).astype(np.int32)
    degree = np.count_nonzero((symmetric + 128) // 256, axis=-1)
    old = (span > 0) & (coarse_step >= symmetric_step) & (degree > 0) & (degree <= 4)
    half = np.rint(normalized * np.float32(2)).astype(np.int32)
    half_degree = np.count_nonzero((half + 128) // 256, axis=-1)
    shared = (span > 0) & (half_degree <= 4)
    nine_step = containing(span, 511)
    nine_zero = np.clip(np.rint(-lower / nine_step), 0, 511).astype(np.int16)
    nine_zero = np.where(span == 0, 0, nine_zero).astype(np.int16)
    nine = np.clip(
        np.rint(values / nine_step[..., None]) + nine_zero[..., None], 0, 511
    ).astype(np.int32)
    return {
        "zero-point8": (coarse.astype(np.int8), coarse_step, center),
        "zero-point8-unsigned": (
            (coarse + 128).astype(np.uint8),
            coarse_step,
            (center - 128).astype(np.int16),
        ),
        "old-two-div-hybrid": (
            np.where(old[..., None], symmetric, coarse).astype(np.int32),
            np.where(old, symmetric_step, coarse_step).astype(np.float32),
            np.where(old, 0, center).astype(np.int16),
        ),
        "shared-affine-half-step-s4": (
            np.where(shared[..., None], half, coarse).astype(np.int32),
            np.where(shared, np.ldexp(coarse_step, -1), coarse_step).astype(np.float32),
            np.where(shared, 0, center).astype(np.int16),
        ),
        "uniform-symmetric9": (
            symmetric,
            symmetric_step,
            np.zeros(center.shape, np.int16),
        ),
        "uniform-affine9-unsigned": (nine, nine_step, -nine_zero),
    }


def events(codes, centers, weights, mode):
    active = bool(np.any(weights))
    sums = weights.sum(0, dtype=np.int32)
    if mode == "zero-point8":
        low = codes.astype(np.int32)
        high = np.zeros_like(low)
    elif mode == "zero-point8-unsigned":
        low = codes.astype(np.int32)
        high = np.zeros_like(low)
    elif mode == "uniform-affine9-unsigned":
        low = codes & 255
        high = codes >> 8
    else:
        high = (codes.astype(np.int32) + 128) // 256
        low = codes.astype(np.int32) - 256 * high
    degrees = np.count_nonzero(high, axis=-1)
    sparse = (degrees > 0) & (degrees <= 4)
    return dict(
        low_vectors=int(np.any(low != 0, axis=-1).sum()) if active else 0,
        high_vectors=int((degrees > 4).sum()) if active else 0,
        sparse_steps=int(degrees[sparse].sum()) if active else 0,
        offset_vectors=int(np.count_nonzero(centers)) if np.any(sums) else 0,
        maximum_sparse_coefficient=(
            int(np.abs(high[sparse]).max(initial=0)) if active else 0
        ),
    )


def stored(values):
    bits = values.astype(np.float32).view(np.uint32)
    high = bits >> 16
    low = bits & 65535
    increment = (low > 32768) | ((low == 32768) & ((high & 1) != 0))
    return ((high + increment.astype(np.uint32)) << 16).view(np.float32)


def check_metrics(values, reference, record, gate=None):
    error = values.astype(np.float64) - reference.astype(np.float64)
    squared = np.square(error)
    energy = float(np.square(reference.astype(np.float64)).sum())
    measured = dict(
        sum_squared_error=float(squared.sum()),
        relative_l2=float(np.sqrt(squared.sum() / energy)) if energy else None,
        maximum_absolute_error=float(np.abs(error).max(initial=0)),
        values=values.size,
        per_row_squared_errors=squared.sum(-1).tolist(),
    )
    if gate is not None:
        measured["fixed_gate_weighted_squared_error"] = float(
            np.square(error * gate.astype(np.float64)).sum()
        )
    for key, value in measured.items():
        if value is None:
            assert record[key] is None
        else:
            np.testing.assert_allclose(
                value, record[key], rtol=1e-12, atol=1e-12, err_msg=key
            )


def state(call, capture_root):
    path = capture_root / call["arrays"]
    assert digest(path) == call["arrays_sha256"]
    with np.load(path, allow_pickle=False) as data:
        x = data["source_rows"]
        native = data["native_projection_rows"]
        gate = data["gate_rows"]
    assert array_identity(x) == call["source_identity"]
    groups = []
    for g in range(x.shape[1] // 256):
        direct = direct_sources(x[None, :, g * 256 : (g + 1) * 256])
        for mode, (q, s, c) in direct.items():
            record = call["source_policy_identities"][mode][g]
            assert array_identity(q) == record["codes"], (mode, g, "codes")
            assert array_identity(s) == record["steps"], (mode, g, "steps")
            assert array_identity(c) == record["centers"], (mode, g, "centers")
        groups.append(direct)
    return dict(
        call=call,
        x=x,
        native=native,
        gate=gate,
        groups=groups,
        reference=np.empty(native.shape, np.float64),
        raw=np.empty_like(native),
        outputs={m: np.empty_like(native) for m in MODES},
        hashes={
            m: {
                k: hashlib.sha256()
                for k in ("integer", "source_scaled", "weight_scaled")
            }
            for m in MODES
        },
        work={
            m: dict(
                low_vectors=0,
                high_vectors=0,
                sparse_steps=0,
                offset_vectors=0,
                maximum_sparse_coefficient=0,
            )
            for m in MODES
        },
        integer_words=0,
    )


def panel(observed, weight, bias, first, weight_hashes, *, observers=None):
    observers = {} if observers is None else observers
    if not set(observers) <= set(MODES):
        raise ValueError("a declared source-policy observer is required")
    observed["reference"][:, first : first + 128] = (
        observed["x"].astype(np.float64) @ weight.astype(np.float64).T
        + bias.astype(np.float64)[None]
    )
    observed["raw"][:, first : first + 128] = observed["x"] @ weight.T + bias[None]
    accumulated = {m: np.zeros((4, 128), np.float32) for m in MODES}
    for g, direct in enumerate(observed["groups"]):
        native = weight[:, g * 256 : (g + 1) * 256]
        steps = containing(np.abs(native).max(-1), 127)
        qweight = np.rint(native / steps[:, None]).astype(np.int8).T
        if weight_hashes is not None:
            weight_hashes["codes"].update(np.ascontiguousarray(qweight).tobytes())
            weight_hashes["steps"].update(steps.tobytes())
        for mode, (q, scale, center) in direct.items():
            full = q[0].astype(np.int64) + center[0, :, None]
            exact = full.astype(np.float64) @ qweight.astype(np.float64)
            integer = exact.astype(np.int32)
            np.testing.assert_array_equal(exact, integer.astype(np.float64))
            assert np.abs(integer).max(initial=0) < 2**24
            source_scaled = integer.astype(np.float32) * scale[0, :, None]
            weight_scaled = source_scaled * steps[None]
            if g == 0:
                accumulated[mode][:] = weight_scaled
            else:
                np.add(accumulated[mode], weight_scaled, out=accumulated[mode])
            if mode in observers:
                product_view, reference_view = (
                    weight_scaled.view(),
                    accumulated[mode].view(),
                )
                product_view.flags.writeable = reference_view.flags.writeable = False
                observers[mode].consume(
                    first, g, len(observed["groups"]), product_view, reference_view
                )
            for kind, value in [
                ("integer", integer),
                ("source_scaled", source_scaled),
                ("weight_scaled", weight_scaled),
            ]:
                observed["hashes"][mode][kind].update(
                    np.ascontiguousarray(value).tobytes()
                )
            count = events(q[0].astype(np.int32), center[0], qweight, mode)
            for key, value in count.items():
                if key.startswith("maximum_"):
                    observed["work"][mode][key] = max(
                        observed["work"][mode][key], value
                    )
                else:
                    observed["work"][mode][key] += value
            observed["integer_words"] += integer.size
    for mode, value in accumulated.items():
        observed["outputs"][mode][:, first : first + 128] = value + bias[None]
        if mode in observers:
            observers[mode].finish_panel(first, bias)


def finish(observed):
    call = observed["call"]
    reference = observed["reference"]
    native = observed["native"]
    gate = observed["gate"]
    assert array_identity(reference) == call["reference_identity"]
    assert array_identity(observed["raw"]) == call["raw_fp32_identity"]
    check_metrics(observed["raw"], reference, call["raw_fp32_vs_fp64"])
    reference_store = stored(reference)
    check_metrics(reference_store, native, call["reference_bf16_vs_native"])
    assert (
        int((reference_store.view(np.uint32) == native.view(np.uint32)).sum())
        == call["reference_bf16_native_word_matches"]
    )
    for record in call["cases"]:
        mode = record["name"]
        value = observed["outputs"][mode]
        assert array_identity(value) == record["output_identity"], (mode, "output")
        assert {
            k: h.hexdigest() for k, h in observed["hashes"][mode].items()
        } == record["product_chain"], (mode, "productchain")
        check_metrics(value, reference, record["pre_store"], gate)
        check_metrics(stored(value), reference_store, record["bf16_store_vs_reference"])
        check_metrics(stored(value), native, record["bf16_store_vs_native"])
        work = observed["work"][mode]
        saved = record["work"]
        assert work["low_vectors"] == record["low_array_vectors"]
        assert work["high_vectors"] == record["high_array_vectors"]
        assert saved.get("padded_vector_correction_steps", 0) == work["sparse_steps"]
        assert (
            saved.get("offset_correction_vectors", saved.get("correction_vectors", 0))
            == work["offset_vectors"]
        )
        assert (
            saved.get("maximum_sparse_coefficient", 0)
            == work["maximum_sparse_coefficient"]
        )
        assert record["fixed_array_egress_bytes"] == 512 * (
            work["low_vectors"] + work["high_vectors"]
        )
        assert record["checked_integer_words"] == call["contexts"] * 4 * 128
    return dict(
        block=call["block"],
        operation=call["operation"],
        step=call["step"],
        output_words_checked=6 * native.size,
        integer_words_checked=observed["integer_words"],
        all_six_outputs_and_product_chains_match=True,
        work=observed["work"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    r = json.loads(args.source.read_text())
    assert (
        r["status"] == "complete"
        and r["full_predeclared_coverage"]
        and len(r["calls"]) == 12
    )
    assert (
        r["extra_policies"] == ["uniform-affine9-unsigned"]
        and not r["experiments"]["dirty"]
    )
    for name, sha in r["source_sha256"].items():
        assert (
            hashlib.sha256(
                subprocess.check_output(
                    ["git", "show", r["experiments"]["commit"] + ":scripts/" + name],
                    cwd=ROOT,
                )
            ).hexdigest()
            == sha
        ), name
    capture_path = ROOT / r["capture_report"]
    assert digest(capture_path) == r["capture_report_sha256"]
    capture = json.loads(capture_path.read_text())
    capture_root = capture_path.parent
    for field in ("weight_provenance", "source_provenance", "comparison_report"):
        assert digest(ROOT / r[field]) == r[field + "_sha256"]
    identity = r["weight_capture_identity"]
    archived = ROOT / identity["path"]
    assert digest(archived) == identity["file_sha256"]
    payload = gzip.decompress(archived.read_bytes())
    assert hashlib.sha256(payload).hexdigest() == identity["payload_sha256"]
    old_capture = json.loads(payload)
    for key in identity["identical_data_fields"]:
        assert old_capture[key] == capture[key]
    prior = json.loads((ROOT / r["comparison_report"]).read_text())
    previous = {(c["step"], c["block"], c["operation"]): c for c in prior["calls"]}
    for call in r["calls"]:
        current = {c["name"]: c for c in call["cases"]}
        for c in previous[call["step"], call["block"], call["operation"]]["cases"]:
            assert current[c["name"]] == c
    checkpoint = local_checkpoint(r["repository"], r["revision"])
    reader = Parameters(
        checkpoint / "transformer",
        index_sha256=capture["checkpoint_files_sha256"][
            "transformer/diffusion_pytorch_model.safetensors.index.json"
        ],
    )
    checked = []
    for record in r["weights"]:
        key = record["checkpoint_key"]
        metadata = next(w for w in capture["weights"] if w["checkpoint_key"] == key)
        tensor = reader.tensor(key, shape=metadata["shape"])
        bias_tensor = reader.tensor(metadata["bias_key"], shape=(4096,))
        cases = [
            state(c, capture_root) for c in r["calls"] if c["checkpoint_key"] == key
        ]
        assert len(cases) == 2
        full_hash = hashlib.sha256()
        weight_hashes = {k: hashlib.sha256() for k in ("codes", "steps")}
        for i, first in enumerate(range(0, 4096, 128)):
            values, raw_hash = reader.rows(tensor, first, 128)
            bias, bias_hash = reader.rows(bias_tensor, first, 128)
            assert record["payload_blocks"][i] == dict(
                first=first, weight_bf16_sha256=raw_hash, bias_bf16_sha256=bias_hash
            )
            full_hash.update(memoryview(values).cast("B"))
            for j, case in enumerate(cases):
                panel(case, values, bias, first, weight_hashes if j == 0 else None)
        assert full_hash.hexdigest() == record["native_weight_identity"]["sha256"]
        assert {k: h.hexdigest() for k, h in weight_hashes.items()} == record[
            "prepared_bank_chain"
        ]
        checked.extend(finish(c) for c in cases)
    assert "torch" not in sys.modules
    destination = args.output.resolve()
    destination.relative_to(ROOT / "results")
    destination.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="complete",
        source_report=str(args.source),
        source_report_sha256=digest(args.source),
        auditor_sha256=digest(Path(__file__)),
        verified_executed_source_files=len(r["source_sha256"]),
        calls=checked,
        whole_weight_hashes_verified=6,
        output_words_checked=sum(c["output_words_checked"] for c in checked),
        integer_words_checked=sum(c["integer_words_checked"] for c in checked),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        limitations=[
            "Independent dense integer/source-query/output/work replay, not a second neural trajectory or hardware implementation.",
            "Shared bounded file reader and identity/hash helpers; source quantizers, selectors, sparse products and producer metrics are not imported.",
            "All extra receiving products are offline validation, never precision-selection work.",
        ],
    )
    save_report(destination / "report.json", result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "output_words_checked",
                    "integer_words_checked",
                    "maximum_rss_kib",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
