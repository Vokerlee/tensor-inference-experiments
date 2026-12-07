"""Frozen SANA C512 factor controls without Torch or full model construction.

Read one cached checkpoint tensor at a time, retaining compact hashes, work
counters and per-region error statistics. No output tensor copies are archived.
This is operator quality evidence, not final-network or target energy evidence.
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import resource
import struct
import sys
import time

import numpy as np

from array_evidence_audit import array_identity, digest, round_bf16
from common_k_precision import Source, direct_frontend, encode, receive
from experiment_evidence import local_checkpoint, save_report, source_provenance
from integer_partial_inventory import PartialInventory
from producer_affine_quant import containing_steps

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers"
REVISION = "aa76e7f4f4928f378716b6716a2130fba3caf5b1"
CASES = (
    ("local-zp8-local-w8-early", False, "zero-point8", False, False, "integer"),
    ("local-zp8-common-w8-early", False, "zero-point8", True, False, "integer"),
    ("common-zp8-common-w8-early", True, "zero-point8", True, False, "integer"),
    ("common-zp8-common-w8-deferred", True, "zero-point8", True, True, "integer"),
    ("common-sym8-common-w8-deferred", True, "symmetric8", True, True, "integer"),
    ("common-nested-s4-common-w8-deferred", True, "nested-s4", True, True, "integer"),
    (
        "local-zp8-local-w8-late-inverse",
        False,
        "zero-point8",
        False,
        True,
        "fully-scaled",
    ),
    (
        "local-zp8-common-w8-late-weight",
        False,
        "zero-point8",
        True,
        True,
        "source-scaled",
    ),
)


class CachedParameters:
    """Select F32 tensors by safetensors offsets; no model or payload copy."""

    def __init__(self, path):
        self.path = path
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if not 0 < length < 1024 * 1024:
                raise ValueError("unexpected checkpoint header size")
            self.header = json.loads(stream.read(length))
        self.offset = 8 + length

    def read_bf16(self, name, shape, expected_hash):
        if expected_hash is None:
            if name in self.header:
                raise ValueError(
                    "capture declares an absent parameter present in checkpoint"
                )
            return None
        metadata = self.header[name]
        first, last = metadata["data_offsets"]
        if (
            metadata["dtype"] != "F32"
            or metadata["shape"] != list(shape)
            or last - first != int(np.prod(shape)) * 4
            or first < 0
            or self.offset + last > self.path.stat().st_size
        ):
            raise ValueError("unexpected cached tensor layout")
        raw = np.memmap(
            self.path, mode="r", dtype="<f4", offset=self.offset + first, shape=shape
        )
        try:
            values = round_bf16(raw)
        finally:
            raw._mmap.close()
        if hashlib.sha256(values.tobytes()).hexdigest() != expected_hash:
            raise ValueError("BF16-rounded parameter differs from frozen capture")
        return values


def prepare_weights(weight, old_groups):
    """Preserve historical FP32 association and verify every old W8 bank."""
    g = np.array([[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]], np.float32)
    codes = [np.empty((16, 512, 512), np.int8) for _ in range(2)]
    steps = [np.empty((2, 16, 512), np.float32) for _ in range(2)]
    old_error = common_error = 0.0
    old_hashes = [hashlib.sha256(), hashlib.sha256()]
    for plane in range(16):
        values = np.matmul(np.matmul(g[plane // 4], weight), g[plane % 4])
        _, common_step = containing_steps(
            np.abs(values).max(-1).astype(np.float64), 127, False
        )
        common = np.rint(values / common_step[:, None]).astype(np.int32)
        codes[1][plane] = common.T
        steps[1][:, plane] = common_step
        common_error += float(
            np.square(common.astype(np.float64) * common_step[:, None] - values).sum()
        )
        for group in range(2):
            first = 256 * group
            local = values[:, first : first + 256]
            _, step = containing_steps(
                np.abs(local).max(-1).astype(np.float64), 127, False
            )
            q = np.rint(local / step[:, None]).astype(np.int32)
            assert np.abs(q).max() <= 127 and np.abs(common).max() <= 127
            codes[0][plane, first : first + 256] = q.T
            steps[0][group, plane] = step
            old_hashes[group].update(np.ascontiguousarray(q.T).tobytes())
            old_error += float(
                np.square(q.astype(np.float64) * step[:, None] - local).sum()
            )
    for group in range(2):
        assert (
            old_hashes[group].hexdigest() == old_groups[group]["weight_codes"]["sha256"]
        )
        assert array_identity(steps[0][group]) == old_groups[group]["weight_steps"]
    identities = [
        dict(codes=array_identity(q), steps=array_identity(s))
        for q, s in zip(codes, steps)
    ]
    return (
        codes,
        steps,
        dict(
            local_weight_sse=old_error,
            common_weight_sse=common_error,
            identities=identities,
            historical_hashes_verified=True,
        ),
    )


def group_sources(values, *, common, mode):
    if not common:
        return [
            encode(values[..., first : first + 256], mode=mode) for first in (0, 256)
        ]
    source = encode(values, mode=mode)
    return [
        Source(
            source.codes[..., first : first + 256],
            source.steps,
            source.centers,
            None if source.coarse is None else source.coarse[..., first // 256],
        )
        for first in (0, 256)
    ]


def metrics(output, reference):
    difference = output.astype(np.float64) - reference
    error = np.square(difference)
    energy = float(np.square(reference).sum())
    return dict(
        sum_squared_error=float(error.sum()),
        reference_squared_energy=energy,
        relative_l2=float(np.sqrt(error.sum() / energy)) if energy else None,
        maximum_absolute_error=float(np.abs(difference).max()),
        region_squared_errors=error.sum(axis=(1, 2, 3)).tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--matched", type=Path, required=True)
    parser.add_argument("--scope", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--operator-limit", type=int, default=12)
    parser.add_argument(
        "--inventory",
        action="store_true",
        help="Observe LOW integer widths without storing tensor copies",
    )
    parser.add_argument(
        "--compare-receiver",
        type=Path,
        help="Require identical prior receiver output hashes and work",
    )
    args = parser.parse_args()
    if not 1 <= args.operator_limit <= 12:
        parser.error("operator limit must be from one to twelve")
    if args.inventory and args.compare_receiver is None:
        parser.error("integer inventory requires --compare-receiver")
    provenance = source_provenance(
        ROOT,
        (
            "probe_common_k_precision.py",
            "common_k_precision.py",
            "producer_affine_quant.py",
            "winograd_column_scatter.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
            "integer_partial_inventory.py",
        ),
    )
    selected = set(json.loads(args.scope.read_text())["selected_layers"])
    source = json.loads(args.source.read_text())
    matched = json.loads(args.matched.read_text())
    assert source["status"] == matched["status"] == "complete"
    expected = {(op["capture"], op["layer"]): op for op in matched["operators"]}
    wanted = []
    for op in source["operators"]:
        control = next(case for case in op["cases"] if case["key"] == "a8w8")
        if op["layer"] in selected and len(control["groups"]) == 2:
            row = {
                key: op[key]
                for key in (
                    "capture",
                    "layer",
                    "source_arrays",
                    "source_arrays_sha256",
                    "weight_fp32_sha256",
                    "bias_fp32_sha256",
                )
            }
            proof = expected[op["capture"], op["layer"]]
            assert all(row[key] == proof[key] for key in row)
            row.update(
                groups=control["groups"],
                expected_output=proof["cases"][0]["output_identity"],
            )
            assert proof["cases"][0]["mode"] == "zero-point8"
            wanted.append(row)
    assert len(wanted) == 12
    del source, matched, expected
    gc.collect()
    replay = {}
    if args.compare_receiver is not None:
        prior = json.loads(args.compare_receiver.read_text())
        assert prior["status"] == "complete" and prior["full_12_operator_coverage"]
        replay = {(op["capture"], op["layer"]): op for op in prior["operators"]}
    parameters = CachedParameters(
        local_checkpoint(REPOSITORY, REVISION, args.checkpoint)
        / "vae/diffusion_pytorch_model.safetensors"
    )
    destination = args.output.resolve()
    destination.relative_to(ROOT / "results")
    destination.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        inputs={
            str(path.resolve().relative_to(ROOT)): digest(path)
            for path in (args.source, args.matched, args.scope)
        },
        checkpoint=dict(
            repository=REPOSITORY,
            revision=REVISION,
            file_bytes=parameters.path.stat().st_size,
            whole_file_hash_recomputed=False,
        ),
        operators=[],
        limitations=[
            "Frozen two development captures, six C512/O512 sites; not full-network image quality or independent new inputs.",
            "Common scales/K accumulation are standard controls, not a novelty claim. No energy or NPU timing measured.",
            "Receiver materializes all planes as an offline oracle; it does not prove a two-MiB physical schedule or port feasibility.",
            "Nested source evaluates both direct FP32 division grids. No shared reciprocal/carrier, free encoder, or lazy trial assumed.",
            "Reference BLAS checks do not select runtime precision. Physical products are explicitly split into K256/N128 panels.",
            "Full-K SUMW is INT32; observer barriers, source retention, metadata, sparse row reads, output traffic and weight preparation remain costs.",
        ]
    )
    save_report(destination / "report.json", report)
    if args.compare_receiver is not None:
        report["receiver_control"] = dict(
            path=str(args.compare_receiver.resolve().relative_to(ROOT)),
            sha256=digest(args.compare_receiver),
        )
    report["low_inventory_enabled"] = args.inventory
    started = time.monotonic()
    for old in wanted[: args.operator_limit]:
        input_path = ROOT / old["source_arrays"]
        assert digest(input_path) == old["source_arrays_sha256"]
        with np.load(input_path, allow_pickle=False) as arrays:
            patches, reference = arrays["patches"], arrays["reference_fp64"]
        assert patches.shape == (16, 512, 6, 6) and reference.shape == (16, 512, 4, 4)
        weight = parameters.read_bf16(
            "decoder." + old["layer"] + ".weight",
            (512, 512, 3, 3),
            old["weight_fp32_sha256"],
        )
        bias = parameters.read_bf16(
            "decoder." + old["layer"] + ".bias", (512,), old["bias_fp32_sha256"]
        )
        codes, steps, preparation = prepare_weights(weight, old["groups"])
        del weight
        values = direct_frontend(patches)
        del patches
        cases = []
        baseline = early_common = None
        for name, common, mode, common_weight, deferred, reduction in CASES:
            sources = group_sources(values, common=common, mode=mode)
            inventory = PartialInventory() if args.inventory else None
            output, work = receive(
                sources,
                codes[common_weight],
                steps[common_weight],
                deferred=deferred,
                bias=bias,
                reduction=reduction,
                observe_low=None if inventory is None else inventory.observe_numpy,
            )
            identity = array_identity(output)
            if baseline is None:
                assert (
                    identity == old["expected_output"]
                ), "current early-inverse baseline failed bitwise replay"
                baseline = output.copy()
            if name == "common-zp8-common-w8-early":
                early_common = output.copy()
            work.update(
                source_range_values=values.size,
                source_division_values=values.size * (2 if mode == "nested-s4" else 1),
                range_rows=sum(s.steps.size for s in sources) // (2 if common else 1),
                selected_fine_rows=sum(
                    int((~s.coarse).sum()) for s in sources if s.coarse is not None
                ),
            )
            row = dict(
                case=name,
                output_identity=identity,
                metrics=metrics(output, reference),
                work=work,
                source=[
                    dict(
                        codes=array_identity(s.codes),
                        steps=array_identity(s.steps),
                        centers=(
                            None if s.centers is None else array_identity(s.centers)
                        ),
                        coarse=None if s.coarse is None else array_identity(s.coarse),
                    )
                    for s in sources
                ],
                changed_words_from_local_control=int(
                    np.count_nonzero(output.view(np.uint32) != baseline.view(np.uint32))
                ),
            )
            if name == "common-zp8-common-w8-deferred":
                row["changed_words_from_same_codes_early_inverse"] = int(
                    np.count_nonzero(
                        output.view(np.uint32) != early_common.view(np.uint32)
                    )
                )
                row["squared_change_from_same_codes_early_inverse"] = float(
                    np.square(output.astype(np.float64) - early_common).sum()
                )
            if inventory is not None:
                row["low_integer_inventory"] = inventory.summary()
                assert (
                    row["low_integer_inventory"]["raw_frame_vectors"]
                    == work["low_array_vectors"]
                )
            if replay:
                control = replay[old["capture"], old["layer"]]
                assert all(
                    old[key] == control[key]
                    for key in (
                        "source_arrays_sha256",
                        "weight_fp32_sha256",
                        "bias_fp32_sha256",
                    )
                )
                prior_case = next(c for c in control["cases"] if c["case"] == name)
                assert identity == prior_case["output_identity"]
                assert work == prior_case["work"]
                assert row["metrics"] == prior_case["metrics"]
                row["prior_receiver_bits_work_and_metrics_verified"] = True
            cases.append(row)
        item = {
            key: value
            for key, value in old.items()
            if key not in ("groups", "expected_output")
        }
        item.update(
            weight_preparation=preparation, baseline_bitwise_verified=True, cases=cases
        )
        report["operators"].append(item)
        save_report(destination / "report.json", report)
        print(
            json.dumps(
                dict(
                    capture=old["capture"],
                    layer=old["layer"],
                    sse={
                        case["case"]: case["metrics"]["sum_squared_error"]
                        for case in cases
                    },
                )
            ),
            flush=True,
        )
        del values, sources, output, baseline, early_common, codes, steps, reference
        gc.collect()
    assert "torch" not in sys.modules
    report.update(
        status="complete",
        operator_limit=args.operator_limit,
        full_12_operator_coverage=args.operator_limit == 12,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        elapsed_seconds=time.monotonic() - started,
    )
    save_report(destination / "report.json", report)


if __name__ == "__main__":
    main()
