"""Run pinned SANA-Sprint trajectories with ragged affine last-FFN projections.

The native two-step trajectory and all56 frozen operand samples must reproduce
historical bytes before any interventions. Full denoising is executed; only
last-FFN projections change. No VAE decoding, image-quality or hardware-speed
claim follows from latent differences. All runtime variants are fixed controls.
"""

import argparse
from contextlib import contextmanager, nullcontext
from functools import partial
import json
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import local_checkpoint, save_report, source_provenance
from modern_models import SANA
from probe_bounded_ltx_refinement import metrics
from probe_sana_ragged_mean import MODES, SOURCES as RECEIVER_SOURCES
from ragged_affine_projection import prepare_weights, project
from sana_component_pipeline import generate, load_pipeline
from sana_projection_capture import PINNED_FILES
from sparse_high_receiver import Receiver

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "sana_component_pipeline.py",
            "sana_projection_capture.py",
            "modern_models.py",
            "sparse_high_receiver.py",
            *RECEIVER_SOURCES,
        )
    )
)


def host(value):
    return value.detach().float().cpu().numpy()


@contextmanager
def native_sample_gate(blocks, capture, parent, records):
    handles = []

    def hook(number):
        def check(layer, args, result):
            previous = parent["calls"][len(records)]
            assert previous["block"] == number
            path = capture / previous["arrays"]
            assert digest(path) == previous["arrays_sha256"]
            with np.load(path, allow_pickle=False) as data:
                indices = torch.from_numpy(data["indices"]).to(args[0].device)
                matrix = args[0].permute(0, 2, 3, 1).reshape(-1, args[0].shape[1])
                output = result.permute(0, 2, 3, 1).reshape(-1, result.shape[1])
                source = host(matrix[indices])
                native = host(output[indices])
                assert np.array_equal(
                    source.view(np.uint32), data["source_rows"].view(np.uint32)
                )
                assert np.array_equal(
                    native.view(np.uint32),
                    data["native_projection_rows"].view(np.uint32),
                )
            records.append(
                dict(
                    block=number,
                    source=array_identity(source),
                    native=array_identity(native),
                )
            )

        return check

    try:
        for number, block in enumerate(blocks):
            handles.append(block.ff.conv_point.register_forward_hook(hook(number)))
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def replacement_projections(
    blocks,
    weights,
    mode,
    records,
    *,
    sparse_limit=None,
    fuse_integer_center=False,
    receiver_factory=None,
):
    originals = []
    bits, arithmetic, mean = MODES[mode]

    def replacement(number):
        def forward(value):
            assert value.shape == (1, 2880, 32, 32)
            matrix = value.permute(0, 2, 3, 1).reshape(-1, 2880)
            receiver = None
            if receiver_factory is not None:
                receiver = receiver_factory()
            elif sparse_limit is not None:
                receiver = Receiver(
                    limit=sparse_limit, fuse_integer_center=fuse_integer_center
                )
            output, work = project(
                matrix,
                weights[number],
                bits=bits,
                arithmetic=arithmetic,
                mean=mean,
                receiver=receiver,
            )
            output = output.to(value.dtype)
            records.append(
                dict(
                    block=number,
                    source=array_identity(host(matrix)),
                    output=array_identity(host(output)),
                    **work,
                )
            )
            return output.reshape(1, 32, 32, 1152).permute(0, 3, 1, 2).contiguous()

        return forward

    try:
        for number, block in enumerate(blocks):
            layer = block.ff.conv_point
            assert layer.bias is None and layer.kernel_size == (1, 1)
            originals.append((layer, layer.forward))
            layer.forward = replacement(number)
        yield
    finally:
        for layer, forward in originals:
            layer.forward = forward


@torch.inference_mode()
def trajectory(pipe, prompt, mask, settings):
    predictions, steps = [], []

    def prediction(layer, args, kwargs, output):
        predictions.append(host(output[0]))

    def step(pipeline, number, timestep, state):
        steps.append(host(state["latents"]))
        return state

    handle = pipe.transformer.register_forward_hook(prediction, with_kwargs=True)
    try:
        final = host(generate(pipe, prompt, mask, settings, callback=step))
    finally:
        handle.remove()
    assert len(predictions) == len(steps) == 2
    return final, predictions, steps


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", nargs="*", choices=tuple(MODES), default=list(MODES))
    parser.add_argument("--sparse-limit", type=int, choices=(0, 1, 2, 4, 8, 16, 32, 64))
    parser.add_argument("--byte-window-family", choices=("binary", "middle", "header"))
    parser.add_argument("--packet-accounting", action="store_true")
    parser.add_argument("--packet-full-sweep", action="store_true")
    parser.add_argument("--dense-evidence", type=Path)
    parser.add_argument("--fuse-integer-center", action="store_true")
    args = parser.parse_args()
    if args.packet_full_sweep and not args.packet_accounting:
        parser.error("full packet threshold/layout capture requires packet accounting")
    if args.packet_accounting and (
        args.byte_window_family != "header" or args.sparse_limit != 8
    ):
        parser.error("decoded packet accounting uses the explicit header8 receiver")
    if args.byte_window_family is not None and (
        args.sparse_limit is None or args.fuse_integer_center
    ):
        parser.error(
            "byte windows require their own sparse limit and integrated center restoration"
        )
    if args.byte_window_family is None and args.sparse_limit not in (None, 0, 1, 2, 4):
        parser.error("extended thresholds require an explicit byte-window receiver")
    if args.fuse_integer_center and args.sparse_limit is None:
        parser.error("integer center fusion requires a sparse receiver")
    if args.sparse_limit is not None and (
        args.dense_evidence is None or any(MODES[m][0] != 9 for m in args.modes)
    ):
        parser.error(
            "sparse execution requires affine9 modes and a complete dense evidence report"
        )
    dense = json.loads(args.dense_evidence.read_text()) if args.dense_evidence else None
    if dense is not None:
        assert (
            dense["status"] == "complete" and dense["native_matches_historical_bytes"]
        )
    receiver_factory = None
    sources = SOURCES
    if args.byte_window_family is not None:
        from byte_window_receiver import Receiver as WindowReceiver

        receiver_factory = partial(
            WindowReceiver, limit=args.sparse_limit, family=args.byte_window_family
        )
        sources = (*SOURCES, "byte_window_receiver.py", "byte_window_selection.py")
    if args.packet_accounting:
        from packet_byte_receiver import Receiver as PacketReceiver

        receiver_factory = PacketReceiver
        sources = (
            *sources,
            "packet_byte_receiver.py",
            "byte_window_packet.py",
            "byte_window_packet_evidence.py",
            "integer_bitstream.py",
        )
    if args.packet_full_sweep:
        sources = (*sources, "packet_layout_capture.py")
    provenance = source_provenance(ROOT, sources)
    parent = json.loads((args.capture / "report.json").read_text())
    assert (
        parent["status"] == "complete"
        and parent["read_only_capture_matches_native_bytes"]
    )
    assert len(parent["calls"]) == 56 and len(parent["weights"]) == 28
    assert digest(args.capture / "latent.npz") == parent["latent_arrays_sha256"]
    with np.load(args.capture / "latent.npz", allow_pickle=False) as data:
        historical = data["latent"]
    checkpoint = local_checkpoint(*SANA)
    hashes = {
        name: digest(checkpoint / name)
        for name in PINNED_FILES
        if not name.startswith("vae/")
    }
    assert hashes == {
        name: value
        for name, value in PINNED_FILES.items()
        if not name.startswith("vae/")
    }
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.5)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    report = dict(
        status="running",
        **provenance,
        repository=SANA[0],
        revision=SANA[1],
        parent_report_sha256=digest(args.capture / "report.json"),
        settings=parent["settings"],
        checkpoint_files_sha256=hashes,
        modes=args.modes,
        sparse_limit=args.sparse_limit,
        dense_evidence_sha256=digest(args.dense_evidence)
        if args.dense_evidence
        else None,
        native_sample_gates=[],
        variants=[],
        limitations=[
            "One prompt/seed/two denoising steps; no final decoded-image quality.",
            "Only last-FFN projections change; not a whole-model energy optimization.",
            "Fixed global bit controls, no fitted per-layer or per-network activation parameters.",
            "CPU/CUDA reference costs do not predict target-chip latency or energy.",
        ],
    )
    if args.fuse_integer_center:
        report["integer_center_fusion_requested"] = True
    if args.byte_window_family is not None:
        report["byte_window_family"] = args.byte_window_family
    if args.packet_accounting:
        report["packet_accounting"] = True

    def save():
        save_report(args.output / "report.json", report)

    save()
    try:
        pipe, prompt, mask, loading = load_pipeline(checkpoint, parent["settings"])
        report["component_loading"] = loading
        assert (
            loading["installed_transformer_sha256"]
            == parent["installed_transformer_sha256"]
        )
        blocks = pipe.transformer.transformer_blocks
        with native_sample_gate(
            blocks, args.capture, parent, report["native_sample_gates"]
        ):
            native, native_predictions, native_steps = trajectory(
                pipe, prompt, mask, parent["settings"]
            )
        assert len(report["native_sample_gates"]) == 56
        assert np.array_equal(native.view(np.uint32), historical.view(np.uint32))
        repeat, repeat_predictions, repeat_steps = trajectory(
            pipe, prompt, mask, parent["settings"]
        )
        assert all(
            np.array_equal(a.view(np.uint32), b.view(np.uint32))
            for a, b in zip(
                [native, *native_predictions, *native_steps],
                [repeat, *repeat_predictions, *repeat_steps],
                strict=True,
            )
        )
        report.update(
            native_matches_historical_bytes=True,
            native_repeat_matches_bytes=True,
            native_final_identity=array_identity(native),
            native_prediction_identities=[
                array_identity(x) for x in native_predictions
            ],
            native_step_identities=[array_identity(x) for x in native_steps],
        )
        save()
        print("SANA_NATIVE_GATE", len(report["native_sample_gates"]), flush=True)
        weights = []
        for number, block in enumerate(blocks):
            original = host(block.ff.conv_point.weight[:, :, 0, 0])
            previous = parent["weights"][number]
            assert (
                previous["block"] == number
                and array_identity(original) == previous["weight_identity"]
            )
            weights.append(prepare_weights(original))
        for mode in args.modes:
            records = []
            layouts = None
            capture_context = nullcontext(receiver_factory)
            if args.packet_full_sweep:
                from packet_layout_capture import capture

                layouts = args.output / f"{mode}-packet-layouts.jsonl.gz"
                capture_context = capture(layouts)
            with (
                capture_context as factory,
                replacement_projections(
                    blocks,
                    weights,
                    mode,
                    records,
                    sparse_limit=args.sparse_limit,
                    fuse_integer_center=args.fuse_integer_center,
                    receiver_factory=factory,
                ),
            ):
                final, predictions, steps = trajectory(
                    pipe, prompt, mask, parent["settings"]
                )
            assert len(records) == 56
            report["variants"].append(
                dict(
                    mode=mode,
                    calls=records,
                    final_identity=array_identity(final),
                    final_vs_native=metrics(final, native),
                    predictions_vs_native=[
                        metrics(a, b)
                        for a, b in zip(predictions, native_predictions, strict=True)
                    ],
                    steps_vs_native=[
                        metrics(a, b) for a, b in zip(steps, native_steps, strict=True)
                    ],
                )
            )
            if layouts is not None:
                report["variants"][-1].update(
                    packet_layouts=layouts.name, packet_layouts_sha256=digest(layouts)
                )
            if dense is not None:
                previous = next(v for v in dense["variants"] if v["mode"] == mode)
                current = report["variants"][-1]
                for field in (
                    "final_identity",
                    "final_vs_native",
                    "predictions_vs_native",
                    "steps_vs_native",
                ):
                    assert current[field] == previous[field]
                for actual, old in zip(records, previous["calls"], strict=True):
                    for field in (
                        "block",
                        "source",
                        "output",
                        "source_grid_sha256",
                        "weight_grid_sha256",
                        "offset_metadata_sha256",
                    ):
                        assert actual[field] == old[field]
                current["dense_trajectory_all_identities_and_metrics_exact"] = True
            save()
            print(
                "SANA_TRAJECTORY",
                mode,
                report["variants"][-1]["final_vs_native"]["relative_l2"],
                flush=True,
            )
        report.update(
            status="complete",
            host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        save()
    except Exception as error:
        report.update(
            status="failed", failure=dict(type=type(error).__name__, message=str(error))
        )
        save()
        raise


if __name__ == "__main__":
    main()
