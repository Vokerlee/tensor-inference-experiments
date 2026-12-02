#!/usr/bin/env python3
"""Change actual Wan decoder convolutions and preserve complete video outputs."""

import argparse
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download
import numpy as np
import torch

from activation_pilot import ENGINE, ROOT, digest, revision, write_json
from causal_video_samples import padded_source
from sana_decoder_feedback import metrics
from temporal_convolution import convolution, prepare
from winograd_streaming import use_product_backend
from continuation_grid import use_source_encoder_backend, use_source_receiver_backend
from wan_encoded_history import changed_residuals
from affine_temporal_execution import validate_costs as validate_affine_costs
from prepared_tensor_state import describe as prepared_tensor_state


def encoded_history_context(model, prepared, record, capture, args, bits):
    if args.source_history == 'raw':
        return nullcontext()
    maximum = {}
    for call in capture['calls']:
        if call['temporal_candidate']:
            name = call['layer']
            maximum[name] = max(maximum.get(name, 0), call['input_shape'][2])
    options = dict(bits=bits, tile_batch=args.tile_batch, force_direct=args.force_direct,
                   zero_aware=args.zero_aware, adaptive_minimum_bits=args.headroom_minimum,
                   singleton_bits=args.singleton_bits, headroom_policy=args.headroom_policy,
                   source_codec=args.source_codec, source_header_format=args.source_header_format,
                   source_placement=args.source_placement, producer_pixel_batch=args.producer_pixel_batch,
                   producer_maximum_group=args.producer_maximum_group,
                   five_setup_budget_vectors=args.five_setup_budget_vectors,
                   affine_setup_budget_vectors=args.affine_setup_budget_vectors,
                   affine_vector_update_cost=args.affine_vector_update_cost,
                affine_epilogue=args.affine_epilogue)
    return changed_residuals(model, prepared, maximum, record, convolution_options=options, retained_bits=args.cache_bits, packed_receiver=args.packed_cache_receiver, plain_int8=args.cache_plain_int8)


@contextmanager
def changed(layers, prepared, record, *, bits, tile_batch, force_direct, zero_aware, minimum_bits,
            singleton_bits, headroom_policy, common_scale_spread=None,
            common_scale_boundary="containing", source_codec="bf16", source_header_format="bf16",
            source_placement="window", producer_pixel_batch=4096, share_source_ranges=False,
            producer_maximum_group=32, header_source_spread=None, five_setup_budget_vectors=0,
            affine_setup_budget_vectors=0, affine_vector_update_cost=0., affine_epilogue="fp32"):
    original = {name: layer.forward for name, layer in layers.items()}

    def replacement(name, layer):
        def forward(values, cache_x=None):
            source = padded_source(values, cache_x, layer._padding)
            output, stats = convolution(source, prepared[name], layer.bias, bits=bits,
                                        tile_batch=tile_batch, force_direct=force_direct, zero_aware=zero_aware,
                                        adaptive_minimum_bits=minimum_bits, singleton_bits=singleton_bits,
                                        headroom_policy=headroom_policy,
                                        common_scale_spread=common_scale_spread,
                                        common_scale_boundary=common_scale_boundary, source_codec=source_codec,
                                        source_header_format=source_header_format,
                                        source_placement=source_placement, producer_pixel_batch=producer_pixel_batch,
                                        share_source_ranges=share_source_ranges,
                                        producer_maximum_group=producer_maximum_group,
                                        header_source_spread=header_source_spread,
                                        five_setup_budget_vectors=five_setup_budget_vectors,
                                        affine_setup_budget_vectors=affine_setup_budget_vectors,
                                        affine_vector_update_cost=affine_vector_update_cost, affine_epilogue=affine_epilogue)
            record["calls"].append({"layer": name, "input_shape": list(values.shape),
                                    "cache_shape": list(cache_x.shape) if cache_x is not None else None,
                                    "output_shape": list(output.shape), **stats})
            if len(record["calls"]) % 10 == 0:
                print(record["case"], len(record["calls"]), "convolutions", flush=True)
            return output
        return forward

    try:
        for name, layer in layers.items():
            layer.forward = replacement(name, layer)
        yield
    finally:
        for name, layer in layers.items():
            layer.forward = original[name]


def images(raw):
    values = torch.from_numpy(raw).bfloat16()
    return (values * .5 + .5).clamp(0, 1).float().numpy().transpose(0, 2, 3, 4, 1)


@torch.inference_mode()
def main():
    from diffusers import AutoencoderKLWan

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--bits", type=int, action="append", choices=(6, 7, 8))
    parser.add_argument("--weight-bits", type=int, choices=(6, 7, 8), default=7)
    parser.add_argument("--product-backend", choices=("torch", "engine"), default="torch")
    parser.add_argument("--product-library", "--engine-library", type=Path,
                        help="explicit own-engine Torch C++ adapter when selecting the engine backend")
    parser.add_argument("--source-encoder-backend", choices=("torch", "engine"), default="torch")
    parser.add_argument("--source-receiver-backend", choices=("torch", "engine"), default="torch")
    parser.add_argument("--temporal-algorithm", choices=("full-f2", "two-tap", "hybrid", "affine"), default="full-f2",
                        help="two-tap preserves fixed precision; hybrid improves only the headroom selector's fallback")
    parser.add_argument("--tile-batch", type=int, default=2048)
    parser.add_argument("--force-direct", action="store_true")
    parser.add_argument("--five-setup-budget-vectors", type=int, default=0,
                        help="require aggregate saved vectors above this ISA cost hint before loading an extra sum plane")
    parser.add_argument("--affine-epilogue", choices=("fp32", "int32"), default="fp32",
                        help="correction and inverse arithmetic; INT32 conversion work is recorded")
    parser.add_argument("--affine-setup-budget-vectors", type=int, default=0,
                        help="affine admission cost hint in abstract saved-vector equivalents")
    parser.add_argument("--affine-vector-update-cost", type=float, default=0.,
                        help="abstract vector-equivalent correction cost; not measured chip energy")
    parser.add_argument("--zero-aware", action="store_true")
    parser.add_argument("--headroom-minimum", type=int, choices=(6, 7, 8),
                        help="retain INT8 direct fallback; lower precision only for cheaper legal transforms")
    parser.add_argument("--singleton-bits", type=int, choices=(6, 7, 8),
                        help="shape-only control: separate precision for unpaired native outputs")
    parser.add_argument("--headroom-policy", choices=("dynamic", "weights-only"), default="dynamic",
                        help="weights-only is a prepared-static precision comparator")
    parser.add_argument("--common-scale-spread", type=int, choices=(0, 1, 2),
                        help="recode stored INT8 sources using header-certified shared headroom")
    parser.add_argument("--common-scale-boundary", choices=("containing", "nearest"), default="containing",
                        help="nearest resolves the outer half-step to the legal INT7 endpoint")
    parser.add_argument("--header-source-spread", type=int, choices=(0, 1, 2),
                        help="choose a certified shared source grid directly from producer range headers")
    parser.add_argument("--source-codec", choices=("bf16", "cells8", "continuation9"), default="bf16",
                        help="continuation9 regenerates raw-RNE candidates from packed source cells")
    parser.add_argument("--source-header-format", choices=("bf16", "class12"),
                        help="class12 preserves containing POT scales with integer-only receiver headers")
    parser.add_argument("--source-placement", choices=("window", "producer"), default="window")
    parser.add_argument('--source-history', choices=('raw', 'encoded-frames'), default='raw',
                        help='retain independently owned encoded residual-block history instead of BF16 cache slots')
    parser.add_argument('--cache-bits', type=int, choices=range(2, 9), default=8,
                        help='retained history only:2..7 packed lossy codes;8 preserves the source9 baseline')
    parser.add_argument('--cache-plain-int8', action='store_true',
                        help='ordinary lossy INT8-cache control, without original-source continuation bits')
    parser.add_argument('--packed-cache-receiver', action='store_true',
                        help='read packed history natively without temporary source9 expansion')
    parser.add_argument("--k-order", choices=("channel-major", "tap-major"),
                        help="producer mode defaults to complete tap-major channel cells")
    parser.add_argument("--producer-pixel-batch", type=int, default=4096)
    parser.add_argument("--producer-maximum-group", type=int, choices=(16, 32, 64, 128, 256), default=32)
    parser.add_argument("--share-source-ranges", action="store_true",
                        help="strong BF16 baseline: observe each source K maximum once for all candidate widths")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.product_library is not None and "engine" not in (args.product_backend, args.source_encoder_backend, args.source_receiver_backend):
        parser.error("--engine-library requires a native product, source encoder or receiver")
    if "engine" in (args.source_encoder_backend, args.source_receiver_backend) and (args.source_codec != "continuation9" or args.source_placement != "producer"):
        parser.error("native source encoding/receiving requires producer placement and continuation9")
    if args.source_receiver_backend == "engine" and args.header_source_spread is not None:
        parser.error("header-selected mixed receiving grids require the Torch receiver")
    args.k_order = args.k_order or ("tap-major" if args.source_placement == "producer" else "channel-major")
    args.source_header_format = args.source_header_format or ("class12" if args.source_placement == "producer" else "bf16")
    if args.cache_plain_int8 and (args.source_history != 'encoded-frames' or args.cache_bits != 8):
        parser.error('ordinary INT8 cache requires encoded history and --cache-bits 8')
    if args.packed_cache_receiver and (args.source_history != 'encoded-frames' or (args.cache_bits == 8 and not args.cache_plain_int8)):
        parser.error('native packed cache receiving requires a lossy integer retained cache')
    if args.cache_bits != 8 and args.source_history != 'encoded-frames':
        parser.error('packed cache precision requires --source-history encoded-frames')
    if args.source_history == 'encoded-frames' and (
            (args.product_backend, args.source_encoder_backend, args.source_receiver_backend) != ('engine',) * 3
            or args.source_codec != 'continuation9' or args.source_placement != 'producer'
            or args.k_order != 'tap-major' or args.source_header_format != 'class12'
            or args.producer_maximum_group != 128
            or (args.weight_bits != 7 and not (args.temporal_algorithm == "affine" and args.weight_bits == 8))
            or args.temporal_algorithm not in ('two-tap', 'hybrid', 'affine') or set(args.bits or [8]) != {8}):
        parser.error('encoded history requires native products/encoder/receiver, producer9/class12/G128, tap-major A8/W7 (or affine W8) and five/hybrid/affine')
    try:
        validate_affine_costs(args.affine_setup_budget_vectors, args.affine_vector_update_cost)
    except ValueError as error:
        parser.error(str(error))
    if args.temporal_algorithm != "affine" and (args.affine_setup_budget_vectors or args.affine_vector_update_cost or args.affine_epilogue != "fp32"):
        parser.error("affine cost hints require --temporal-algorithm affine")
    if args.tile_batch < 1:
        parser.error("positive tile batch required")
    if args.five_setup_budget_vectors < 0 or (args.five_setup_budget_vectors and args.temporal_algorithm != "two-tap"):
        parser.error("a nonnegative setup budget is supported only with --temporal-algorithm two-tap")
    if args.producer_pixel_batch < 2 or args.producer_pixel_batch % 2:
        parser.error("positive even producer pixel batch required")
    if args.share_source_ranges and args.source_codec != "bf16":
        parser.error("--share-source-ranges is a BF16 baseline control")
    if args.source_placement == "producer" and (args.source_codec == "bf16" or args.k_order != "tap-major"
                                                or args.source_header_format != "class12"):
        parser.error("producer mode requires encoded source, tap-major order and class12 headers")
    if args.source_header_format == "class12" and args.source_codec == "bf16":
        parser.error("packed source headers require --source-codec cells8 or continuation9")
    if args.common_scale_spread is None and args.common_scale_boundary != "containing":
        parser.error("a common-scale boundary requires --common-scale-spread")
    if args.temporal_algorithm == "hybrid" and (args.headroom_minimum is None
            or args.headroom_policy != "dynamic" or args.header_source_spread is not None
            or args.common_scale_spread is not None):
        parser.error("hybrid mode requires --headroom-minimum and the unchanged dynamic selector")
    if args.temporal_algorithm == "affine":
        if (args.header_source_spread is not None or args.common_scale_spread is not None
                or args.headroom_minimum is not None or args.singleton_bits is not None
                or args.headroom_policy != "dynamic" or args.weight_bits not in (7, 8)
                or set(args.bits or [8]) != {8}):
            parser.error("affine mode preserves fixed A8 with W7/W8 and no other precision overrides")
        args.bits, args.zero_aware = [8], True
    elif args.temporal_algorithm == "two-tap":
        if (args.header_source_spread is not None or args.common_scale_spread is not None
                or args.headroom_minimum is not None or args.singleton_bits is not None
                or args.headroom_policy != "dynamic"):
            parser.error("two-tap mode uses fixed source precision without other selection policies")
        args.bits, args.zero_aware = args.bits or [8], True
    elif args.header_source_spread is not None:
        if (args.source_placement != "producer" or args.bits or args.singleton_bits is not None
                or args.headroom_minimum is not None or args.common_scale_spread is not None
                or args.headroom_policy != "dynamic"):
            parser.error("header-source selection requires producer mode without other precision overrides")
        args.bits, args.zero_aware = [8], True
    elif args.common_scale_spread is not None:
        if args.bits or args.singleton_bits is not None or args.headroom_minimum is not None or args.headroom_policy != "dynamic":
            parser.error("common-scale control uses an INT8 baseline without other precision overrides")
        args.bits, args.zero_aware = [8], True
    elif args.headroom_minimum is not None:
        if args.bits or args.singleton_bits is not None:
            parser.error("headroom selection uses an INT8 baseline, without fixed precision overrides")
        args.bits, args.zero_aware = [8], True
    elif args.headroom_policy != "dynamic":
        parser.error("a prepared-weights comparator requires --headroom-minimum")
    capture_path = args.capture / "report.json"
    capture = json.loads(capture_path.read_text())
    if capture["status"] != "complete" or digest(args.capture / "baseline.npz") != capture["baseline"]["sha256"]:
        raise ValueError("complete unchanged native capture required")
    with np.load(args.capture / "baseline.npz", allow_pickle=False) as data:
        latent = torch.from_numpy(data["latent"].copy()).to("cuda", torch.bfloat16)
        reference = data["raw"].copy()
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    checkpoint = capture["checkpoint"]
    directory = Path(snapshot_download(checkpoint["repository"], revision=checkpoint["revision"],
                                       allow_patterns=["vae/*"], local_files_only=True))
    model = AutoencoderKLWan.from_pretrained(directory, subfolder="vae", torch_dtype=torch.bfloat16)
    model.eval().requires_grad_(False).to("cuda")
    if any(digest(directory / name) != expected for name, expected in checkpoint["files_sha256"].items()):
        raise ValueError("checkpoint files differ from native capture")
    layers = {name: layer for name, layer in model.decoder.named_modules()
              if isinstance(layer, torch.nn.Conv3d) and layer.kernel_size == (3, 3, 3)
              and layer.stride == layer.dilation == (1, 1, 1) and layer.groups == 1}
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": 1, "kind": ("wan-affine-encoded-history-decoder" if args.temporal_algorithm == "affine" and args.source_history == "encoded-frames"
                                else "wan-affine-product-decoder" if args.temporal_algorithm == "affine"
                                else "wan-encoded-history-decoder" if args.source_history == 'encoded-frames'
                                else "wan-hybrid-product-decoder" if args.temporal_algorithm == "hybrid"
                                else "wan-five-product-decoder" if args.temporal_algorithm == "two-tap"
                                else "wan-producer-header-selected-decoder" if args.header_source_spread is not None
                                else "wan-header-common-scale-decoder" if args.common_scale_spread is not None
                                else "wan-runtime-headroom-decoder" if args.headroom_minimum is not None
                                else "wan-causal-mixed-precision-decoder" if args.singleton_bits is not None
                                else "wan-temporal-integer-decoder"), "status": "running",
        "experiments": revision(ROOT), "engine": revision(ENGINE), "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(), "checkpoint": checkpoint,
        "capture_sha256": digest(capture_path), "baseline_sha256": capture["baseline"]["sha256"],
        "settings": {"activation_bits": args.bits or [6, 7, 8], "weight_bits": args.weight_bits,
                     "temporal_algorithm": args.temporal_algorithm,
                     "product_backend": args.product_backend,
                     "source_encoder_backend": args.source_encoder_backend,
                     "source_receiver_backend": args.source_receiver_backend,
                     "five_setup_budget_vectors": args.five_setup_budget_vectors,
                     "affine_setup_budget_vectors": args.affine_setup_budget_vectors,
                     "affine_vector_update_cost": args.affine_vector_update_cost,
                     "affine_epilogue": args.affine_epilogue,
                     "tile_batch": args.tile_batch, "force_direct": args.force_direct,
                     "zero_aware": args.zero_aware,
                     "headroom_minimum": args.headroom_minimum,
                     "headroom_policy": args.headroom_policy,
                     "singleton_bits": args.singleton_bits,
                     "common_scale_spread": args.common_scale_spread,
                     "common_scale_boundary": args.common_scale_boundary,
                     "header_source_spread": args.header_source_spread,
                     "source_codec": args.source_codec,
                     "source_header_format": args.source_header_format,
                     "source_placement": args.source_placement, "source_history": args.source_history,
                     "cache_bits": args.cache_bits, "cache_plain_int8": args.cache_plain_int8, "packed_cache_receiver": args.packed_cache_receiver, "k_order": args.k_order,
                     "producer_pixel_batch": args.producer_pixel_batch,
                     "producer_maximum_group": args.producer_maximum_group,
                     "share_source_ranges": args.share_source_ranges,
                     "K": 256, "N": 128}, "eligible_layers": list(layers),
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in (
            "wan_temporal_decoder.py", "temporal_convolution.py", "causal_video_samples.py",
            "temporal_source_screen.py", "exact_temporal_winograd.py", "probe_temporal_weight_guard.py",
            "winograd_input_encoding.py", "winograd_streaming.py", "activation_pilot.py",
            "sana_decoder_feedback.py", "zero_aware_temporal.py", "headroom_temporal.py",
            "common_scale_source.py", "producer_grid_winograd.py", "continuation_codec.py",
            "header_temporal_source.py",
            "two_tap_temporal.py",
            "hybrid_temporal.py", "affine_temporal.py", "affine_temporal_execution.py",
            "prepared_tensor_state.py",
            "range_class_headers.py", "continuation_grid.py", "temporal_source_encoding.py",
            "encoded_frame_history.py", "wan_encoded_history.py", "packed_causal_frame.py")},
        "cases": [], "limitations": [
            "Historical/default products use torch.bmm; own-engine GEMM is enabled only by explicit product-backend selection",
            "All selected decoder 3x3x3 convolutions change, including singleton native chunks",
            "Per-frame spatial-window/K scaling is not a globally encoded shared producer format",
            "Guarded lowering is exact relative to its matched encoded direct products, not native BF16",
            "Zero-aware reference compacts active rows only when explicitly selected; hardware queue costs remain separate",
            "INT6/7 codes occupy INT8 containers; K512 is not assumed",
            "Prepared direct and transformed weight copies increase payload and residency needs",
            "Full video fidelity on one resized clip is not generative task quality or energy",
            "Integer input transforms and FP32 inverse/dequantization are numerical references, not a measured hardware pipeline",
            "Adaptive source precision is lossy; exact lowering only preserves the selected encoded direct result",
            "Reference may encode several candidates; candidate encoding/guard work must be charged separately",
            "Common-scale mode rounds stored INT8 codes, with a conservative header certificate; it is not raw-source INT7 quantization",
            "Common-scale reference recomputes magnitude headers and recodes all pairs before N reuse; oracle assertions remain instrumented",
            ("Encoded-history mode replaces residual-block cache slots only; current BF16 producer temporaries and unmodified caches remain"
             if args.source_history == 'encoded-frames' else
             "Window-mode cells are encoded after lowering; producer mode encodes one supplied padded native-call source, not persistent graph cache state"),
            "Packed cache mode quantizes retained frames at birth; receiving still uses INT8; source expansion is avoided only with packed-cache-receiver",
            "Encoded payload includes optional packed side bits and selected BF16/range-class headers; raw values remain alive for other consumers here",
            "Changing K order also changes prepared weight quantizer groups; compare matched late and producer controls at the same order",
        ],
    }
    if "engine" in (args.product_backend, args.source_encoder_backend, args.source_receiver_backend):
        library = args.product_library or ENGINE / "build/libtensor_inference_engine_torch.so"
        report["product_library_sha256"] = digest(library)
    path = args.output / "report.json"
    write_json(path, report)
    native = model.decode(latent, return_dict=False)[0].float().cpu().numpy()
    if not np.array_equal(native, reference):
        raise ValueError("native full-video decoder no longer matches captured reference")
    report["native_matches_capture"] = True
    write_json(path, report)
    prepared = {name: prepare(layer.weight, bits=args.weight_bits, order=args.k_order,
                              algorithm=args.temporal_algorithm) for name, layer in layers.items()}
    report["prepared_weight_reference_state"] = prepared_tensor_state(prepared)
    write_json(path, report)
    for bits in dict.fromkeys(args.bits or [6, 7, 8]):
        prefix = "auto" if args.headroom_policy == "dynamic" else "weights"
        boundary = "-nearest" if args.common_scale_boundary == "nearest" else ""
        label = (f"header{args.header_source_spread}-w{args.weight_bits}" if args.header_source_spread is not None
                 else f"common{args.common_scale_spread}{boundary}-w{args.weight_bits}" if args.common_scale_spread is not None
                 else f"{prefix}{args.headroom_minimum}-w{args.weight_bits}" if args.headroom_minimum is not None
                 else f"a{bits}-single{args.singleton_bits}-w{args.weight_bits}" if args.singleton_bits is not None
                 else f"a{bits}-w{args.weight_bits}")
        case = {"case": label, "status": "running", "calls": []}
        report["cases"].append(case)
        write_json(path, report)
        with (
            use_source_encoder_backend(args.source_encoder_backend, args.product_library),
            use_source_receiver_backend(args.source_receiver_backend, args.product_library),
            use_product_backend(args.product_backend, args.product_library),
            changed(
                layers, prepared, case, bits=bits, tile_batch=args.tile_batch,
                force_direct=args.force_direct, zero_aware=args.zero_aware,
                minimum_bits=args.headroom_minimum, singleton_bits=args.singleton_bits,
                headroom_policy=args.headroom_policy, common_scale_spread=args.common_scale_spread,
                five_setup_budget_vectors=args.five_setup_budget_vectors,
                affine_setup_budget_vectors=args.affine_setup_budget_vectors,
                affine_vector_update_cost=args.affine_vector_update_cost,
                affine_epilogue=args.affine_epilogue,
                common_scale_boundary=args.common_scale_boundary, source_codec=args.source_codec,
                source_header_format=args.source_header_format,
                source_placement=args.source_placement, producer_pixel_batch=args.producer_pixel_batch,
                share_source_ranges=args.share_source_ranges,
                producer_maximum_group=args.producer_maximum_group,
                header_source_spread=args.header_source_spread,
            ),
            encoded_history_context(model, prepared, case, capture, args, bits) as history_states,
        ):
            raw = model.decode(latent, return_dict=False)[0].float().cpu().numpy()
            if history_states is not None:
                observed = [row for row in case['calls'] if 'encoded_history_bytes_retained' in row]
                case['encoded_history_state'] = {
                    'layers': sorted(history_states),
                    'retained_payload_bytes_before_context_release': sum(state.retained_bytes() for state in history_states.values()),
                    'native_feature_cache_cleared_after_decode': all(value is None for value in model._feat_map),
                    'max_observed_cache_bytes_after_encoded_call': max(
                        row['encoded_history_bytes_retained'] + row['unmodified_raw_cache_bytes_observed'] for row in observed),
                    'scope': 'owned encoded history and observed native raw cache boundaries; excludes current/workspace/weights/output and unseen peaks',
                }
        arrays_path = args.output / f"{case['case']}.npz"
        np.savez_compressed(arrays_path, raw=raw, images=images(raw))
        case.update(status="complete", arrays=str(arrays_path.resolve().relative_to(ROOT)),
                    arrays_sha256=digest(arrays_path), raw_vs_original=metrics(raw, reference),
                    image_vs_original=metrics(images(raw), images(reference)))
        write_json(path, report)
        os.sync()
        print(case["case"], case["image_vs_original"], flush=True)
    report["status"] = "complete"
    write_json(path, report)


if __name__ == "__main__":
    main()
