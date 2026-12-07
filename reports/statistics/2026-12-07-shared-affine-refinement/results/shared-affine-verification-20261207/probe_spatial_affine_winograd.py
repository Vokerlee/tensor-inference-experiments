"""Source-preserving spatial F2 headroom screen on frozen modern decoder data.

No modified network or receiving GEMM is run. Current source ranges choose
scales; offsets use only current input codes and prepared weights. This is
an opportunity/cost gate, not evidence of energy savings or scientific novelty.
"""

import argparse
import hashlib
import json
from pathlib import Path
import resource

import numpy as np
from safetensors import safe_open

from array_evidence_audit import array_identity, digest
from experiment_evidence import local_checkpoint, save_report, source_provenance
from spatial_affine_winograd import (
    SOURCE_MODES,
    recode,
    transform_source,
    transform_weights,
)


ROOT = Path(__file__).resolve().parents[1]
BLOCK = 256


def quantize(values, axes, bits):
    """Containing POT / symmetric RNE, no clipping; independent scale per group."""
    maximum = np.max(np.abs(values.astype(np.float64)), axis=axes, keepdims=True)
    fraction, exponent = np.frexp(maximum / ((1 << (bits - 1)) - 1))
    exponent = np.where(maximum > 0, exponent - (fraction == 0.5), 0).astype(np.int32)
    codes = np.rint(np.ldexp(values.astype(np.float64), -exponent))
    assert np.max(np.abs(codes)) <= (1 << (bits - 1)) - 1
    return codes.astype(np.int8), exponent.squeeze(axis=axes)


def windows(patches):
    """Region-major four 4x4 windows; source codes/scales shared over each 6x6."""
    return np.stack(
        [
            patches[..., y : y + 4, x : x + 4]
            for y, x in ((0, 0), (0, 2), (2, 0), (2, 2))
        ],
        1,
    ).reshape(-1, patches.shape[1], 4, 4)


def direct_vectors(source):
    """Strong group-first implicit im2col packs all nine live taps into K256.

    All taps in this source region and weight group share their own respective
    scales. Padding C to256 before multiplying by nine would be a weaker
    baseline. Count active source rows after the actual tap/channel packing.
    """
    rows = len(source)
    operand = np.stack(
        [source[:, :, y : y + 2, x : x + 2] for y in range(3) for x in range(3)], 1
    )
    operand = operand.transpose(0, 3, 4, 1, 2).reshape(rows, 4, -1)
    operand = np.pad(operand, ((0, 0), (0, 0), (0, -operand.shape[-1] % BLOCK)))
    return np.any(operand.reshape(rows, 4, -1, BLOCK) != 0, -1).sum((1, 2))


def screen_group(source, weight):
    """One common live source/weight scale group; all real N panels retained."""
    tiles = windows(source)
    lhs = transform_source(tiles)
    rhs = transform_weights(weight)
    direct = direct_vectors(tiles)
    outputs = len(weight)
    panels = (outputs + 127) // 128
    arrays, rows = {"direct_vectors": direct}, []
    for mode in SOURCE_MODES:
        left = recode(lhs, axis=2, mode=mode)
        core = np.any(left.centered != 0, -1).sum(0)
        arrays[mode + "-source_offsets"] = left.offsets
        arrays[mode + "-source_eligible"] = left.eligible
        for weight_mode in ("none", "planes"):
            right = recode(rhs, axis=1, mode=weight_mode)
            weight_eligible = np.array(
                [right.eligible[p : p + 128].all() for p in range(0, outputs, 128)]
            )
            legal = left.eligible[:, None] & weight_eligible[None, :]
            selected = legal & (core[:, None] < direct[:, None])
            source_multiplications = weight_multiplications = correction_additions = 0
            selected_offsets = selected.sum(1)
            for panel in range(panels):
                columns = slice(panel * 128, min((panel + 1) * 128, outputs))
                use = selected[:, panel]
                first = (left.offsets[:, use, None] != 0) & (
                    right.original_sums[:, None, columns] != 0
                )
                second = (left.sums[:, use, None] != 0) & (
                    right.offsets[:, None, columns] != 0
                )
                source_multiplications += int(first.sum())
                weight_multiplications += int(second.sum())
                correction_additions += int(first.sum() + second.sum())
            tag = mode + "-" + weight_mode
            arrays[tag + "-selected"] = selected
            arrays[tag + "-weight_eligible"] = weight_eligible
            arrays[tag + "-core_vectors"] = core
            offset_bytes = 2 * np.count_nonzero(left.offsets[:, selected_offsets > 0])
            baseline = int(direct.sum() * panels)
            saved = int(((direct - core)[:, None] * selected).sum())
            rows.append(
                dict(
                    source_mode=mode,
                    weight_mode=weight_mode,
                    sampled_tiles=len(tiles),
                    live_channels=source.shape[1],
                    outputs=outputs,
                    source_eligible_tiles=int(left.eligible.sum()),
                    weight_eligible_panels=int(weight_eligible.sum()),
                    output_panels=panels,
                    representable_tile_panels=int(legal.sum()),
                    selected_tile_panels=int(selected.sum()),
                    direct_zero_aware_packed_vectors=baseline,
                    selected_core_and_fallback_vectors=baseline - saved,
                    saved_vectors=saved,
                    source_offset_scalar_multiplications=source_multiplications,
                    weight_offset_scalar_multiplications=weight_multiplications,
                    correction_scalar_additions=correction_additions,
                    selected_nonzero_source_offset_payload_bytes=int(offset_bytes),
                    transformed_core_weight_payload_bytes=16
                    * BLOCK
                    * ((outputs + 127) // 128 * 128),
                    raw_quantized_weight_payload_bytes=9 * source.shape[1] * outputs,
                    prepared_weight_sum_payload_bytes=16 * outputs * 4,
                    prepared_weight_offset_payload_bytes=(
                        16 * outputs * 2 if weight_mode == "planes" else 0
                    ),
                    current_range_comparisons_for_two_endpoints=32
                    * (source.shape[1] - 1)
                    * len(tiles),
                    independent_four_tile_input_scalar_additions=32
                    * source.shape[1]
                    * len(tiles),
                    strong_overlap_shared_input_scalar_additions=112
                    * source.shape[1]
                    * len(source),
                    selected_source_sum_scalar_additions=(
                        int(
                            np.count_nonzero(selected_offsets)
                            * 16
                            * (source.shape[1] - 1)
                        )
                        if weight_mode == "planes"
                        else 0
                    ),
                    source_centering_subtractions=(
                        int(np.count_nonzero(left.offsets) * source.shape[1])
                        if mode != "none"
                        else 0
                    ),
                    fast_inverse_scalar_additions=int(selected.sum()) * 24 * 128,
                    scope="sampled tile/panel vector and scalar counts, not cycles or energy; chosen only by legality and strict core-vector saving",
                )
            )
    arrays.update(
        source_transformed_min=lhs.min(-1),
        source_transformed_max=lhs.max(-1),
        weight_transformed_min=rhs.min(1),
        weight_transformed_max=rhs.max(1),
    )
    return rows, arrays


def run(args):
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "spatial_affine_winograd.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        captures=[],
        operators=[],
        source_bits=args.bits,
        weight_bits=args.bits,
        K=256,
        N=128,
        limitations=[
            "Established filtering/affine identities; numerical pilot is not a novelty conclusion",
            "Proposed INT8 mode differs from native FP8/BF16; correction integers may need more than24 exact bits",
            "All pixels in a6x6 region share a current scale per K group; this is a coarse source quantization baseline, not a complete shared-grid encoder",
            "Per-sampled-group weight banks/scales and source encodings are charged separately; no modified full decoder or receiving-GEMM quality result",
            "Weight bank residency/programming, tags, packing, physical source/result ports, source quantization and extra comparisons/reductions require pricing",
            "Correction count is for the explicit plane graph; optimized fusion may reduce it but is not assumed",
            "Guard may be skipped when all prepared weight panels are ineligible; raw transform work is reported as an independent counter, not mandatory deployed work",
            "Frozen reused regions are exploratory; no unseen dataset or target energy/timing measurement",
        ],
    )
    save_report(args.output / "report.json", report)
    for capture_index, path in enumerate(args.capture):
        capture = json.loads(path.read_text())
        assert (
            capture["status"] == "complete"
            and capture["kind"] == "sana-common-output-winograd-selection-probe"
        )
        checkpoint = capture["checkpoint"]
        folder = local_checkpoint(checkpoint["repository"], checkpoint["revision"])
        weight_path = folder / "vae/diffusion_pytorch_model.safetensors"
        if (
            digest(weight_path)
            != checkpoint["files_sha256"]["vae/diffusion_pytorch_model.safetensors"]
        ):
            raise ValueError("pinned weight file changed")
        report["captures"].append(
            dict(
                report=str(path.resolve().relative_to(ROOT)),
                sha256=digest(path),
                checkpoint=checkpoint,
            )
        )
        with safe_open(weight_path, framework="pt", device="cpu") as archive:
            for number, operator in enumerate(capture["operators"]):
                source_path = path.parent / operator["arrays"]
                assert digest(source_path) == operator["arrays_sha256"]
                with np.load(source_path, allow_pickle=False) as data:
                    patches = data["patches"]
                weight = (
                    archive.get_tensor("decoder." + operator["layer"] + ".weight")
                    .bfloat16()
                    .float()
                    .numpy()
                )
                assert (
                    hashlib.sha256(weight.tobytes()).hexdigest()
                    == operator["weight_fp32_sha256"]
                )
                rows, saved = [], {}
                for group, start in enumerate(range(0, patches.shape[1], BLOCK)):
                    source = patches[:, start : start + BLOCK]
                    coefficients = weight[:, start : start + BLOCK]
                    for abits in args.bits:
                        codes, exponent = quantize(source, (1, 2, 3), abits)
                        saved[f"g{group}-a{abits}-exponents"] = exponent
                        for wbits in args.bits:
                            wc, we = quantize(coefficients, (1, 2, 3), wbits)
                            records, arrays = screen_group(codes, wc)
                            tag = f"g{group}-a{abits}-w{wbits}-"
                            saved.update(
                                {tag + name: value for name, value in arrays.items()}
                            )
                            for row in records:
                                row.update(
                                    group=group,
                                    activation_bits=abits,
                                    weight_bits=wbits,
                                    source_code_identity=array_identity(codes),
                                    weight_code_identity=array_identity(wc),
                                    weight_exponent_identity=array_identity(we),
                                )
                            rows.extend(records)
                target = (
                    args.output / f"capture{capture_index}-operator{number:02d}.npz"
                )
                np.savez_compressed(target, **saved)
                report["operators"].append(
                    dict(
                        capture=capture_index,
                        layer=operator["layer"],
                        rows=rows,
                        source_arrays_sha256=operator["arrays_sha256"],
                        weight_fp32_sha256=operator["weight_fp32_sha256"],
                        arrays=str(target.relative_to(ROOT)),
                        arrays_sha256=digest(target),
                    )
                )
                save_report(args.output / "report.json", report)
                print(
                    capture_index,
                    operator["layer"],
                    "affine2D guard/cost gate complete",
                    flush=True,
                )
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", nargs="+", type=Path, required=True)
    parser.add_argument("--bits", nargs="+", type=int, default=[6, 7, 8])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        not args.bits
        or len(set(args.bits)) != len(args.bits)
        or any(bits not in (6, 7, 8) for bits in args.bits)
    ):
        parser.error("unique source/weight widths6,7,8 required")
    try:
        run(args)
    except Exception as error:
        path = args.output / "report.json"
        if path.is_file():
            report = json.loads(path.read_text())
            report.update(status="failed", failure=repr(error))
            save_report(path, report)
        raise


if __name__ == "__main__":
    main()
