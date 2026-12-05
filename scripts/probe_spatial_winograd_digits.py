"""Charge exact low/high INT8 products instead of rejecting wide F2 planes.

Reuses frozen native sources, current POT source/weight encodings and the
strong live-tap packed direct baseline. Generic digit arithmetic and factored
Winograd bases are established; this is a fixed-interface opportunity screen.
It does not run a modified network or measure target energy/throughput.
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
from probe_spatial_affine_winograd import direct_vectors, quantize, windows
from spatial_affine_winograd import (
    SOURCE_MODES,
    recode,
    split_codes,
    transform_source,
    transform_weights,
)


ROOT = Path(__file__).resolve().parents[1]


def screen_group(source, weights):
    tiles = windows(source)
    direct = direct_vectors(tiles)
    original = transform_source(tiles)
    output_count = len(weights)
    panel_count = (output_count + 127) // 128
    rows = []
    saved = {"direct_vectors": direct}
    for factored in (False, True):
        weight = transform_weights(weights, factor_endpoints=factored)
        for sm in SOURCE_MODES:
            left = recode(original, axis=2, mode=sm)
            lhs = split_codes(left.centered)
            live = np.stack([np.any(x != 0, axis=2) for x in lhs], -1)
            for wm in ("none", "planes"):
                right = recode(weight, axis=1, mode=wm)
                rhs = split_codes(right.centered)
                active = np.stack(
                    [
                        np.stack(
                            [
                                np.any(x[:, :, p : p + 128] != 0, axis=(1, 2))
                                for p in range(0, output_count, 128)
                            ],
                            -1,
                        )
                        for x in rhs
                    ],
                    -1,
                )
                # Every pair of nonzero operand digits is a separate INT8 dot.
                core = np.einsum("pm,pn->mn", live.sum(-1), active.sum(-1))
                selected = core < direct[:, None]
                baseline = int(direct.sum() * panel_count)
                saving = int(np.sum((direct[:, None] - core) * selected))
                first = second = 0
                for panel in range(panel_count):
                    use = selected[:, panel]
                    columns = slice(128 * panel, min(output_count, 128 * (panel + 1)))
                    first += int(
                        (
                            (left.offsets[:, use, None] != 0)
                            & (right.original_sums[:, None, columns] != 0)
                        ).sum()
                    )
                    second += int(
                        (
                            (left.sums[:, use, None] != 0)
                            & (right.offsets[:, None, columns] != 0)
                        ).sum()
                    )
                name = f"{int(factored)}-{sm}-{wm}-"
                saved.update(
                    {
                        name + "source_digit_presence": live,
                        name + "weight_digit_presence": active,
                        name + "candidate_vectors": core,
                        name + "selected": selected,
                    }
                )
                low_high_products = []
                for i in range(2):
                    for j in range(2):
                        counts = np.einsum(
                            "pm,pn->mn",
                            live[:, :, i].astype(np.int32),
                            active[:, :, j].astype(np.int32),
                        )
                        low_high_products.append(int(np.sum(counts * selected)))
                rows.append(
                    dict(
                        factored_endpoints=factored,
                        source_mode=sm,
                        weight_mode=wm,
                        direct_vectors=baseline,
                        selected_core_and_fallback_vectors=baseline - saving,
                        saved_vectors=saving,
                        selected_tile_panels=int(selected.sum()),
                        candidate_vector_total_if_forced=int(core.sum()),
                        low_low_low_high_high_low_high_high_selected_vectors=low_high_products,
                        source_offset_multiplications=first,
                        weight_offset_multiplications=second,
                        source_high_digit_nonzero_values=int(np.count_nonzero(lhs[1])),
                        weight_high_digit_nonzero_values=int(np.count_nonzero(rhs[1])),
                        source_integer_values=int(left.centered.size),
                        weight_integer_values=int(right.centered.size),
                        live_channels=source.shape[1],
                        output_columns=output_count,
                        all_prepared_nonzero_weight_digit_bank_payload_bytes=int(
                            active.sum()
                        )
                        * 256
                        * 128,
                        weight_sum_payload_bytes=16 * output_count * 4,
                        weight_offset_payload_bytes=(
                            16 * output_count * 2 if wm == "planes" else 0
                        ),
                        scope="Each nonzero digit pair issues another matrix vector; source/weight movement, inverse, integer correction width, scale metadata and bank setup are not free",
                    )
                )
    return rows, saved


def run(args):
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "probe_spatial_affine_winograd.py",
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
        activation_bits=8,
        weight_bits=8,
        K=256,
        N=128,
        limitations=[
            "Established multiword/Winograd/affine identities; not a new algorithm claim",
            "Source pixels share a current6x6/group scale; exactness concerns this quantized baseline, not original BF16 or arbitrary source grids",
            "INT8 is a proposed mode; corrected inverse may require more than24 exact bits",
            "Original output-panel order; no free regrouping or scalar outlier products assumed",
            "Input transforms, digit construction, guards, reconstruction shifts/adds, weight banks/setup, ports and output accumulation need pricing",
            "Counts are preflight evidence; independent native-data replay is pending, no whole-network quality/energy/timing result",
        ],
    )
    save_report(args.output / "report.json", report)
    for ci, path in enumerate(args.capture):
        capture = json.loads(path.read_text())
        assert (
            capture["status"] == "complete"
            and capture["kind"] == "sana-common-output-winograd-selection-probe"
        )
        ck = capture["checkpoint"]
        folder = local_checkpoint(ck["repository"], ck["revision"])
        wp = folder / "vae/diffusion_pytorch_model.safetensors"
        assert (
            digest(wp) == ck["files_sha256"]["vae/diffusion_pytorch_model.safetensors"]
        )
        report["captures"].append(
            dict(
                report=str(path.resolve().relative_to(ROOT)),
                sha256=digest(path),
                checkpoint=ck,
            )
        )
        with safe_open(wp, framework="pt", device="cpu") as archive:
            for number, operator in enumerate(capture["operators"]):
                p = path.parent / operator["arrays"]
                assert digest(p) == operator["arrays_sha256"]
                with np.load(p, allow_pickle=False) as data:
                    patches = data["patches"]
                weights = (
                    archive.get_tensor("decoder." + operator["layer"] + ".weight")
                    .bfloat16()
                    .float()
                    .numpy()
                )
                assert (
                    hashlib.sha256(weights.tobytes()).hexdigest()
                    == operator["weight_fp32_sha256"]
                )
                rows = []
                arrays = {}
                for group, start in enumerate(range(0, patches.shape[1], 256)):
                    source, se = quantize(patches[:, start : start + 256], (1, 2, 3), 8)
                    wc, we = quantize(weights[:, start : start + 256], (1, 2, 3), 8)
                    current, values = screen_group(source, wc)
                    arrays.update(
                        {f"g{group}-" + key: value for key, value in values.items()}
                    )
                    for row in current:
                        row.update(
                            group=group,
                            source_code_identity=array_identity(source),
                            weight_code_identity=array_identity(wc),
                            source_exponent_identity=array_identity(se),
                            weight_exponent_identity=array_identity(we),
                        )
                    rows.extend(current)
                target = args.output / f"capture{ci}-operator{number:02d}.npz"
                np.savez_compressed(target, **arrays)
                report["operators"].append(
                    dict(
                        capture=ci,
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
                    ci,
                    operator["layer"],
                    "exact digit-product gate complete",
                    flush=True,
                )
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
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
