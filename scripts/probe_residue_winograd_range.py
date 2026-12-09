"""Screen current residue counts on existing SANA regional A8/W8 captures.

No new inference, downloads, controller receiving GEMMs or energy estimates.
All N128 panels and captured source regions are retained. Output products are
restricted offline witnesses; selection uses only scalar extrema/weight sums.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

from array_evidence_audit import array_identity, digest
from experiment_evidence import local_checkpoint
from probe_spatial_affine_winograd import direct_vectors, quantize, windows
from residue_winograd_range import (
    MODULI, current_intervals, direct_outputs, modular_outputs,
    reconstruct, residue_counts, transforms,
)
from spatial_affine_winograd import recode, split_codes, transform_source, transform_weights


ROOT = Path(__file__).resolve().parents[1]


def f2_control(source, weights, *, weight_offsets=False):
    """Best source-offset digit F2/direct count on the unchanged A8/W8 codes.

    All digit products count; no extra matrix product is used for selection.
    Output correction, transform and bank costs are separately unpriced.
    """
    tiles = windows(source)
    transformed_right = transform_weights(weights, factor_endpoints=True)
    direct = direct_vectors(tiles)
    best = direct.copy()
    for weight_mode in (("none", "planes") if weight_offsets else ("none",)):
        right = split_codes(recode(transformed_right, axis=1, mode=weight_mode).centered)
        right_count = sum(np.any(v != 0, axis=(1, 2)) for v in right)
        for mode in ("none", "dc", "planes"):
            left = split_codes(recode(transform_source(tiles), axis=2, mode=mode).centered)
            left_count = sum(np.any(v != 0, axis=2) for v in left)
            candidate = np.sum(left_count * right_count[:, None], axis=0)
            best = np.minimum(best, candidate)
    return best.reshape(len(source), 4).sum(1), direct.reshape(len(source), 4).sum(1)


def screen_group(source, weights):
    bounds = current_intervals(source, weights)
    panels = (len(weights) + 127) // 128
    counts = {}
    counts["static"] = np.broadcast_to(residue_counts(2 * bounds["static"]), bounds["lower"].shape)
    counts["live_symmetric"] = residue_counts(2 * bounds["symmetric"])
    counts["live_interval"] = residue_counts(bounds["upper"] - bounds["lower"])
    saved = {**bounds, **{name + "_column_counts": value for name, value in counts.items()}}
    for name, values in counts.items():
        saved[name + "_panel_counts"] = np.stack(
            [values[:, p:p + 128].max(1) for p in range(0, len(weights), 128)], axis=1
        )
    # Exact modulo conversion is algorithm work, not an available free producer.
    active = np.zeros((len(MODULI), len(source), panels), dtype=np.int16)
    left_masks, right_masks = [], []
    for j, modulus in enumerate(MODULI):
        left, right = transforms(source, weights, modulus)
        left_active = np.any(left != 0, axis=2)
        panel_right = []
        for panel, start in enumerate(range(0, len(weights), 128)):
            right_active = np.any(right[:, :, start:start + 128] != 0, axis=(1, 2))
            panel_right.append(right_active)
            active[j, :, panel] = np.sum(left_active & right_active[:, None], axis=0)
        left_masks.append(left_active)
        right_masks.append(np.stack(panel_right, axis=1))
    saved["active_residue_vectors"] = active
    saved["left_active_masks"] = np.stack(left_masks)
    saved["right_active_masks"] = np.stack(right_masks)
    for name in counts:
        use = np.arange(len(MODULI))[:, None, None] < saved[name + "_panel_counts"]
        saved[name + "_vectors"] = (active * use).sum(0)
    f2, direct = zip(*(f2_control(source, weights[p:p + 128])
                       for p in range(0, len(weights), 128)), strict=True)
    saved["f2_vectors"], saved["direct_vectors"] = np.stack(f2, 1), np.stack(direct, 1)
    saved["best_vectors"] = np.minimum(saved["f2_vectors"], saved["live_interval_vectors"])
    strong = [f2_control(source, weights[p:p + 128], weight_offsets=True)[0]
              for p in range(0, len(weights), 128)]
    saved["strong_f2_vectors"] = np.stack(strong, axis=1)
    saved["strong_best_vectors"] = np.minimum(saved["strong_f2_vectors"], saved["live_interval_vectors"])
    selected = saved["live_interval_vectors"] < saved["strong_f2_vectors"]
    program = np.zeros((len(MODULI), 36, panels), dtype=bool)
    for j in range(len(MODULI)):
        for panel in range(panels):
            rows = selected[:, panel] & (saved["live_interval_panel_counts"][:, panel] > j)
            program[j, :, panel] = np.any(saved["left_active_masks"][j][:, rows], axis=1)
            program[j, :, panel] &= saved["right_active_masks"][j, :, panel]
    saved["selected_residue_weight_bank_masks"] = program

    # One column and two regions per physical group: correctness witnesses only.
    witness_source, witness_weight = source[:2], weights[:1]
    output = direct_outputs(witness_source, witness_weight)
    modular = [modular_outputs(witness_source, witness_weight, p) for p in MODULI]
    for row in range(len(witness_source)):
        count = int(saved["live_interval_panel_counts"][row, 0])
        actual = reconstruct([v[row:row + 1] for v in modular[:count]],
                             bounds["lower"][row:row + 1, :1, None, None],
                             bounds["upper"][row:row + 1, :1, None, None], MODULI[:count])
        np.testing.assert_array_equal(actual, output[row:row + 1])
    saved["witness_integer_outputs"] = output
    saved["witness_modular_outputs"] = np.stack(modular)
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest_path = ROOT / "reports/statistics/2026-12-05-spatial-affine-winograd/spatial-affine-winograd-20261205/report.json.gz"
    work = json.loads(gzip.decompress(manifest_path.read_bytes()))
    report = dict(status="running", parent=str(manifest_path.relative_to(ROOT)),
                  parent_sha256=digest(manifest_path), moduli=MODULI,
                  execution_commit=None, operators=[])
    for capture_index, parent in enumerate(work["captures"]):
        path = ROOT / parent["report"]
        assert digest(path) == parent["sha256"]
        capture = json.loads(path.read_text())
        checkpoint = parent["checkpoint"]
        file = local_checkpoint(checkpoint["repository"], checkpoint["revision"]) / "vae/diffusion_pytorch_model.safetensors"
        assert digest(file) == checkpoint["files_sha256"]["vae/diffusion_pytorch_model.safetensors"]
        with safe_open(file, framework="pt", device="cpu") as archive:
            for number, operator in enumerate(capture["operators"]):
                original = next(o for o in work["operators"]
                                if o["capture"] == capture_index and o["layer"] == operator["layer"])
                source_path = path.parent / operator["arrays"]
                assert digest(source_path) == operator["arrays_sha256"]
                with np.load(source_path, allow_pickle=False) as data:
                    patches = data["patches"]
                weights = archive.get_tensor("decoder." + operator["layer"] + ".weight").bfloat16().float().numpy()
                assert hashlib.sha256(weights.tobytes()).hexdigest() == operator["weight_fp32_sha256"]
                for group, start in enumerate(range(0, patches.shape[1], 256)):
                    source, _ = quantize(patches[:, start:start + 256], (1, 2, 3), 8)
                    coefficients, _ = quantize(weights[:, start:start + 256], (1, 2, 3), 8)
                    old = next(r for r in original["rows"] if r["group"] == group
                               and r["activation_bits"] == r["weight_bits"] == 8)
                    assert array_identity(source) == old["source_code_identity"]
                    assert array_identity(coefficients) == old["weight_code_identity"]
                    saved = screen_group(source, coefficients)
                    name = f"capture{capture_index}-operator{number:02d}-group{group}.npz"
                    np.savez_compressed(output / name, **saved)
                    entry = dict(capture=capture_index, layer=operator["layer"], group=group,
                                 source_arrays=str(source_path.relative_to(ROOT)),
                                 source_sha256=operator["arrays_sha256"],
                                 weight_sha256=operator["weight_fp32_sha256"],
                                 source_identity=array_identity(source), weight_identity=array_identity(coefficients),
                                 arrays=name, arrays_sha256=digest(output / name),
                                 vectors={key: int(saved[key + "_vectors"].sum())
                                          for key in ("direct", "f2", "strong_f2", "static", "live_symmetric", "live_interval", "best", "strong_best")},
                                 new_residue_weight_program_payload_bytes=int(saved["selected_residue_weight_bank_masks"].sum()) * 256 * 128,
                                 avoided_argument_return_bytes=int((saved["strong_f2_vectors"] - saved["strong_best_vectors"]).sum()) * (256 + 128 * 4),
                                 residue_panel_counts={key: np.bincount(saved[key + "_panel_counts"].ravel(), minlength=5).tolist()
                                                       for key in ("static", "live_symmetric", "live_interval")})
                    report["operators"].append(entry)
                    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
                    print(json.dumps(entry), flush=True)
    report["status"] = "complete"
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
