"""Fixed SANA source-information versus prepared-profile receiving pilot.

All exact receiving products are OFFLINE verification references. No model is
executed, and no energy, native INT throughput or task-quality claim follows.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np

from experiment_evidence import save_report, source_provenance
from prefix_pilot_arrays import (bound_three_norms, common_integer_grid, exact_residual_grid,
                                 pad_integer_rows, source_statistics, vector_record)
from receiving_prefix_envelope import exact_query, native_query, prepare, scaled_word
from sana_prefix_source import (INPUT_PATH, INPUT_SHA, bf16_weights, fetch_weight_slice,
                                inputs, quantize, windows)


ROOT = Path(__file__).resolve().parents[1]
POSITIONS = ((0, 0), (0, 31), (15, 15), (31, 31))
SOURCES = ("receiving_prefix_envelope.py", "sana_prefix_source.py", "prefix_pilot_arrays.py",
           "probe_receiving_prefix_envelope.py", "audit_receiving_prefix_envelope.py",
           "norm_summary_native.py", "experiment_evidence.py", "array_evidence_audit.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temporary", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(schema=1, status="running", provenance=source_provenance(ROOT, SOURCES),
                  python=platform.python_version(), numpy=np.__version__, profiles=[], spots=[],
                  full_reductions=[], claims=dict(model_execution=False, task_quality=False,
                  hardware_timing=False, energy=False, native_INT_modes=False),
                  input=dict(path=str(INPUT_PATH), sha256=INPUT_SHA, values=[4, 32, 32, 32],
                             captured_after_scaling=True, rescaling_applied=False),
                  axes=["context", "bits", "input", "y", "x", "Kpart", "Ntile"],
                  bits=[4, 8], contexts=["ideal-conv", "ideal-conv-plus-repeat"],
                  geometry=dict(physical_K=128, physical_N=128, real_K_parts=[128, 128, 32],
                                final_K_zero_padding=96, N_tiles=8, M_forced=False),
                  fixed_spot_positions=POSITIONS)
    save_report(args.output / "report.json", report)
    report["weight_source"] = fetch_weight_slice(args.temporary)
    save_report(args.output / "report.json", report)
    source = inputs(ROOT)
    w, exponent = common_integer_grid(bf16_weights(args.temporary))
    if exponent > 0:
        w, exponent = w * (1 << exponent), 0
    all_statistics, residuals, integer_residuals, source_exponents, quantizer_exponents = [], [], [], [], []
    for bits in (4, 8):
        reconstructed, scales = quantize(source, bits)
        residual = source.astype(np.float64) - reconstructed.astype(np.float64)
        # A finite BF16/POT residual in this fixed data must be exactly FP64;
        # confirm against the independently retained integer representation.
        integer, source_exponent = exact_residual_grid(source, reconstructed)
        exact_float = np.ldexp(np.asarray(integer, dtype=np.float64), source_exponent)
        if not np.array_equal(exact_float, residual):
            raise ValueError("residual needs a wider source-statistic reference")
        residuals.append(windows(residual))
        integer_residuals.append(windows(integer))
        source_exponents.append(source_exponent)
        quantizer_exponents.append(scales)
        all_statistics.append(source_statistics(residuals[-1]))
    statistics = np.stack(all_statistics)
    arrays = {name: np.zeros((2, 2, 4, 32, 32, 3, 8), dtype=np.uint32)
              for name in ("phi", "three_norm", "step", "left")}
    arrays["source_statistics"] = statistics
    arrays["quantizer_exponents"] = np.stack(quantizer_exponents)
    ideal_checks = 0
    for context in range(2):
        receiving = w.copy()
        if context:
            for output in range(1024):
                receiving[9 * (output // 32) + 4, output] += 1 << (-exponent)
        full_vectors = {}
        for part in range(3):
            chunk = receiving[128 * part:128 * (part + 1)]
            chunk = pad_integer_rows(chunk)
            for tile in range(8):
                block = chunk[:, 128 * tile:128 * (tile + 1)]
                profile = prepare(block.T.tolist(), exponent)
                report["profiles"].append(dict(context=context, part=part, tile=tile, **profile.metadata()))
                for bit_index in range(2):
                    current = statistics[bit_index, ..., part, :].reshape(-1, 3)
                    arrays["three_norm"][context, bit_index, ..., part, tile] = bound_three_norms(
                        current, profile.norm_words).reshape(4, 32, 32)
                    for row, (a, s, _) in enumerate(current):
                        ideal = exact_query(profile, int(a), int(s))
                        if not (ideal["phi"] <= ideal["combined"]
                                and ideal["combined"]**2 <= 2 * ideal["phi"]**2):
                            raise ValueError("ideal receiving-profile guarantee failed")
                        native = native_query(profile, int(a), int(s))
                        phi = scaled_word(ideal["phi"], exponent - 149)
                        if min(native.values()) < phi:
                            raise ValueError("native prefix envelope undershot the real reference")
                        index = (context, bit_index, row // 1024, (row // 32) % 32, row % 32, part, tile)
                        arrays["phi"][index] = phi
                        arrays["step"][index] = native["step"]
                        arrays["left"][index] = native["left"]
                        ideal_checks += 1
                    for image in range(4):
                        for y, x in POSITIONS:
                            error = integer_residuals[bit_index][image, y, x, 128 * part:128 * (part + 1)]
                            error = pad_integer_rows(error)
                            vector = error @ block
                            record = vector_record(vector, source_exponents[bit_index] + exponent)
                            report["spots"].append(dict(context=context, bits=(4, 8)[bit_index],
                                image=image, y=y, x=x, part=part, tile=tile, **record))
                            key = bit_index, image, y, x, tile
                            full_vectors[key] = full_vectors.get(key, 0) + vector
                print(json.dumps(dict(context=context, Kpart=part, Ntile=tile,
                                      checked=ideal_checks)), flush=True)
            # A failed later stage retains all fully processed preceding parts.
            # Unprocessed zero-initialized slots are explicitly not evidence.
            report["completed_bound_rows"] = ideal_checks
            report["last_complete_part"] = [context, part]
            np.savez_compressed(args.output / "arrays.npz", **arrays)
            save_report(args.output / "report.json", report)
        for (bit_index, image, y, x, tile), vector in sorted(full_vectors.items()):
            report["full_reductions"].append(dict(context=context, bits=(4, 8)[bit_index],
                image=image, y=y, x=x, tile=tile,
                **vector_record(vector, source_exponents[bit_index] + exponent)))
        save_report(args.output / "report.json", report)
    np.savez_compressed(args.output / "arrays.npz", **arrays)
    report.update(status="complete", ideal_checks=ideal_checks,
                  source_exponents=source_exponents, weight_exponent=exponent,
                  arrays_sha256=sha256((args.output / "arrays.npz").read_bytes()).hexdigest(),
                  array_layouts={name: dict(shape=list(value.shape), dtype=value.dtype.str)
                                 for name, value in arrays.items()})
    save_report(args.output / "report.json", report)
    print(dict(status="complete", ideal_checks=ideal_checks, spots=len(report["spots"]),
               full_reductions=len(report["full_reductions"])), flush=True)


if __name__ == "__main__":
    main()
