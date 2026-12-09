"""Bound exact-vector reuse on existing hash-bound matched LTX source rows."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from paired_rounding_bounds import pair_statistics, support_probability_ceiling


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(stats):
    rne = stats["rne_equal"]
    possible = stats["support_possible"]
    misses = ~rne
    count = rne.size
    baseline = 2 * count - int(np.sum(rne))
    support_additional = int(np.sum(possible & misses))
    product_additional = float(np.sum(stats["product_law_upper"][misses]))
    result = dict(paired_vectors=count, rne_hits=int(np.sum(rne)), baseline_issues=baseline,
                support_possible=int(np.sum(possible)),
                additional_support_ceiling=support_additional,
                additional_support_fraction=support_additional / baseline,
                additional_product_law_estimate=product_additional,
                additional_product_law_fraction_estimate=product_additional / baseline,
                scalar_max_match_mean=float(np.mean(stats["scalar_max_match"])),
                common_scalar_match_mean=float(np.mean(stats["common_scalar_match"])))
    eligible = misses & ~stats["dyadic_impossible"]
    histogram = Counter(map(int, stats["dyadic_exponent"][eligible]))
    exact = sum((Fraction(n, 1 << -power) for power, n in histogram.items()), Fraction(0))
    result["dyadic_additional_numerator"] = str(exact.numerator)
    result["dyadic_additional_denominator"] = str(exact.denominator)
    result["dyadic_additional_fraction"] = float(exact / baseline)
    result["dyadic_gate_passes_one_percent"] = 100 * exact > baseline
    return result


def run(destination):
    destination.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", scope=__doc__,
                  experiments_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  source_sha256={name: sha256(Path(__file__).with_name(name)) for name in
                                 ("paired_rounding_bounds.py", "probe_paired_rounding_bounds.py", "control_first_projection.py")},
                  native_geometry=dict(K=256, N=128, input_bytes=256, output_fp32_values=128),
                  gate_percent=1, calls=[], totals={},
                  interpretation="one N128 receiver panel; counts, not cycles, task quality or energy")
    for capture in ("ltx-contiguous-block0-20261207", "ltx-contiguous-depth-20261207"):
        folder = ROOT / "results" / capture
        parent = json.loads((folder / "report.json").read_text())
        assert parent["status"] == "complete" and parent["settings"]["guidance_scale"] == 3.0
        for index, call in enumerate(parent["calls"]):
            path = folder / call["arrays"]
            assert sha256(path) == call["arrays_sha256"]
            with np.load(path, allow_pickle=False) as data:
                bits = data["bf16_bits"]
            assert list(bits.shape) == call["input_shape"] and bits.dtype == np.uint16
            assert call["batch_boundaries"] == [0, bits.shape[1], 2 * bits.shape[1]]
            assert hashlib.sha256(bits.tobytes()).hexdigest() == call["bf16_bits_identity"]["sha256"]
            values = (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            assert np.all(np.isfinite(values)) and values.shape[-1] % 256 == 0
            source = values.reshape(2, values.shape[1], -1, 256)
            payload, summaries = {}, {}
            for mode in ("independent_scales", "shared_scale"):
                stats = pair_statistics(source, shared=mode == "shared_scale")
                stats.update(support_probability_ceiling(source, shared=mode == "shared_scale"))
                assert np.array_equal(stats["dyadic_impossible"], ~stats["support_possible"])
                summaries[mode] = summarize(stats)
                payload.update({mode + "_" + key: value for key, value in stats.items()})
            name = f"{capture}-{index:02d}-statistics.npz"
            np.savez_compressed(destination / name, **payload)
            report["calls"].append(dict(capture=capture, capture_report_sha256=sha256(folder / "report.json"),
                                       source_path=str(path.relative_to(ROOT)), source_sha256=call["arrays_sha256"],
                                       source_bits_sha256=call["bf16_bits_identity"]["sha256"],
                                       step=call["step"], block=call["block"], operation=call["operation"],
                                       shape=list(values.shape), statistics=name,
                                       statistics_sha256=sha256(destination / name), summaries=summaries))
            print(json.dumps(dict(capture=capture, call=index, summaries=summaries)), flush=True)
    for mode in ("independent_scales", "shared_scale"):
        rows = [call["summaries"][mode] for call in report["calls"]]
        keys = ("paired_vectors", "rne_hits", "baseline_issues", "support_possible",
                "additional_support_ceiling", "additional_product_law_estimate")
        total = {key: sum(row[key] for row in rows) for key in keys}
        total["additional_support_fraction"] = total["additional_support_ceiling"] / total["baseline_issues"]
        total["additional_product_law_fraction_estimate"] = total["additional_product_law_estimate"] / total["baseline_issues"]
        total["support_only_gate_passes_one_percent"] = (
            100 * total["additional_support_ceiling"] > total["baseline_issues"])
        exact = sum((Fraction(int(row["dyadic_additional_numerator"]),
                              int(row["dyadic_additional_denominator"])) for row in rows), Fraction(0))
        total["dyadic_additional_numerator"] = str(exact.numerator)
        total["dyadic_additional_denominator"] = str(exact.denominator)
        total["dyadic_additional_fraction"] = float(exact / total["baseline_issues"])
        total["dyadic_gate_passes_one_percent"] = 100 * exact > total["baseline_issues"]
        report["totals"][mode] = total
    report["status"] = "complete"
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["totals"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    run(parser.parse_args().destination)
