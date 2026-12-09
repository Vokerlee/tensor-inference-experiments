"""Verify archived statistics, exact ceilings and native probability envelopes.

Original LTX capture replay is separate and requires the already owned inputs.
This capsule audit does not download, restore or reconstruct a neural model.
"""

from collections import Counter
from fractions import Fraction
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    here = Path(__file__).resolve().parent
    manifest = json.loads((here / "manifest.json").read_text())
    assert sha256((here / manifest["archive"]).read_bytes()) == manifest["archive_sha256"]
    with zipfile.ZipFile(here / manifest["archive"]) as bundle:
        assert set(bundle.namelist()) == set(manifest["members"])
        for name, digest in manifest["members"].items():
            assert sha256(bundle.read(name)) == digest
        initial = json.loads(bundle.read("data/initial-report.json"))
        prepared = json.loads(bundle.read("data/prepared-report.json"))
        for version, report in (("initial", initial), ("prepared", prepared)):
            for name, digest in report["source_sha256"].items():
                assert sha256(bundle.read(manifest["sources"][version][name])) == digest
        totals = {mode: {"vectors": 0, "hits": 0, "baseline": 0, "additional": 0,
                         "bound": Fraction(0)} for mode in prepared["totals"]}
        for index, (old, new) in enumerate(zip(initial["calls"], prepared["calls"], strict=True)):
            raw = bundle.read(f"data/statistics-{index:02d}.npz")
            assert sha256(raw) == new["statistics_sha256"]
            with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                buffer = io.BytesIO()
                np.savez_compressed(buffer, **{key: data[key] for key in data.files if "_dyadic_" not in key})
                assert sha256(buffer.getvalue()) == old["statistics_sha256"]
                for mode, accumulator in totals.items():
                    rne = data[mode + "_rne_equal"]
                    possible = data[mode + "_support_possible"]
                    impossible = data[mode + "_dyadic_impossible"]
                    assert np.array_equal(~possible, impossible)
                    assert np.array_equal(impossible, data[mode + "_disjoint_lanes"] > 0)
                    powers = data[mode + "_dyadic_exponent"][possible & ~rne]
                    assert np.all(powers <= 0)
                    histogram = Counter(map(int, powers))
                    bound = sum((Fraction(count, 1 << -power) for power, count in histogram.items()), Fraction(0))
                    summary = new["summaries"][mode]
                    assert bound == Fraction(int(summary["dyadic_additional_numerator"]),
                                             int(summary["dyadic_additional_denominator"]))
                    baseline = 2 * rne.size - int(np.sum(rne))
                    assert summary["dyadic_gate_passes_one_percent"] == (100 * bound > baseline)
                    accumulator["vectors"] += rne.size
                    accumulator["hits"] += int(np.sum(rne))
                    accumulator["baseline"] += baseline
                    accumulator["additional"] += int(np.sum(possible & ~rne))
                    accumulator["bound"] += bound
        answer = {}
        for mode, accumulator in totals.items():
            total = prepared["totals"][mode]
            bound = accumulator["bound"]
            assert bound == Fraction(int(total["dyadic_additional_numerator"]),
                                    int(total["dyadic_additional_denominator"]))
            assert accumulator["vectors"] == total["paired_vectors"]
            assert accumulator["baseline"] == total["baseline_issues"]
            assert accumulator["hits"] == total["rne_hits"]
            assert accumulator["additional"] == total["additional_support_ceiling"]
            assert 100 * bound < accumulator["baseline"]
            answer[mode] = dict(paired_vectors=accumulator["vectors"],
                                baseline_issues=accumulator["baseline"],
                                exact_bound=str(bound),
                                fraction=float(bound / accumulator["baseline"]))
        with tempfile.TemporaryDirectory(prefix="paired-rounding-proof-") as temporary:
            path = Path(temporary) / "independent_audit.py"
            path.write_bytes(bundle.read("sources/independent_audit.py"))
            spec = importlib.util.spec_from_file_location("paired_rounding_format_proof", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            cases = module.exhaustive_atom_check(module.native_levels())
            assert cases == 67011
    return dict(status="passed", archive_members=len(manifest["members"]),
                vector_records=sum(row["paired_vectors"] for row in answer.values()),
                normalized_bf16_probability_cases=cases,
                totals=answer, original_capture_replay="separate hash-bound audit receipt",
                task_quality_or_hardware_energy_verified=False)


if __name__ == "__main__":
    print(json.dumps(main()))
