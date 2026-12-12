"""Offline correction-tail omission ceiling on all archived Wan moment errors.

No parameters, receiving products, source captures or runtime policy are created.
"""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiment_evidence import save_report, source_provenance
from optional_tail_oracle import BASES, BUDGETS, prefix_candidates, select, squared_tiles, units


ROOT = Path(__file__).resolve().parents[1]
PARENTS = {
    "bear": ("aee5574851f16ccd8b55731258835f4845fa16c4917661712fefa4c36774b8f5",
             "3a19deb973b30a368320b7b353ec90fd20357ebfcb066d0eef73274fa4f38e74"),
    "vtest": ("791cb7aa3547f6fbfe1c8e73fdecbd71fbe653f125c5a120f3231fa2238306d2",
              "e1f716e284ff12fc56ac101639bb95448442facbeaa08a2864b796ea37e4306c"),
}


def parent(clip):
    directory = ROOT / f"reports/statistics/2026-12-01-wan-{clip}-shared-cache-moments-all-paired"
    folder = directory / f"wan-{clip}-cache-residual-moments-all-paired-20261201"
    compressed = (folder / "report.json.gz").read_bytes()
    raw = gzip.decompress(compressed)
    assert (sha256(compressed).hexdigest(), sha256(raw).hexdigest()) == PARENTS[clip]
    old = json.loads(raw)
    assert old["status"] == "complete" and len(old["evidence"]) == 18
    assert old["settings"]["source_bits"] == 4 and old["settings"]["weight_bits"] == 7
    assert old["settings"]["moment_bits"] == 8 and old["settings"]["group_maximum"] == 128
    assert [entry["layer"] for entry in old["evidence"]] == old["settings"]["layers"]
    return folder, old


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", scope=__doc__,
                  **source_provenance(ROOT, (Path(__file__).name, "optional_tail_oracle.py",
                                            "experiment_evidence.py", "array_evidence_audit.py")),
                  parents=PARENTS, budgets=BUDGETS, layers=[],
                  numerical_scope="exact SSE of stored FP64 error entries, not exact network truth",
                  runtime_reference_available=False, source_prefix_work_saved=0,
                  coefficient_format_finite_hardware_task_or_energy_validated=False)
    save_report(args.output / "report.json", report)
    input_bytes = 0
    for clip in PARENTS:
        folder, old = parent(clip)
        for entry in old["evidence"]:
            path = folder / Path(entry["arrays"]).name
            data = path.read_bytes()
            input_bytes += len(data)
            assert input_bytes <= 32 * 1024**2
            assert sha256(data).hexdigest() == entry["arrays_sha256"]
            with np.load(path, allow_pickle=False) as stored:
                names = ["baseline_output_error", *[f"{b}-output-error" for b in BASES],
                         *[f"uniform{bits}-output-error" for bits in (4, 5, 6, 8)]]
                arrays = {name: stored[name] for name in names}
                cg, group, max_rank = stored["principal_basis"].shape
                assert group == 128 and max_rank == 4
                assert np.array_equal(arrays["baseline_output_error"], arrays["uniform4-output-error"])
                shape = list(arrays["baseline_output_error"].shape)
                exponent, energies = squared_tiles(arrays)
            panels = shape[2] // 128
            record = dict(clip=clip, layer=entry["layer"], path=str(path.relative_to(ROOT)),
                          sha256=entry["arrays_sha256"], shape=shape, channel_groups=cg,
                          sse_unit_exponent=exponent, energies=energies, bases=[])
            raw = energies["baseline_output_error"]
            for basis, rank in BASES.items():
                corrected = energies[f"{basis}-output-error"]
                baseline = sum(corrected)
                row = dict(basis=basis, rank=rank, corrected_sse=baseline,
                           raw_sse=sum(raw), uniform_sse={str(b): sum(energies[f"uniform{b}-output-error"])
                                                       for b in (5, 6, 8)}, readouts=[])
                for granularity in ("panel", "row"):
                    for mapping in ("array", "vector"):
                        items = units(raw, corrected, panels, rank, cg, granularity, mapping)
                        candidates = prefix_candidates(items)
                        full = sum(item[1] for item in items)
                        for budget in BUDGETS:
                            result = select(candidates, baseline, budget)
                            whole = sum(raw) * budget[1] <= baseline * (budget[1] + budget[0])
                            result.update(granularity=granularity, mapping=mapping, budget=budget,
                                          full_tail=full, selected_sse=baseline + result["delta"],
                                          whole_call_saved=full if whole else 0,
                                          saved_tail_fraction=result["saved"] / full)
                            if mapping == "array":
                                main128 = 16 * 27 * cg * panels
                                main256 = 16 * ((27 * cg + 1) // 2) * panels
                                result.update(main_bf16_issue_proxy=main128,
                                              main_proposed_k256_issue_proxy=main256,
                                              materialized_prefix_issue_scenario=144 * cg,
                                              saved_main_tail_k128_fraction=result["saved"] / (main128 + full),
                                              saved_main_tail_k256_fraction=result["saved"] / (main256 + full))
                            row["readouts"].append(result)
                record["bases"].append(row)
            report["layers"].append(record)
            save_report(args.output / "report.json", report)
            print(json.dumps({"clip": clip, "layer": entry["layer"], "complete_records": len(report["layers"])}), flush=True)
    assert len(report["layers"]) == 36
    report.update(status="complete", input_npz_bytes=input_bytes,
                  basis_cases=180, oracle_readouts=2880)
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
