"""Independent bit-decoded SSE and cost-DP audit; no oracle implementation imports."""

import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from math import gcd
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASES = {"ones": 1, "weight-sign": 1, "principal1": 1, "principal2": 2, "principal4": 4}
BUDGETS = [[0, 1], [1, 100], [1, 20], [1, 10]]
PINNED = {
    "bear": ("aee5574851f16ccd8b55731258835f4845fa16c4917661712fefa4c36774b8f5",
             "3a19deb973b30a368320b7b353ec90fd20357ebfcb066d0eef73274fa4f38e74"),
    "vtest": ("791cb7aa3547f6fbfe1c8e73fdecbd71fbe653f125c5a120f3231fa2238306d2",
              "e1f716e284ff12fc56ac101639bb95448442facbeaa08a2864b796ea37e4306c"),
}


def integer_energies(arrays):
    """Decode IEEE binary64 words directly, independently of as_integer_ratio."""
    decoded = {}
    common = 0
    for name, array in arrays.items():
        assert array.dtype.str == "<f8"
        pairs = []
        for word in array.view("<u8").flat:
            word = int(word)
            exponent = (word >> 52) & 2047
            assert exponent != 2047
            mantissa = word & ((1 << 52) - 1)
            if exponent:
                mantissa |= 1 << 52
                power = exponent - 1075
            else:
                power = -1074
            if mantissa:
                trailing = (mantissa & -mantissa).bit_length() - 1
                mantissa >>= trailing
                power += trailing
                common = min(common, power)
            else:
                power = 0
            pairs.append((mantissa, power))
        decoded[name] = pairs
    result = {}
    for name, pairs in decoded.items():
        result[name] = [sum((m << (p - common)) ** 2 for m, p in pairs[first:first + 128])
                        for first in range(0, len(pairs), 128)]
    return common * 2, result


def dynamic_frontier(costs, deltas):
    """Minimum delta per achievable integer cost, with numeric-mask tie breaking."""
    scale = gcd(*costs)
    frontier = {0: (0, 0)}
    for index, (cost, delta) in enumerate(zip(costs, deltas, strict=True)):
        next_states = dict(frontier)
        for saved, (change, mask) in frontier.items():
            key = saved + cost // scale
            candidate = (change + delta, mask | (1 << index))
            if key not in next_states or candidate < next_states[key]:
                next_states[key] = candidate
        frontier = next_states
    return [(cost * scale, delta, mask) for cost, (delta, mask) in frontier.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = json.loads((args.directory / "report.json").read_text())
    assert report["status"] == "complete" and report["budgets"] == BUDGETS
    assert report["basis_cases"] == 180 and report["oracle_readouts"] == 2880
    assert report["source_prefix_work_saved"] == 0
    assert not report["runtime_reference_available"]
    assert not report["coefficient_format_finite_hardware_task_or_energy_validated"]
    for name, expected in report["source_sha256"].items():
        assert sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == expected
    expected_records = []
    for clip, hashes in PINNED.items():
        folder = ROOT / f"reports/statistics/2026-12-01-wan-{clip}-shared-cache-moments-all-paired"
        folder /= f"wan-{clip}-cache-residual-moments-all-paired-20261201"
        payload = (folder / "report.json.gz").read_bytes()
        raw = gzip.decompress(payload)
        assert (sha256(payload).hexdigest(), sha256(raw).hexdigest()) == hashes
        old = json.loads(raw)
        assert len(old["evidence"]) == 18
        expected_records.extend((clip, folder, item) for item in old["evidence"])
    assert len(report["layers"]) == len(expected_records) == 36
    groups = defaultdict(list)
    rows = []
    input_bytes = 0
    for record, (clip, folder, old) in zip(report["layers"], expected_records, strict=True):
        assert record["clip"] == clip and record["layer"] == old["layer"]
        path = folder / Path(old["arrays"]).name
        payload = path.read_bytes()
        input_bytes += len(payload)
        assert sha256(payload).hexdigest() == record["sha256"] == old["arrays_sha256"]
        assert record["path"] == str(path.relative_to(ROOT))
        with np.load(path, allow_pickle=False) as archive:
            names = ["baseline_output_error", *[f"{b}-output-error" for b in BASES],
                     *[f"uniform{b}-output-error" for b in (4, 5, 6, 8)]]
            arrays = {name: archive[name] for name in names}
            shape = arrays["baseline_output_error"].shape
            assert shape[:2] == (2, 8) and shape[2] % 128 == 0
            assert all(array.shape == shape for array in arrays.values())
            assert list(shape) == record["shape"]
            cg, group, rank4 = archive["principal_basis"].shape
            assert group == 128 and rank4 == 4 and cg == record["channel_groups"]
            exponent, energies = integer_energies(arrays)
        assert exponent == record["sse_unit_exponent"] and energies == record["energies"]
        assert energies["baseline_output_error"] == energies["uniform4-output-error"]
        panels = shape[2] // 128
        raw = energies["baseline_output_error"]
        assert [row["basis"] for row in record["bases"]] == list(BASES)
        for basis_row in record["bases"]:
            basis = basis_row["basis"]
            rank = BASES[basis]
            assert basis_row["rank"] == rank
            corrected = energies[f"{basis}-output-error"]
            baseline = sum(corrected)
            assert baseline == basis_row["corrected_sse"] and sum(raw) == basis_row["raw_sse"]
            uniforms = {str(b): sum(energies[f"uniform{b}-output-error"]) for b in (5, 6, 8)}
            assert uniforms == basis_row["uniform_sse"]
            expected_keys = [(g, m, b) for g in ("panel", "row") for m in ("array", "vector") for b in BUDGETS]
            assert [(r["granularity"], r["mapping"], r["budget"]) for r in basis_row["readouts"]] == expected_keys
            for granularity in ("panel", "row"):
                width = 1 if granularity == "panel" else panels
                deltas = [sum(raw[i:i + width]) - sum(corrected[i:i + width]) for i in range(0, len(raw), width)]
                for mapping in ("array", "vector"):
                    costs = []
                    for first in range(0, len(raw), width):
                        r = (18 if first < 8 * panels else 9) * cg * rank
                        costs.append(((r + 127) // 128 if mapping == "array" else r) * width)
                    frontier = dynamic_frontier(costs, deltas)
                    full = sum(costs)
                    for budget in BUDGETS:
                        matches = [r for r in basis_row["readouts"] if (r["granularity"], r["mapping"], r["budget"]) == (granularity, mapping, budget)]
                        assert len(matches) == 1
                        saved = matches[0]
                        feasible = [s for s in frontier if s[1] * budget[1] <= budget[0] * baseline]
                        best = min(feasible, key=lambda s: (-s[0], s[1], s[2]))
                        assert (saved["saved"], saved["delta"], int(saved["mask"], 16)) == best
                        mask = best[2]
                        assert sum(c for i, c in enumerate(costs) if mask & (1 << i)) == best[0]
                        assert sum(d for i, d in enumerate(deltas) if mask & (1 << i)) == best[1]
                        selected = baseline + best[1]
                        assert selected == saved["selected_sse"] and saved["full_tail"] == full
                        assert selected * budget[1] <= baseline * (budget[1] + budget[0])
                        whole = full if sum(raw) * budget[1] <= baseline * (budget[1] + budget[0]) else 0
                        assert saved["whole_call_saved"] == whole and best[0] >= whole
                        assert saved["saved_tail_fraction"] == best[0] / full
                        row = dict(clip=clip, layer=old["layer"], basis=basis, granularity=granularity,
                                   mapping=mapping, budget=f"{budget[0]}/{budget[1]}",
                                   saved=best[0], full=full, whole_saved=whole,
                                   fraction=best[0] / full, selected_to_raw=selected / sum(raw),
                                   corrected_to_raw=baseline / sum(raw),
                                   not_worse_than_raw=selected <= sum(raw),
                                   **{f"not_worse_than_uniform{b}": selected <= uniforms[str(b)] for b in (5, 6, 8)})
                        if mapping == "array":
                            main128 = 16 * 27 * cg * panels
                            main256 = 16 * ((27 * cg + 1) // 2) * panels
                            assert saved["main_bf16_issue_proxy"] == main128
                            assert saved["main_proposed_k256_issue_proxy"] == main256
                            assert saved["materialized_prefix_issue_scenario"] == 144 * cg
                            assert saved["saved_main_tail_k128_fraction"] == best[0] / (main128 + full)
                            assert saved["saved_main_tail_k256_fraction"] == best[0] / (main256 + full)
                            row.update(main128=main128, main256=main256,
                                       fraction_main_tail128=best[0] / (main128 + full),
                                       fraction_main_tail256=best[0] / (main256 + full))
                        rows.append(row)
                        groups[(clip, basis, granularity, mapping, row["budget"])].append(row)
    assert input_bytes == report["input_npz_bytes"] <= 32 * 1024**2
    assert len(rows) == 2880 and len(groups) == 160
    summary = []
    for key, values in groups.items():
        assert len(values) == 18
        row = dict(zip(("clip", "basis", "granularity", "mapping", "budget"), key))
        row.update(layers=18, saved=sum(v["saved"] for v in values), full=sum(v["full"] for v in values),
                   min_tail_fraction=min(v["fraction"] for v in values),
                   max_tail_fraction=max(v["fraction"] for v in values),
                   whole_call_layers=sum(v["whole_saved"] > 0 for v in values),
                   partial_saves_beyond_whole=sum(v["saved"] > v["whole_saved"] for v in values),
                   not_worse_than_raw=sum(v["not_worse_than_raw"] for v in values),
                   **{f"not_worse_than_uniform{b}": sum(v[f"not_worse_than_uniform{b}"] for v in values) for b in (5, 6, 8)})
        row["weighted_tail_fraction"] = row["saved"] / row["full"]
        if key[3] == "array":
            for precision in (128, 256):
                denominator = sum(v[f"main{precision}"] + v["full"] for v in values)
                row[f"weighted_main_tail{precision}_fraction"] = row["saved"] / denominator
        summary.append(row)
    audit = dict(status="pass", records=36, basis_cases=180, oracle_readouts=len(rows),
                 independent="raw IEEE words and cost-indexed dynamic programming",
                 input_npz_bytes=input_bytes, source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                 summaries=summary)
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with (args.directory / "readouts.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({key: value for key, value in audit.items() if key != "summaries"}))


if __name__ == "__main__":
    main()
