"""Independently check recorded conditional moments and full output errors."""

from collections import defaultdict
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def key(history):
    return tuple(tuple(F(x) for x in state) for state in history)


def subset_equal(earlier, latest):
    if isinstance(earlier, dict):
        return all(k in latest and subset_equal(v, latest[k]) for k, v in earlier.items())
    if isinstance(earlier, list):
        return len(earlier) == len(latest) and all(
            subset_equal(a, b) for a, b in zip(earlier, latest, strict=True)
        )
    return earlier == latest


def audit_report(report):
    counts = dict(records=0, layers=0, decisions=0, outcomes=0)
    for experiment in report["experiments"]:
        counts["records"] += 1
        previous = {(): dict(state=experiment["initial"], ledger="0")}
        for step, layer in zip(experiment["steps"], experiment["layers"], strict=True):
            counts["layers"] += 1
            query, reference = tuple(map(F, step["query"])), tuple(map(F, layer["reference"]))
            decisions = {key(d["history"]): d for d in layer["decisions"]}
            assert len(decisions) == len(layer["decisions"])
            grouped = defaultdict(list)
            post_mse, pre_mse, probability = F(0), F(0), F(0)
            for outcome in layer["outcomes"]:
                counts["outcomes"] += 1
                history = key(outcome["history"])
                state, weight = tuple(map(F, outcome["state"])), F(outcome["probability"])
                assert history[-1] == state and weight > 0
                grouped[history[:-1]].append((state, weight))
                error = sum(q * (s - r) for q, s, r in zip(query, state, reference, strict=True))
                post_mse += weight * error**2
                probability += weight
            assert probability == 1 and post_mse == F(layer["post_write_mse"])
            assert set(grouped) == set(decisions)
            for history, decision in decisions.items():
                counts["decisions"] += 1
                updated = tuple(map(F, decision["updated"]))
                prior = previous[history]
                expected_update = tuple(
                    F(a) * F(x) + F(u)
                    for a, x, u in zip(step["diagonal"], prior["state"], step["update"], strict=True)
                )
                assert updated == expected_update
                assert F(decision["inherited"]) == F(step["rho"])**2 * F(prior["ledger"])
                spacing = F(decision["spacing"])
                weight = F(decision["probability"])
                branches = grouped[history]
                assert sum(p for _, p in branches) == weight
                error = sum(q * (s - r) for q, s, r in zip(query, updated, reference, strict=True))
                pre_mse += weight * error**2
                for i in range(len(updated)):
                    mean = sum(p * (s[i] - updated[i]) for s, p in branches) / weight
                    variance = sum(p * (s[i] - updated[i])**2 for s, p in branches) / weight
                    assert mean == 0
                    assert variance == F(decision["coordinate_variances"][i])
                    assert variance <= spacing**2 / 4
                    for j in range(i):
                        assert sum(p * (s[i] - updated[i]) * (s[j] - updated[j])
                                   for s, p in branches) == 0
                if spacing:
                    limit = 2 ** (decision["bits"] - 1) - 1
                    for state, _ in branches:
                        assert all((s / spacing).denominator == 1 and abs(s / spacing) <= limit
                                   for s in state)
                else:
                    assert all(s == updated for s, _ in branches)
                noise = max(map(F, decision["coordinate_variances"]))
                assert F(decision["ledger"]) == F(decision["inherited"]) + noise
            assert pre_mse == F(layer["pre_write_mse"])
            if experiment["policy"] in ("lookahead", "diagonal"):
                assert all(d["feasible"] for d in decisions.values())
                assert pre_mse <= F(layer["tolerance"])
                assert post_mse <= F(layer["tolerance"])
            previous = {key(outcome["history"]): outcome for outcome in layer["outcomes"]}
    for row in report["illustrative_cost_gate"]:
        width, head, chunk = row["width"], row["head_width"], row["chunk"]
        assert row["state_elements_per_layer"] == width * head
        assert row["state_macs_per_token"] == 3 * width * head
        assert F(row["state_mac_share_with_ffn"]) == F(3 * head, 12 * width + 3 * head)
        assert F(row["fp32_boundary_read_write_bytes_per_token"]) == F(8 * width * head, chunk)
    return counts


def main():
    directory = Path(__file__).resolve().parent
    manifest = json.loads((directory / "manifest.json").read_text())
    with ZipFile(directory / manifest["archive"]) as archive:
        assert set(archive.namelist()) == set(manifest["members"])
        for name, metadata in manifest["members"].items():
            data = archive.read(name)
            assert len(data) == metadata["bytes"]
            assert hashlib.sha256(data).hexdigest() == metadata["sha256"]
        reports = {name: json.loads(archive.read(name)) for name in manifest["reports"]}
    latest = reports[manifest["latest"]]
    final_map = {(r["forgetting"], r["final_tolerance"], r["policy"]): r
                 for r in latest["experiments"]}
    counts = {}
    for name, report in reports.items():
        counts[name] = audit_report(report)
        for record in report["experiments"]:
            identity = (record["forgetting"], record.get("final_tolerance", "1/64"), record["policy"])
            assert subset_equal(record, final_map[identity])
    print(json.dumps(dict(status="complete", counts=counts,
                          all_prior_numeric_fields_preserved=True)))


if __name__ == "__main__":
    main()
