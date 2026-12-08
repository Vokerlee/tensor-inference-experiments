"""Independent tiny-instance oracle and current-grid checks for tie holds."""

from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import torch

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from winograd_input_encoding import scale_exponents

from tie_hold_reference_private_20261208 import greedy, held_updates, optimal_updates
from ltx_tie_hold_grid_import_private_20261208 import encode_pot


def scalar_updates(sequence):
    last, count = None, 0
    for value in sequence:
        if value:
            count += value != last
            last = value
    return count


def brute_optimum(values):
    choices = []
    for value in values:
        nearest = int(round(value))
        if nearest and value % 1 == 0.5:
            choices.append((int(np.floor(value)), int(np.ceil(value))))
        else:
            choices.append((nearest,))
    return min(scalar_updates(option) for option in product(*choices))


def main():
    root = Path.cwd()
    output = root / "results/ltx-tie-hold-audit-private-20261208"
    output.mkdir(exist_ok=False)
    paths = [root / "results" / name / "report.json" for name in (
        "ltx-tie-hold-private-20261208", "ltx-tie-hold-lastvalid-private-20261208")]
    reports = [json.loads(path.read_text()) for path in paths]
    assert all(report["status"] == "complete" and not report["experiments"]["dirty"] for report in reports)
    cases = 0
    for values in product((-1.5, -1, -.5, 0, .5, 1, 1.5, 2.5), repeat=4):
        normalized = np.array(values, np.float64)[:, None]
        codes = np.rint(normalized).astype(np.int16)
        expected = brute_optimum(values)
        assert optimal_updates(normalized, codes) == expected
        chosen = greedy(normalized, codes)
        assert int(held_updates(chosen).sum()) == scalar_updates(chosen[:, 0])
        np.testing.assert_array_equal((normalized - codes) ** 2, (normalized - chosen) ** 2)
        np.testing.assert_array_equal(chosen == 0, codes == 0)
        cases += 1
    # Independent framework comparison of POT range boundaries and signed rounding.
    words = np.arange(65536, dtype=np.uint16)
    words = words[(words & 0x7f80) != 0x7f80]
    values = (words.astype(np.uint32) << 16).view(np.float32).reshape(-1, 128)
    grid_checks = 0
    for width in (4, 6, 8):
        normalized, codes, exponent = encode_pot(values, width)
        tensor = torch.from_numpy(values)
        reference_exponent = scale_exponents(tensor.abs().amax(-1), width)
        np.testing.assert_array_equal(exponent, reference_exponent.numpy())
        decoded = torch.ldexp(tensor.double(), -reference_exponent[:, None])
        np.testing.assert_array_equal(normalized, decoded.numpy())
        np.testing.assert_array_equal(codes, decoded.round().short().numpy())
        grid_checks += codes.size
    complete_family_recounts = 0
    for report in reports:
        for width, totals in report["totals"].items():
            recount = Counter()
            for operator in report["operators"]:
                local = Counter()
                for family in operator["policies"][width]["families"]:
                    local.update({key: value for key, value in family.items()
                                  if key not in ("cfg_branch", "k_start", "token_start", "code_state_bytes")})
                    complete_family_recounts += 1
                assert dict(local) == operator["policies"][width]["totals"]
                recount.update(local)
            assert dict(recount) == totals
    # Numeric certificate deliberately has no receiving-error guarantee.
    source = np.array([.5, .5, 31.])
    original, alternate, weights = np.array([0., 0., 31.]), np.array([0., 1., 31.]), np.array([1., -1., 0.])
    assert np.sum((source - original) ** 2) == np.sum((source - alternate) ** 2) == .5
    assert float((original - source) @ weights) == 0 and float((alternate - source) @ weights) == -1
    fractions = {}
    for width, counts in reports[-1]["totals"].items():
        base = counts["baseline_multiplier_updates"]
        fractions[width] = dict(greedy_reduction_fraction=counts["incremental_multiplier_updates_avoided"] / base,
                                offline_maximum_reduction_fraction=counts["offline_maximum_updates_avoided"] / base,
                                total_value_greedy_fraction=counts["incremental_multiplier_updates_avoided"] / counts["values"])
    resources = []
    ops = Path(__file__).resolve().parent
    for job in ("ltx-tie-hold-private-20261208", "ltx-tie-hold-lastvalid-private-20261208"):
        state = json.loads((ops / (job + "-state.json")).read_text())
        assert state["status"] == "complete" and state["exit_code"] == 0
        profile = [json.loads(line) for line in (ops / (job + ".log")).read_text().splitlines() if line.startswith('{"phase":')][-1]
        events = {key: int(value) for key, value in (line.split() for line in profile["events"].splitlines())}
        assert not any(events.values())
        resources.append(dict(job=job, peak_bytes=int(profile["memory_peak"]), events=events))
    report = dict(status="complete", **source_provenance(root, ["winograd_input_encoding.py"]),
                  prototype_sha256=digest(Path(__file__)), parent_reports=[dict(path=str(path.relative_to(root)), sha256=digest(path)) for path in paths],
                  checks=dict(exhaustive_four_row_sequences=cases, finite_bf16_grid_values=grid_checks,
                              complete_family_recounts=complete_family_recounts, source_error_counterexample=True),
                  fractions=fractions, resources=resources,
                  caveats=["Offline DP knows future ties inside16 rows and is not a deployable live policy.",
                           "Event fractions apply to this sample and equal-cost multiplier-update model only; not a physical or universal energy bound.",
                           "Adjacent-only v1 is a weaker baseline. Last-valid v2 preserves held operands across zero bypass and is the final comparison."])
    save_report(output / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
