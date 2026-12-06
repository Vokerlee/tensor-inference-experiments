"""Audit saved choices, dyadic bound scales and work counts without the policy.

This does not re-encode source tensors or run a network. Rational core tests
provide separate rounding/bound checks; this tool audits preserved evidence.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        ("audit_l1_alignment.py", "array_evidence_audit.py", "experiment_evidence.py"),
    )
    report = json.loads(args.source.read_text())
    assert report["status"] == "complete" and not report["experiments"]["dirty"]
    revision = report["experiments"]["commit"]
    for name, expected in report["source_sha256"].items():
        blob = subprocess.check_output(
            ["git", "show", f"{revision}:scripts/{name}"], cwd=ROOT
        )
        assert hashlib.sha256(blob).hexdigest() == expected
    assert digest(ROOT / report["source_report"]) == report["source_report_sha256"]
    windows = checked_choices = checked_bounds = 0
    for operator in report["operators"]:
        assert (
            digest(ROOT / operator["source_arrays"]) == operator["source_arrays_sha256"]
        )
        prior = ROOT / operator["prior_arrays"]
        assert digest(prior) == operator["prior_arrays_sha256"]
        with np.load(prior, allow_pickle=False) as archive:
            vectors = archive["digit_vectors"].copy()
        arrays = ROOT / operator["arrays"]
        assert digest(arrays) == operator["arrays_sha256"]
        with np.load(arrays, allow_pickle=False) as archive:
            header = archive["l1_headers"]
            energy = archive["encoded_source_energy"]
            errors = archive["alignment_sse"]
            bounds = archive["bounds_q32"]
            choices = archive["choices"]
        assert header.dtype == np.uint16 and not np.any(header >> 13)
        logarithm = (header >> 9) & 15
        assert np.all((logarithm == 15) | ((logarithm >= 6) & (logarithm <= 13)))
        exponent = (header & 511).astype(np.int32)
        exponent[exponent >= 256] -= 512
        assert np.all((exponent >= -139) & (exponent <= 122))
        live = logarithm != 15
        anchor = np.where(live, exponent, -1000).max(-1)
        anchor = np.where(live.any(-1), anchor, 0)
        assert energy.shape == anchor.shape and energy.size == operator["windows"]
        assert bounds.shape == (len(report["modes"]), 7, *energy.shape, 2)
        assert bounds.dtype == np.uint64 and choices.dtype == np.int8
        scale = 2 * anchor - 32
        low = np.ldexp(bounds[..., 0].astype(np.float64), scale)
        upper = np.ldexp(bounds[..., 1].astype(np.float64), scale)
        assert np.all(low <= energy * (1 + 1e-14))
        assert np.all(errors[None] <= upper * (1 + 1e-13))
        assert errors.shape == vectors.shape == (7, *energy.shape)
        assert np.isfinite(errors).all() and np.all(errors >= 0)
        checked_bounds += int(np.prod(bounds.shape[:-1]))
        windows += energy.size
        coordinates = np.indices(energy.shape)
        for m, mode in enumerate(report["modes"]):
            for t, p in enumerate(report["tolerance_bits"]):
                allowed = bounds[m, ..., 1] <= (bounds[m, ..., 0] >> np.uint64(2 * p))
                available = allowed.any(0)
                expected = np.where(available, allowed.argmax(0), -1).astype(np.int8)
                np.testing.assert_array_equal(expected, choices[m, t])
                selected = (expected.clip(0), *coordinates)
                error = errors[selected][available]
                assert np.all(
                    error <= energy[available] * 2.0 ** (-2 * p) * (1 + 1e-12)
                )
                row = next(
                    s
                    for s in operator["selections"]
                    if s["mode"] == mode and s["tolerance_bits"] == p
                )
                assert row["eligible_windows"] == int(available.sum())
                assert row["unavailable_windows"] == int((~available).sum())
                assert row["eligible_source_vectors"] == int(
                    vectors[selected][available].sum()
                )
                assert row["same_eligible_h6_vectors"] == int(
                    vectors[6][available].sum()
                )
                assert row["eligible_alignment_sse"] == float(error.sum())
                assert row["eligible_encoded_source_energy"] == float(
                    energy[available].sum()
                )
                assert row["headroom_histogram"] == {
                    str(h): int(np.count_nonzero(expected == h)) for h in range(-1, 7)
                }
                checked_choices += expected.size
    destination = args.output.resolve()
    destination.relative_to(ROOT / "results")
    destination.mkdir(parents=True, exist_ok=False)
    save_report(
        destination / "report.json",
        dict(
            status="complete",
            **provenance,
            source_report=str(args.source.resolve().relative_to(ROOT)),
            source_report_sha256=digest(args.source),
            windows_checked=windows,
            choices_checked=checked_choices,
            bounds_checked=checked_bounds,
            limitations=[
                "Saved-evidence audit only; source encoding, header generation and full-network effects are not independently replayed. Source hashes are checked against the executed immutable Git revision, not the current working tree."
            ],
        ),
    )


if __name__ == "__main__":
    main()
