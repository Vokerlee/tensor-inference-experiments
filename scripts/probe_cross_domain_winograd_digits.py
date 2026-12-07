"""Screen source-digit spatial correction on48 frozen decoder operator inputs.

Reuse original producer-aligned source codes and compatible prepared filters.
Full-source work includes exact dyadic normalization and sparse transformed
HIGH controls. Sampled actual channel/filter pairs verify integer equality;
this is not full-network or physical energy evaluation. No tensor export.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from cross_domain_winograd_digits import action_frontier, paired
from constrained_winograd_weights import recover_spatial
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from producer_exact_winograd import reconcile_k
from producer_grid import quantize

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "cross_domain_winograd_digits.py",
    "compatible_integer_modes.py",
    "constrained_winograd_weights.py",
    "exact_dyadic_packing.py",
    "one_sided_post_precision.py",
    "winograd_precision_control.py",
    "producer_grid.py",
    "producer_exact_winograd.py",
    "producer_grid_winograd.py",
    "winograd_input_encoding.py",
    "winograd_error_observer.py",
    "frozen_spatial_inputs.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def verify_pairs(codes, transformed, channels):
    selected = np.unique(np.array([0, len(codes) - 1], np.int64))
    x = codes[selected][:, channels].reshape(-1, 4, 4)
    u = np.tile(transformed, (len(selected), 1, 1))
    q = recover_spatial(u)
    target = np.empty((len(x), 2, 2), np.int64)
    for p in range(2):
        for r in range(2):
            target[:, p, r] = np.sum(
                x[:, p : p + 3, r : r + 3].astype(np.int64) * q, axis=(1, 2)
            )
    identities = {}
    for bits in (6, 7, 8):
        actual = paired(x, u, bits=bits)
        np.testing.assert_array_equal(actual, target)
        identities[str(bits)] = array_identity(actual)
    return dict(
        sampled_windows=selected.tolist(),
        filters_per_window=len(channels),
        source_identity=array_identity(x),
        transformed_identity=array_identity(u),
        integer_output_identity=array_identity(target),
        hybrid_output_identities=identities,
        integer_values_checked_per_variant=target.size,
        scope="Original sampled channel/filter contributions, not a complete output-channel reduction or whole-model output.",
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--filters", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(a.parent.read_text())
    filters = json.loads(a.filters.read_text())
    assert parent["status"] == filters["status"] == "complete"
    assert parent["work_report_sha256"] == filters["work_report_sha256"]
    work = ROOT / parent["work_report"]
    assert digest(work) == parent["work_report_sha256"]
    a.output.resolve().relative_to(ROOT / "results")
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    report = dict(
        status="running",
        **provenance,
        scope=__doc__,
        parent_report_sha256=digest(a.parent),
        filter_report_sha256=digest(a.filters),
        work_report_sha256=digest(work),
        operators=[],
        limitations=[
            "All48 frozen SANA decoder operators/two old captures, not complete modified decoder trajectories.",
            "LOW6/7/8 controls retain one common encoded source/filter operator; no new activation calibration.",
            "Work assumes active N128 weight vectors; old dense action counts and source identities are checked.",
            "I16 spatial weights, INT64 reconstruction, dual representations and separate residual buffers are charged/proposed, not confirmed target support.",
            "Counts describe repeated local windows, not unique-pixel source traffic or a realizable SRAM schedule.",
            "Sparse/dense/CTZ alternatives are offline diagnostics, not products executed by a runtime selector.",
        ],
    )
    for identity, data, weight, _ in operators(ROOT, work):
        previous = parent["operators"][len(report["operators"])]
        assert all(previous[k] == v for k, v in identity.items())
        assert previous["weight_shape"] == list(weight.shape)
        grid = quantize(torch.from_numpy(data["patches"]), spatial=1, group=128, bits=8)
        aligned = reconcile_k(
            grid.windows(0, 4 * len(data["patches"]), tile=2, padding=0)
        )
        assert aligned.statistics == previous["source"]
        codes = aligned.codes.numpy()[:, : weight.shape[1]]
        exponents = aligned.exponents.numpy()
        groups = []
        for k, start in enumerate(range(0, weight.shape[1], 256)):
            source = codes[:, start : start + 256]
            old = [g for g in previous["groups"] if g["channel_start"] == start]
            assert all(g["source_codes"] == array_identity(source) for g in old)
            assert all(
                g["source_exponents"] == array_identity(exponents[:, k]) for g in old
            )
            frontier = action_frontier(source)
            original = frontier["baseline"][0]["work"]
            dense_vectors = (
                original["low_array_vectors"] + original["high_array_vectors"]
            )
            assert all(
                g["work"]["winograd"]["issued_vectors"] == dense_vectors for g in old
            )
            groups.append(
                dict(
                    channel_start=start,
                    channels=source.shape[1],
                    windows=len(source),
                    output_panels=len(old),
                    source_codes=array_identity(source),
                    source_exponents=array_identity(exponents[:, k]),
                    old_dense_vectors_per_panel=dense_vectors,
                    frontier=frontier,
                )
            )
        saved = next(o for o in filters["operators"] if o["layer"] == identity["layer"])
        assert saved["weight_fp32_sha256"] == identity["weight_fp32_sha256"]
        path = ROOT / saved["arrays"]
        assert digest(path) == saved["arrays_sha256"]
        with np.load(path, allow_pickle=False) as stored:
            channels = stored["channel_indices"]
            u = stored["compatible8_codes"]
            output_indices = stored["output_indices"]
        pair_check = verify_pairs(codes, u, channels)
        pair_check.update(
            prepared_filter_archive_sha256=digest(path),
            channel_indices_identity=array_identity(channels),
            output_indices_identity=array_identity(output_indices),
        )
        report["operators"].append(
            dict(
                **identity,
                weight_shape=list(weight.shape),
                source=aligned.statistics,
                source_groups=groups,
                pair_check=pair_check,
            )
        )
        save_report(a.output / "report.json", report)
        print(
            "CROSS_DOMAIN",
            len(report["operators"]),
            identity["capture"],
            identity["layer"],
            flush=True,
        )
    assert len(report["operators"]) == 48
    report.update(
        status="complete",
        host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(a.output / "report.json", report)


if __name__ == "__main__":
    main()
