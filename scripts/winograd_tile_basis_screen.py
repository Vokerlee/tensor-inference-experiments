"""Screen a shared tile-basis mask on saved adjacent SANA Winograd regions.

Each captured 6x6 patch supplies four adjacent F2 tiles for one 4x4 output
region. A two-by-two orthogonal Haar acts on the tile axis, independently of
the sixteen Winograd coordinates. This is a source-domain opportunity screen:
no quantized receiver, runtime controller or network-quality claim is made.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def haar_tiles(values):
    """Orthogonal involution on the four ordered tile rows [00,01,10,11]."""
    if values.ndim != 4 or values.shape[1] != 4 or min(values.shape) < 1:
        raise ValueError("[region,four tiles,coordinates,channel] required")
    a, b, c, d = (values[:, index] for index in range(4))
    return np.stack(
        (
            (a + b + c + d) / 2,
            (a - b + c - d) / 2,
            (a + b - c - d) / 2,
            (a - b - c + d) / 2,
        ),
        axis=1,
    )


def f2_sources(patches):
    """Explicit dyadic F2 input graph on genuinely adjacent 4x4 windows."""
    patches = np.asarray(patches, dtype=np.float64)
    if (
        patches.ndim != 4
        or patches.shape[-2:] != (6, 6)
        or not np.isfinite(patches).all()
    ):
        raise ValueError("finite NCHW six-by-six source patches required")
    tile = np.stack(
        [patches[..., y : y + 4, x : x + 4] for y in (0, 2) for x in (0, 2)], axis=1
    )
    v = np.stack(
        (
            tile[..., 0, :] - tile[..., 2, :],
            tile[..., 1, :] + tile[..., 2, :],
            tile[..., 2, :] - tile[..., 1, :],
            tile[..., 1, :] - tile[..., 3, :],
        ),
        axis=-2,
    )
    v = np.stack(
        (
            v[..., 0] - v[..., 2],
            v[..., 1] + v[..., 2],
            v[..., 2] - v[..., 1],
            v[..., 1] - v[..., 3],
        ),
        axis=-1,
    )
    return v.reshape(*v.shape[:3], 16).transpose(0, 1, 3, 2)


def output_tile_energy(reference):
    """Detail energy of a linear receiver from its already captured output.

    Uniform per-channel bias cancels in detail rows; DC is always protected.
    This diagnostic uses output information unavailable to a cheap runtime
    source selector. It assumes a plain linear convolution over the region.
    """
    reference = np.asarray(reference, dtype=np.float64)
    if (
        reference.ndim != 4
        or reference.shape[-2:] != (4, 4)
        or not np.isfinite(reference).all()
    ):
        raise ValueError("finite NCHW four-by-four linear outputs required")
    tiles = np.stack(
        [
            reference[..., y : y + 2, x : x + 2]
            .reshape(*reference.shape[:2], 4)
            .transpose(0, 2, 1)
            for y in (0, 2)
            for x in (0, 2)
        ],
        axis=1,
    )
    return np.square(haar_tiles(tiles)).sum((2, 3))


def screen(patches, tolerance_bits, reference=None):
    source = f2_sources(patches)
    basis = haar_tiles(source)
    # T is a tile-basis row, P is a Winograd coordinate; both have independent
    # meanings. The selected T mask is common to every P and physical K group.
    energy = np.square(basis).sum((2, 3))
    groups = (basis.shape[-1] + 255) // 256
    grouped = np.pad(basis, ((0, 0), (0, 0), (0, 0), (0, (-basis.shape[-1]) % 256)))
    grouped = grouped.reshape(*basis.shape[:3], groups, 256)
    active = np.any(grouped != 0, axis=-1)
    original = np.pad(source, ((0, 0), (0, 0), (0, 0), (0, (-source.shape[-1]) % 256)))
    direct_active = np.any(
        original.reshape(*source.shape[:3], groups, 256) != 0, axis=-1
    )
    masks = np.array(
        [[False, *[bool(mask & (1 << k)) for k in range(3)]] for mask in range(8)]
    )
    losses = energy @ masks.T
    saved = active.sum((2, 3)) @ masks.T.astype(np.int64)
    total_energy = energy.sum(1)
    domains = [("source", energy)]
    if reference is not None:
        output_energy = output_tile_energy(reference)
        if len(output_energy) != len(basis):
            raise ValueError("source/output region count differs")
        domains.append(("output_oracle", output_energy))
    selected = np.zeros((len(basis), len(tolerance_bits) * len(domains)), np.uint8)
    rows = []
    for domain, domain_energy in domains:
        for exponent in tolerance_bits:
            column = len(rows)
            domain_losses = domain_energy @ masks.T
            budget = np.ldexp(domain_energy.sum(1), -exponent)
            for region in range(len(basis)):
                feasible = np.flatnonzero(domain_losses[region] <= budget[region])
                # Only eight possibilities: this exact offline opportunity oracle
                # is not offered as a hardware decision implementation.
                selected[region, column] = min(
                    feasible,
                    key=lambda mode: (
                        -int(saved[region, mode]),
                        -int(masks[mode].sum()),
                        float(domain_losses[region, mode]),
                        int(mode),
                    ),
                )
            chosen = masks[selected[:, column]]
            retained = 4 - chosen.sum(1)
            source_error = losses[np.arange(len(basis)), selected[:, column]]
            rows.append(
                dict(
                    decision_domain=domain,
                    tolerance_bits=exponent,
                    squared_source_error=float(source_error.sum()),
                    source_energy=float(total_energy.sum()),
                    baseline_nonzero_k256_vectors=int(direct_active.sum()),
                    basis_nonzero_k256_vectors_before_omission=int(active.sum()),
                    basis_nonzero_k256_vectors_after_omission=int(
                        (active * ~chosen[:, :, None, None]).sum()
                    ),
                    regions=len(basis),
                    retained_tile_rows_histogram=np.bincount(
                        retained, minlength=5
                    ).tolist(),
                    input_haar_scalar_additions=8 * 16 * len(basis) * basis.shape[-1],
                    baseline_inverse_n128_vector_additions=96 * len(basis),
                    inverse_after_shared_mask_n128_vector_additions=int(
                        24 * retained.sum() + 32 * len(basis)
                    ),
                    dense_unpruned_inverse_before_haar_n128_vector_additions=224
                    * len(basis),
                    accounting_scope="one N128 panel, before natural-zero inverse simplification; scalar half scaling extra",
                )
            )
            if reference is not None:
                rows[-1].update(
                    squared_receiver_error=float(
                        (output_energy @ masks.T)[
                            np.arange(len(basis)), selected[:, column]
                        ].sum()
                    ),
                    receiver_energy=float(output_energy.sum()),
                    receiver_error_scope="Real linear shared-mask identity applied to saved FP64 outputs, not a new executed receiver or full-network inference",
                )
    return rows, dict(
        row_energy=energy,
        active_k_groups=active,
        direct_active_k_groups=direct_active,
        masks=masks,
        selected_mask=selected,
        **({"output_row_energy": output_energy} if reference is not None else {}),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, nargs="+", required=True)
    parser.add_argument("--tolerance-bits", type=int, nargs="+", default=[4, 6, 8, 10])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        not args.tolerance_bits
        or len(set(args.tolerance_bits)) != len(args.tolerance_bits)
        or any(t < 1 or t > 30 for t in args.tolerance_bits)
    ):
        parser.error("unique positive budget exponents up to30 required")
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        tolerance_bits=args.tolerance_bits,
        captures=[],
        operators=[],
        limitations=[
            "Exact enumeration is an offline source-domain opportunity oracle, not the deployed runtime selector",
            "Unquantized dyadic sources; no INT8 numerical or source-encoding compatibility result",
            "Source Frobenius energy does not bound receiving/inverse error or generation quality",
            "Output oracle reads existing FP64 references and is unavailable to a source-only runtime selector; it assumes a plain linear convolution and uniform channel bias",
            "Shared omission and basis transforms are established ingredients, not a novelty conclusion",
            "Add counts omit natural-zero inverse simplification; half scaling, buffers, sorting, weights, ports and target energy are unpriced",
            "Only captured adjacent regions; no extrapolation to full-model energy or independent quality samples",
        ],
    )
    save_report(args.output / "report.json", report)
    for capture_index, path in enumerate(args.capture):
        capture = json.loads(path.read_text())
        assert (
            capture["status"] == "complete"
            and capture["kind"] == "sana-common-output-winograd-selection-probe"
        )
        report["captures"].append(
            dict(report=str(path.resolve().relative_to(ROOT)), sha256=digest(path))
        )
        for index, operator in enumerate(capture["operators"]):
            source_path = path.parent / operator["arrays"]
            assert digest(source_path) == operator["arrays_sha256"]
            with np.load(source_path, allow_pickle=False) as arrays:
                patches = arrays["patches"]
                reference = arrays["reference_fp64"]
            rows, arrays = screen(patches, args.tolerance_bits, reference)
            target = args.output / f"capture{capture_index}-operator{index:02d}.npz"
            np.savez_compressed(target, **arrays)
            report["operators"].append(
                dict(
                    capture=capture_index,
                    layer=operator["layer"],
                    source_shape=list(patches.shape),
                    output_shape=list(reference.shape),
                    source_sha256=operator["arrays_sha256"],
                    rows=rows,
                    arrays=str(target.relative_to(ROOT)),
                    arrays_sha256=digest(target),
                )
            )
            print(
                capture_index,
                operator["layer"],
                "adjacent tile-basis screen complete",
                flush=True,
            )
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
