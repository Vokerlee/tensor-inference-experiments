"""Local captured-GRN arithmetic, early representation and zero-mask controls.

No network forward or receiving matrix product is performed. Original runtime
statistics are preserved; early compression changes values before normalization.
This tests a producer-placement hypothesis, not a complete inference policy or
hardware schedule. Ranges/budgets use only each current source block.
"""

import argparse
import inspect
import json
from pathlib import Path
import resource

import numpy as np
from timm.layers.grn import GlobalResponseNorm
import torch

from array_evidence_audit import array_identity, digest, round_bf16
from experiment_evidence import save_report, source_provenance
from profile_spatial_source_packets import dense_stream_bytes, price_call
from spatial_energy_budget import select_energy_budget
from spatial_norm_transport import basis, constant
from spatial_precision import dequantize, join_tiles, split_tiles


ROOT = Path(__file__).resolve().parents[1]


def error(values, reference):
    difference = values.astype(np.float64) - reference.astype(np.float64)
    energy = float(np.square(reference.astype(np.float64)).sum())
    squared = float(np.square(difference).sum())
    return dict(
        relative_l2=float(np.sqrt(squared / energy)) if energy else None,
        squared_error=squared,
        reference_energy=energy,
        maximum_absolute_error=float(np.abs(difference).max()),
        bit_identical=values.dtype == reference.dtype
        and values.tobytes() == reference.tobytes(),
    )


def transport(values, gamma, beta, normalized_g, *, collapsed=False):
    """Framework-like ordered arithmetic or explicit reassociated affine control."""
    v = torch.from_numpy(values)
    n = torch.from_numpy(normalized_g)
    g, b = torch.from_numpy(gamma), torch.from_numpy(beta)
    u = torch.from_numpy(constant(values.shape, dtype=values.dtype))
    if collapsed:
        return (v * (1 + g * n) + u * b).numpy()
    return (v + torch.addcmul(u * b, g, v * n)).numpy()


def run(capture, output):
    parent = json.loads(capture.read_text())
    assert (
        parent["status"] == "complete"
        and parent["native_hooked_unhooked_byte_identical"]
    )
    assert len(parent["calls"]) == 18
    rows = []
    for call in parent["calls"]:
        path = ROOT / call["arrays"]
        path.resolve().relative_to(ROOT)
        assert digest(path) == call["arrays_sha256"]
        with np.load(path, allow_pickle=False) as arrays:
            x, gamma, beta, g, n = (
                arrays[k]
                for k in ("source", "gamma", "beta", "original_g", "original_n")
            )
        layer = GlobalResponseNorm(x.shape[-1], eps=call["eps"])
        layer.weight.copy_(torch.from_numpy(gamma))
        layer.bias.copy_(torch.from_numpy(beta))
        native = layer(torch.from_numpy(x)).numpy()
        assert array_identity(x) == call["source_identity"]
        assert array_identity(native) == call["native_output_identity"]
        original_g = torch.from_numpy(x).norm(p=2, dim=(1, 2), keepdim=True).numpy()
        assert g.tobytes() == original_g.tobytes()
        assert (
            n.tobytes()
            == (
                torch.from_numpy(g)
                / (torch.from_numpy(g).mean(-1, keepdim=True) + call["eps"])
            )
            .numpy()
            .tobytes()
        )
        v, target = basis(x), basis(native)
        gain = 1 + gamma.astype(np.float64) * n.astype(np.float64)
        ones = constant(x.shape)
        reference64 = x.astype(np.float64) * gain + beta
        moved64 = (
            basis(x.astype(np.float64)) * gain
            + constant(x.shape, dtype=np.float64) * beta
        )
        real_identity = error(moved64, basis(reference64))
        norm64 = np.sqrt(np.square(x.astype(np.float64)).sum((1, 2)))
        basis_norm64 = np.sqrt(np.square(basis(x.astype(np.float64))).sum((1, 2)))
        unquantized = transport(v, gamma, beta, n)
        collapsed = transport(v, gamma, beta, n, collapsed=True)
        naive_bias = (
            v
            + torch.addcmul(
                torch.from_numpy(beta),
                torch.from_numpy(gamma),
                torch.from_numpy(v) * torch.from_numpy(n),
            ).numpy()
        )
        changed_g = torch.from_numpy(v).norm(p=2, dim=(1, 2), keepdim=True)
        changed_n = (
            changed_g / (changed_g.mean(-1, keepdim=True) + call["eps"])
        ).numpy()
        h, w, k = x.shape[1:]
        fixed8 = dequantize(v, 8)
        blocks, hh, ww = split_tiles(x[0], 4)
        candidates = dict(
            raw_bf16=round_bf16(x),
            raw5=dequantize(x, 5),
            raw6=dequantize(x, 6),
            raw8=dequantize(x, 8),
            basis_bf16=round_bf16(v),
            basis8=fixed8,
        )
        selections = {}
        for tolerance in (4, 6):
            selected = select_energy_budget(
                blocks, tolerance_bits=tolerance, allocator="joint"
            )
            stored = fixed8.copy()
            if len(blocks):
                stored[0, :hh, :ww] = join_tiles(selected.values, hh, ww)
            name = f"basis-joint-t{tolerance}"
            candidates[name], selections[name] = stored, selected
        statistics = dict(gain=gain, preserved_g=g, preserved_n=n)
        cases = []
        for name, stored in candidates.items():
            is_basis = name.startswith("basis")
            if is_basis:
                changed = transport(stored, gamma, beta, n)
                original_domain = basis(changed, inverse=True)
                representation_reference = v
            else:
                t = torch.from_numpy(stored)
                original_domain = (
                    t
                    + torch.addcmul(
                        torch.from_numpy(beta),
                        torch.from_numpy(gamma),
                        t * torch.from_numpy(n),
                    )
                ).numpy()
                changed = basis(original_domain)
                representation_reference = x
            metrics = error(original_domain, native)
            delta = stored.astype(np.float64) - representation_reference.astype(
                np.float64
            )
            predicted = delta * gain
            statistics[name + "-row_error_squared"] = np.square(
                original_domain.astype(np.float64) - native.astype(np.float64)
            ).sum(-1)
            statistics[name + "-channel_error_squared"] = np.square(
                original_domain.astype(np.float64) - native.astype(np.float64)
            ).sum((0, 1, 2))
            metrics["representation_error"] = error(stored, representation_reference)
            metrics["affine_quantization_error_norm"] = float(np.linalg.norm(predicted))
            metrics["gain_max_absolute"] = float(np.abs(gain).max())
            metrics["reconstructed_output_identity"] = array_identity(original_domain)
            omitted = survived = 0
            if name in selections:
                selected = selections[name]
                widths = selected.widths
                changed_blocks = split_tiles(changed[0], 4)[0].reshape(
                    len(blocks), 16, k
                )
                missing = widths == 0
                omitted = int(missing.sum())
                survived = int(
                    np.count_nonzero(missing & ~np.any(changed_blocks != 0, axis=-1))
                )
                assert survived == omitted
                packet = price_call(dict(shape=[h, w, k, 128]), widths, 4)
                storage = packet["packed_source_bytes"]
                for key in ("widths", "lower_norm", "upper_error", "unit_exponent"):
                    statistics[name + "-" + key] = getattr(selected, key)
                for key in (
                    "errors",
                    "costs",
                    "valid",
                    "low_modes",
                    "high_modes",
                    "low_prices",
                    "high_prices",
                    "evaluations",
                    "positive_evaluations",
                    "boundary_accepted",
                ):
                    statistics[name + "-joint-" + key] = getattr(selected.joint, key)
            elif name.endswith("bf16"):
                storage = x.size * 2
            else:
                storage = dense_stream_bytes(h * w, k, int(name[-1]))
            cases.append(
                dict(
                    case=name,
                    storage_bytes=storage,
                    preserved_statistic_bytes=g.nbytes,
                    omitted_rows=omitted,
                    omitted_rows_remain_zero_after_grn=survived,
                    source_rows=h * w,
                    metrics=metrics,
                )
            )
        path = output / (call["layer"] + ".npz")
        np.savez_compressed(path, **statistics)
        row = dict(
            layer=call["layer"],
            shape=call["shape"],
            eps=call["eps"],
            arrays=str(path.relative_to(ROOT)),
            arrays_sha256=digest(path),
            real_affine_transport=real_identity,
            real_channel_norm_invariance=error(basis_norm64, norm64),
            ordered_unquantized=error(unquantized, target),
            collapsed_unquantized=error(collapsed, target),
            recomputed_unquantized=error(transport(v, gamma, beta, changed_n), target),
            naive_bias_control=error(naive_bias, target),
            cases=cases,
        )
        rows.append(row)
        print(
            call["layer"],
            "ordered error",
            row["ordered_unquantized"]["relative_l2"],
            [
                (
                    c["case"],
                    c["storage_bytes"],
                    c["omitted_rows"],
                    c["metrics"]["relative_l2"],
                )
                for c in cases
            ],
            flush=True,
        )
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "spatial_norm_transport.py",
            "spatial_precision.py",
            "spatial_energy_budget.py",
            "spatial_joint_modes.py",
            "bounded_row_order.py",
            "profile_spatial_source_packets.py",
            "spatial_source_packet.py",
            "shared_zero_cohorts.py",
            "integer_packet_budget.py",
            "integer_precision_budget.py",
            "linear_pair_storage.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    torch.set_num_threads(2)
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    rows = run(args.capture, output)
    save_report(
        output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            parent=dict(
                report=str(args.capture.resolve().relative_to(ROOT)),
                sha256=digest(args.capture),
            ),
            framework=dict(
                torch=torch.__version__,
                grn_implementation_sha256=digest(
                    Path(inspect.getsourcefile(GlobalResponseNorm))
                ),
            ),
            calls=rows,
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            limitations=[
                "One previously used native image,18 local operators, not a changed full-model trajectory or task-quality result",
                "Original current-input GRN statistics are retained; after-lossy recomputation is a distinct policy",
                "Native output identities are reproduced with the pinned installed framework; NumPy basis arithmetic need not be bit identical",
                "Input-independent gain/bias transport is known linear algebra; no novelty or hardware throughput/energy claim",
                "Pre-GRN compression certificates concern the pre-GRN fine8 source only, not post-normalization or network error",
                "Preserved zero detail rows can avoid later work only with a real packed consumer and bias-aware mask ISA",
                "Storage includes selected format metadata but not complete encoder scratch, line buffers, bank ports, producer order or inverse costs",
                "The matrix input still needs its own defined representation/rescale after channel gains; no extra receiver product is used for control",
            ],
        ),
    )


if __name__ == "__main__":
    main()
