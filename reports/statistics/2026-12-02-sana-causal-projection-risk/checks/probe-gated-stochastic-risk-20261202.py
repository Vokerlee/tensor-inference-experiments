"""Private falsification of a causal local projection-risk policy.

All extra matrix products are diagnostic references, never policy inputs.
Bounds are prospective pre-store local bounds under independent rounding, not
whole-network certificates. Captured rows are a small discovery sample.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent
GROUP = 256
PANEL = 128
ALPHA = 2.0**-10
EPSILONS = (0.01, 0.02, 0.05, 0.10)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_arrays(root, record):
    path = root / record["arrays"]
    assert digest(path) == record["arrays_sha256"]
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def pot_steps(values, axis):
    maximum = np.max(np.abs(values), axis=axis)
    ratio = maximum / 127.0
    mantissa, exponent = np.frexp(ratio)
    exponent = exponent - (mantissa == 0.5)
    steps = np.where(maximum > 0, np.ldexp(np.ones_like(ratio), exponent), 1.0)
    assert np.all(maximum <= steps * 127)
    return steps, maximum > 0


def prepare_weights(weight):
    original = weight.T.astype(np.float64)
    k, n = original.shape
    result = np.empty_like(original)
    norms = np.zeros(((k + GROUP - 1) // GROUP, (n + PANEL - 1) // PANEL))
    exponents = np.empty_like(norms, dtype=np.int16)
    for ki, start in enumerate(range(0, k, GROUP)):
        for ni, left in enumerate(range(0, n, PANEL)):
            block = original[start : start + GROUP, left : left + PANEL]
            step, _ = pot_steps(block, axis=None)
            codes = np.rint(block / step)
            assert np.max(np.abs(codes)) <= 127
            reconstructed = codes * step
            result[start : start + GROUP, left : left + PANEL] = reconstructed
            norms[ki, ni] = np.square(reconstructed).sum()
            exponents[ki, ni] = int(np.frexp(step)[1] - 1)
    frobenius = np.square(result).sum()
    norm_product = np.abs(result).sum(axis=0).max() * np.abs(result).sum(axis=1).max()
    # Conservative numerical padding for this exploratory FP64 computation;
    # a strict deployed finite-arithmetic certificate is a separate obligation.
    spectral_upper = min(frobenius, norm_product) * (1 + 1e-10)
    return result, norms * (1 + 1e-10), spectral_upper, exponents


def activation_grid(source):
    scales = np.empty((len(source), (source.shape[1] + GROUP - 1) // GROUP))
    active = np.empty_like(scales, dtype=bool)
    for ki, start in enumerate(range(0, source.shape[1], GROUP)):
        scales[:, ki], active[:, ki] = pot_steps(
            source[:, start : start + GROUP], axis=1
        )
    expanded = np.repeat(scales, GROUP, axis=1)[:, : source.shape[1]]
    proxy = np.square(scales) / 4 * active
    return expanded, proxy


def risk_bounds(proxy, gate, norms, spectral_upper, k, use_panels):
    gate = gate.reshape(-1)
    maxima = np.array(
        [
            np.max(np.square(gate[left : left + PANEL]))
            for left in range(0, len(gate), PANEL)
        ]
    )
    if not use_panels:
        maxima[:] = maxima.max()
    current_trace = norms @ maxima
    v = proxy @ current_trace
    l = proxy.max(axis=1) * maxima.max() * spectral_upper
    q = 2 * v + 3 * l * np.log(1 / ALPHA)
    bias2 = k * l / 2.0**32
    finite_q = (1 + 1 / 16) * q + 17 * bias2
    return q, finite_q, v, l, bias2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=8)
    args = parser.parse_args()
    capture = json.loads((args.capture / "report.json").read_text())
    assert (
        capture["status"] == "complete"
        and capture["read_only_capture_matches_native_bytes"]
    )
    args.output.mkdir(exist_ok=False)
    report = {
        "status": "running",
        "scope": __doc__,
        "source_sha256": digest(Path(__file__)),
        "capture_report_sha256": digest(args.capture / "report.json"),
        "settings": {
            "k_group": GROUP,
            "n_panel": PANEL,
            "alpha": ALPHA,
            "epsilons": EPSILONS,
            "draws": args.draws,
            "seed": 830291,
            "finite_rng_bits": 16,
        },
        "limitations": [
            "Local pre-store contribution only; no task-quality guarantee",
            "All diagnostic GEMMs are excluded from deployed policy",
            "FP64 padded norm metadata is prospective, not a fully audited hardware interval certificate",
            "PRNG streams do not prove mathematical independence",
            "Fixed W8 baseline preparation is not activation calibration",
            "Discovery rows do not establish probability-alpha failure rates",
            "INT8 K256 mode is proposed target support; no target cycle or energy result",
        ],
        "calls": [],
        "weights": [],
    }
    path = args.output / "report.json"

    def save():
        path.write_text(json.dumps(report, indent=2) + "\n")

    save()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    generator = torch.Generator(device="cuda").manual_seed(report["settings"]["seed"])
    prepared = {}
    try:
        for record in capture["weights"]:
            weight = read_arrays(args.capture, record)["weight"]
            grid, norms, bound, exponents = prepare_weights(weight)
            block = record["block"]
            prepared[block] = (torch.from_numpy(grid).cuda(), norms, bound)
            np.savez_compressed(
                args.output / f"weight{block:02d}-metadata.npz",
                panel_frobenius_squared=norms,
                pot_exponents=exponents,
                spectral_squared_upper=bound,
            )
            report["weights"].append(
                {
                    "block": block,
                    "spectral_squared_upper": float(bound),
                    "metadata_bytes_fp32": int(4 * (norms.size + 1)),
                    "k": grid.shape[0],
                    "n": grid.shape[1],
                }
            )
        for call_index, call in enumerate(capture["calls"]):
            arrays = read_arrays(args.capture, call)
            source = arrays["source_rows"].astype(np.float64)
            gate = arrays["gate"].astype(np.float64)
            assert gate.shape[0] == 1, "this discovery probe expects one actual batch"
            gate = gate[0]
            residual2 = np.square(arrays["skip_rows"].astype(np.float64)).sum(axis=1)
            expanded, proxy = activation_grid(source)
            weights, norms, upper = prepared[call["block"]]
            source_gpu = torch.from_numpy(source).cuda()
            scale_gpu = torch.from_numpy(expanded).cuda()
            gate_gpu = torch.from_numpy(gate).cuda()
            grid_coordinates = source_gpu / scale_gpu
            lower = torch.floor(grid_coordinates)
            fraction = grid_coordinates - lower
            reference = source_gpu @ weights
            rne = torch.round(grid_coordinates) * scale_gpu
            rne_error = (
                (((rne @ weights - reference) * gate_gpu).square().sum(dim=1))
                .cpu()
                .numpy()
            )
            trials = []
            for _ in range(args.draws):
                threshold = torch.round(fraction * 65536).to(torch.int64)
                random = torch.randint(
                    0, 65536, fraction.shape, generator=generator, device="cuda"
                )
                rounded = (lower + (random < threshold)) * scale_gpu
                trials.append(
                    (((rounded @ weights - reference) * gate_gpu).square().sum(dim=1))
                    .cpu()
                    .numpy()
                )
            trials = np.asarray(trials)
            outputs = {
                "residual_squared": residual2,
                "rne_gated_error_squared": rne_error,
                "sr16_gated_error_squared": trials,
                "source_proxy": proxy,
            }
            policies = []
            for use_panels in (True, False):
                q, q16, v, l, bias2 = risk_bounds(
                    proxy, gate, norms, upper, source.shape[1], use_panels
                )
                label = "panel_gate" if use_panels else "global_gate"
                outputs.update(
                    {
                        f"{label}_ideal_bound_squared": q,
                        f"{label}_sr16_bound_squared": q16,
                        f"{label}_trace_upper": v,
                        f"{label}_spectral_upper": l,
                        f"{label}_bias_upper_squared": bias2,
                    }
                )
                for epsilon in EPSILONS:
                    budget = epsilon**2 * residual2
                    accepted = q16 <= budget
                    policies.append(
                        {
                            "gate_mode": label,
                            "epsilon": epsilon,
                            "accepted_rows": int(accepted.sum()),
                            "total_rows": len(source),
                            "accepted_observed_error_budget_violations": int(
                                np.sum((trials > budget)[:, accepted])
                            ),
                            "observed_draws_on_accepted_rows": int(
                                args.draws * accepted.sum()
                            ),
                        }
                    )
                    outputs[f"{label}_accepted_{epsilon}"] = accepted
            outputs_name = f'call{call_index:03d}-block{call["block"]:02d}.npz'
            np.savez_compressed(args.output / outputs_name, **outputs)
            report["calls"].append(
                {
                    "call": call_index,
                    "block": call["block"],
                    "rows": len(source),
                    "k": source.shape[1],
                    "n": len(gate),
                    "gate_max_abs": float(np.abs(gate).max()),
                    "gate_rms": float(np.sqrt(np.square(gate).mean())),
                    "rne_relative_to_residual_rms": float(
                        np.sqrt(rne_error.sum() / residual2.sum())
                    ),
                    "sr16_relative_to_residual_rms": float(
                        np.sqrt(trials.mean(axis=0).sum() / residual2.sum())
                    ),
                    "policies": policies,
                    "arrays": outputs_name,
                    "arrays_sha256": digest(args.output / outputs_name),
                }
            )
            save()
            print(
                "CALL",
                call_index,
                "ACCEPT",
                [(p["epsilon"], p["accepted_rows"]) for p in policies[:4]],
                flush=True,
            )
        report["summary"] = [
            {
                "gate_mode": mode,
                "epsilon": epsilon,
                "accepted_rows": sum(
                    p["accepted_rows"]
                    for c in report["calls"]
                    for p in c["policies"]
                    if p["gate_mode"] == mode and p["epsilon"] == epsilon
                ),
                "rows": sum(c["rows"] for c in report["calls"]),
            }
            for mode in ("panel_gate", "global_gate")
            for epsilon in EPSILONS
        ]
        report["status"] = "complete"
        save()
        print(json.dumps(report["summary"]), flush=True)
    except Exception as error:
        report.update(
            status="failed",
            failure={"type": type(error).__name__, "message": str(error)},
        )
        save()
        raise


if __name__ == "__main__":
    main()
