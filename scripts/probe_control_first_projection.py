"""Prespecified nonlinear/cost gate; no trained model or checkpoint needed."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from control_first_projection import (
    bf16_values, content_error_envelope, controls_from_projection, fp8_values,
    normalize, output_error_envelope, panel_issues, prepare_projection_summary,
    projection_error_envelope,
    scan, scan_error_envelope,
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(destination):
    destination.mkdir(parents=True, exist_ok=False)
    length, dimension, heads, width, states = 32, 256, 8, 64, 128
    expanded = heads * width
    rng = np.random.default_rng(20261209)
    weight = bf16_values(rng.normal(size=(dimension, 2 * expanded + 2 * states + heads))
                         / np.sqrt(dimension))
    kernel = bf16_values(rng.normal(size=(4, expanded + 2 * states)) / 2)
    output_weight = bf16_values(rng.normal(size=(expanded, dimension)) / np.sqrt(expanded))
    output_norm = float(np.linalg.norm(output_weight, ord=2))
    encoded_weight, _ = fp8_values(weight, axis=0)
    summary = prepare_projection_summary(
        weight[:, expanded:2 * expanded], encoded_weight[:, expanded:2 * expanded], heads, width)
    skip = np.ones(heads)
    rate = np.linspace(1, 16, heads)
    arrays = dict(weight=weight, kernel=kernel, output_weight=output_weight,
                  encoded_weight=encoded_weight, rate=rate, skip=skip)
    rows = []
    epsilon = 1e-5
    for seed in range(4):
        source = bf16_values(np.random.default_rng(seed).normal(size=(length, dimension)))
        encoded, _ = fp8_values(source, axis=1)
        reference_projection = source @ weight
        role_projection = reference_projection.copy()
        role_projection[:, expanded:2 * expanded] = (
            encoded @ encoded_weight[:, expanded:2 * expanded])
        full_projection = encoded @ encoded_weight
        projection_bound = projection_error_envelope(source, encoded, summary)
        projection_oracle = np.linalg.norm(
            (role_projection - reference_projection)[:, expanded:2 * expanded]
            .reshape(length, heads, width), axis=2)
        for regime, bias in (("slow", -4.0), ("fast", 1.0)):
            label = f"seed{seed}_{regime}"
            dt_bias = np.full(heads, bias)
            reference_content, controls = controls_from_projection(
                reference_projection, kernel, dt_bias, rate, skip, heads, width, states)
            role_content, role_controls = controls_from_projection(
                role_projection, kernel, dt_bias, rate, skip, heads, width, states)
            full_content, full_controls = controls_from_projection(
                full_projection, kernel, dt_bias, rate, skip, heads, width, states)
            for name in ("decay", "injection", "read", "gate", "skip"):
                assert np.array_equal(getattr(controls, name), getattr(role_controls, name))
            reference_scan = scan(reference_content, controls)
            role_scan = scan(role_content, controls)
            full_scan = scan(full_content, full_controls)
            reference_output = normalize(reference_scan, controls.gate, epsilon) @ output_weight
            role_output = normalize(role_scan, controls.gate, epsilon) @ output_weight
            full_output = normalize(full_scan, full_controls.gate, epsilon) @ output_weight
            content_bound = content_error_envelope(projection_bound, kernel, heads, width)
            scan_bound = scan_error_envelope(content_bound, controls)
            prior_bound = output_error_envelope(scan_bound, controls, output_norm, epsilon)
            posterior_bound = output_error_envelope(
                scan_bound, controls, output_norm, epsilon, role_scan)
            oracle_content_bound = content_error_envelope(projection_oracle, kernel, heads, width)
            oracle_scan_bound = scan_error_envelope(oracle_content_bound, controls)
            oracle_posterior_bound = output_error_envelope(
                oracle_scan_bound, controls, output_norm, epsilon, role_scan)
            actual_error = np.linalg.norm(role_output - reference_output, axis=1)
            full_error = np.linalg.norm(full_output - reference_output, axis=1)
            actual_scan_error = np.linalg.norm(
                (role_scan - reference_scan).reshape(length, heads, width), axis=2)
            assert np.all(projection_oracle <= projection_bound + 1e-12)
            assert np.all(actual_scan_error <= scan_bound + 1e-12)
            assert np.all(actual_error <= posterior_bound + 1e-12)
            assert np.all(posterior_bound <= prior_bound + 1e-12)
            arrays.update({label + "_" + name: value for name, value in dict(
                source=source, encoded=encoded, dt_bias=dt_bias,
                projection_bound=projection_bound, projection_error=projection_oracle,
                content_bound=content_bound, scan_bound=scan_bound,
                reference_output=reference_output, role_output=role_output,
                full_output=full_output, prior_bound=prior_bound,
                posterior_bound=posterior_bound, oracle_posterior_bound=oracle_posterior_bound,
            ).items()})
            for tolerance in (0.01, 0.05):
                budget = tolerance * np.linalg.norm(source, axis=1)
                rows.append(dict(
                    case=label, tolerance=tolerance, budget_reference="current input L2 norm",
                    role_meets_all_rows=bool(np.all(actual_error <= budget)),
                    full_meets_all_rows=bool(np.all(full_error <= budget)),
                    prior_admits_all_rows=bool(np.all(prior_bound <= budget)),
                    posterior_admits_all_rows=bool(np.all(posterior_bound <= budget)),
                    oracle_projection_posterior_admits=bool(np.all(oracle_posterior_bound <= budget)),
                    role_max_error_over_budget=float(np.max(actual_error / budget)),
                    full_max_error_over_budget=float(np.max(full_error / budget)),
                    prior_max_bound_over_budget=float(np.max(prior_bound / budget)),
                    posterior_max_bound_over_budget=float(np.max(posterior_bound / budget)),
                    oracle_posterior_max_bound_over_budget=float(np.max(oracle_posterior_bound / budget)),
                ))
    np.savez_compressed(destination / "traces.npz", **arrays)
    shapes = {str(d): panel_issues(d) for d in (256, 1024, 2048)}
    report = dict(
        status="constructed primitive only; not task quality or target energy",
        semantics="real dot products of represented operands; float64 numerical bound checks",
        epsilon=epsilon, shape=dict(T=length, D=dimension, H=heads, P=width, N=states),
        zero_initial_state=True, zero_initial_conv_history=True,
        source_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_sha256={name: digest(Path(__file__).with_name(name)) for name in
                       ("control_first_projection.py", "probe_control_first_projection.py")},
        arrays_sha256=digest(destination / "traces.npz"), rows=rows, panel_issues=shapes,
        summary={str(t): {key: sum(row[key] for row in rows if row["tolerance"] == t)
                         for key in ("role_meets_all_rows", "full_meets_all_rows",
                                     "prior_admits_all_rows", "posterior_admits_all_rows",
                                     "oracle_projection_posterior_admits")}
                 for t in (0.01, 0.05)},
        excluded_costs=["control/content projection ordering and source retention",
                        "prepared FP8 weight storage/conversion and weight norms",
                        "scale/codec/controller service, state and convolution retention",
                        "normalization/scan replay, weights and output FP32 traffic",
                        "arithmetic rounding, whole-network quality and hardware energy"],
    )
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(summary=report["summary"], panel_issues=shapes)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    run(parser.parse_args().destination)
