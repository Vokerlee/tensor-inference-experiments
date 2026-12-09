"""Independent dense temporal replay of the constructed projection pilot.

No producer module is imported. Dense temporal matrices and Torch's native
FP8 conversion are validation oracles, not operations allowed to a controller.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def encoded_by_torch(values, axis):
    maximum = np.max(np.abs(values), axis=axis, keepdims=True)
    scale = np.exp2(np.ceil(np.log2(np.where(maximum > 0, maximum / 448, 1))))
    return torch.from_numpy(values / scale).to(torch.float8_e4m3fn).float().numpy() * scale


def dense_output(projection, kernel, bias, rate, skip, output_weight, shape, epsilon):
    length, heads, width, states = (shape[key] for key in ("T", "H", "P", "N"))
    expanded = heads * width
    raw = projection[:, expanded:2 * expanded + 2 * states]
    padded = np.pad(raw, ((len(kernel) - 1, 0), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, len(kernel), axis=0)
    convolved = np.einsum("tck,kc->tc", windows[:, :, ::-1], kernel)
    convolved /= 1 + np.exp(-convolved)
    content = convolved[:, :expanded].reshape(length, heads, width)
    b = convolved[:, expanded:expanded + states]
    c = convolved[:, expanded + states:]
    dt = np.logaddexp(0, projection[:, -heads:] + bias)
    decay = np.exp(-dt * rate)
    # Explicit semiseparable matrix, not a recurrent state implementation.
    coefficients = np.zeros((length, length, heads))
    for t in range(length):
        transition = np.ones(heads)
        for s in range(t, -1, -1):
            coefficients[t, s] = transition * dt[s] * np.dot(c[t], b[s])
            transition *= decay[s]
        coefficients[t, t] += skip
    scan = np.einsum("tsh,shp->thp", coefficients, content).reshape(length, expanded)
    z = projection[:, :expanded]
    gate = z / (1 + np.exp(-z))
    gated = scan * gate
    normalized = gated / np.sqrt(np.mean(gated**2, axis=1, keepdims=True) + epsilon)
    return normalized @ output_weight, scan, gate, content, decay, dt[:, :, None] * b[:, None, :], c


def audit(folder):
    report = json.loads((folder / "report.json").read_text())
    assert hashlib.sha256((folder / "traces.npz").read_bytes()).hexdigest() == report["arrays_sha256"]
    assert report["zero_initial_state"] and report["zero_initial_conv_history"]
    records = report["rows"]
    cases = sorted({record["case"] for record in records})
    with np.load(folder / "traces.npz", allow_pickle=False) as data:
        weight, kernel, out_weight = (data[key] for key in ("weight", "kernel", "output_weight"))
        assert np.array_equal(encoded_by_torch(weight, 0), data["encoded_weight"])
        output_norm = np.linalg.norm(out_weight, ord=2)
        heads, width = report["shape"]["H"], report["shape"]["P"]
        expanded = heads * width
        for label in cases:
            source, encoded = data[label + "_source"], data[label + "_encoded"]
            assert np.array_equal(encoded_by_torch(source, 1), encoded)
            high_projection = source @ weight
            role_projection = high_projection.copy()
            role_projection[:, expanded:2 * expanded] = (
                encoded @ data["encoded_weight"][:, expanded:2 * expanded])
            projections = dict(reference=high_projection, role=role_projection,
                               full=encoded @ data["encoded_weight"])
            results = {}
            for name, projection in projections.items():
                result = dense_output(projection, kernel, data[label + "_dt_bias"], data["rate"],
                                      data["skip"], out_weight, report["shape"], report["epsilon"])
                np.testing.assert_allclose(result[0], data[label + "_" + name + "_output"],
                                           rtol=1e-11, atol=1e-11)
                results[name] = result
            reference, approximate = results["reference"], results["role"]
            for index in (2, 4, 5, 6):
                assert np.array_equal(reference[index], approximate[index])
            actual_error = np.linalg.norm(approximate[0] - reference[0], axis=1)
            full_error = np.linalg.norm(results["full"][0] - reference[0], axis=1)
            projection_error = np.linalg.norm(
                (role_projection - high_projection)[:, expanded:2 * expanded]
                .reshape(-1, heads, width), axis=2)
            np.testing.assert_allclose(projection_error, data[label + "_projection_error"],
                                       rtol=1e-12, atol=1e-12)
            prepared = []
            for h in range(heads):
                columns = slice(expanded + h * width, expanded + (h + 1) * width)
                w = torch.from_numpy(weight[:, columns])
                dw = torch.from_numpy((weight - data["encoded_weight"])[:, columns])
                prepared.append((torch.linalg.matrix_norm(w, 2).item(),
                                 torch.linalg.matrix_norm(dw, 2).item()))
            prepared = np.asarray(prepared)
            projection_bound = (np.linalg.norm(source - encoded, axis=1)[:, None] * prepared[:, 0]
                                + np.linalg.norm(encoded, axis=1)[:, None] * prepared[:, 1])
            np.testing.assert_allclose(projection_bound, data[label + "_projection_bound"],
                                       rtol=1e-12, atol=1e-12)
            content_bound = np.zeros_like(projection_bound)
            oracle_content_bound = np.zeros_like(projection_bound)
            for t in range(len(source)):
                for lag in range(min(t + 1, len(kernel))):
                    gains = np.max(np.abs(kernel[lag, :expanded].reshape(heads, width)), axis=1)
                    content_bound[t] += 1.5 * gains * projection_bound[t - lag]
                    oracle_content_bound[t] += 1.5 * gains * projection_error[t - lag]
            np.testing.assert_allclose(content_bound, data[label + "_content_bound"],
                                       rtol=1e-12, atol=1e-12)
            # Independently unroll the triangular error bound over history.
            c, decay, injection = reference[6], reference[4], reference[5]
            envelope = np.zeros_like(content_bound)
            oracle_envelope = np.zeros_like(content_bound)
            for t in range(len(source)):
                transition = np.ones(heads)
                for s in range(t, -1, -1):
                    envelope[t] += (transition * content_bound[s]
                                    * (np.abs(injection[s]) @ np.abs(c[t])))
                    oracle_envelope[t] += (transition * oracle_content_bound[s]
                                           * (np.abs(injection[s]) @ np.abs(c[t])))
                    transition *= decay[s]
                envelope[t] += np.abs(data["skip"]) * content_bound[t]
                oracle_envelope[t] += np.abs(data["skip"]) * oracle_content_bound[t]
            np.testing.assert_allclose(envelope, data[label + "_scan_bound"], rtol=1e-12, atol=1e-12)
            gate_norm = np.max(np.abs(reference[2].reshape(-1, heads, width)), axis=2)
            error = np.linalg.norm(gate_norm * envelope, axis=1)
            radius = np.linalg.norm(approximate[1] * approximate[2], axis=1)
            lower = np.maximum(radius - error, 0)
            bound = output_norm * error * np.sqrt(expanded / (lower**2 + expanded * report["epsilon"]))
            np.testing.assert_allclose(bound, data[label + "_posterior_bound"], rtol=1e-12, atol=1e-12)
            prior_bound = output_norm * error / np.sqrt(report["epsilon"])
            np.testing.assert_allclose(prior_bound, data[label + "_prior_bound"], rtol=1e-12, atol=1e-12)
            oracle_error = np.linalg.norm(gate_norm * oracle_envelope, axis=1)
            oracle_lower = np.maximum(radius - oracle_error, 0)
            oracle_bound = (output_norm * oracle_error
                            * np.sqrt(expanded / (oracle_lower**2 + expanded * report["epsilon"])))
            np.testing.assert_allclose(oracle_bound, data[label + "_oracle_posterior_bound"],
                                       rtol=1e-12, atol=1e-12)
            assert np.all(actual_error <= bound + 1e-11)
            for row in (r for r in records if r["case"] == label):
                budget = row["tolerance"] * np.linalg.norm(source, axis=1)
                expected = dict(role_meets_all_rows=np.all(actual_error <= budget),
                                full_meets_all_rows=np.all(full_error <= budget),
                                prior_admits_all_rows=np.all(prior_bound <= budget),
                                posterior_admits_all_rows=np.all(bound <= budget),
                                oracle_projection_posterior_admits=np.all(oracle_bound <= budget))
                assert all(row[key] == bool(value) for key, value in expected.items())
                for key, values in (("role_max_error_over_budget", actual_error),
                                    ("full_max_error_over_budget", full_error),
                                    ("posterior_max_bound_over_budget", bound)):
                    np.testing.assert_allclose(row[key], np.max(values / budget), rtol=1e-11)
                for key, values in (("prior_max_bound_over_budget", prior_bound),
                                    ("oracle_posterior_max_bound_over_budget", oracle_bound)):
                    np.testing.assert_allclose(row[key], np.max(values / budget), rtol=1e-11)
    for tolerance, summary in report["summary"].items():
        selected = [row for row in records if row["tolerance"] == float(tolerance)]
        assert all(summary[key] == sum(row[key] for row in selected) for key in summary)
    for dimension, row in report["panel_issues"].items():
        d = int(dimension)
        h = 2 * d // 64
        n_control = (2 * 128 + h + 127) // 128
        n_content = (2 * d + 127) // 128
        high = (2 * n_content + n_control) * ((d + 127) // 128)
        low = (2 * n_content + n_control) * ((d + 255) // 256)
        mixed = (n_content + n_control) * ((d + 127) // 128) + n_content * ((d + 255) // 256)
        output = ((d + 127) // 128) * ((2 * d + 127) // 128)
        replay = n_content * ((d + 127) // 128)
        assert (high, low, mixed, output, replay) == tuple(row[k] for k in
                ("high_input", "low_input", "mixed_input", "output", "replay_content"))
        assert row["high_total"] == high + output
        assert row["mixed_total"] == mixed + output
        assert row["low_total"] == low + output
        assert row["replay_break_even_admission"] == 1 - (high - mixed) / replay
    return dict(status="passed", dense_operator_replays=3 * len(cases),
                row_outputs=3 * len(cases) * report["shape"]["T"],
                per_head_error_records=len(cases) * report["shape"]["T"] * report["shape"]["H"],
                precision_decisions=len(records), native_geometries=len(report["panel_issues"]),
                scope="constructed first-chunk numerical audit, not formal finite-arithmetic certification")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    answer = audit(args.folder)
    (args.folder / "audit.json").write_text(json.dumps(answer, indent=2) + "\n")
    print(json.dumps(answer))
