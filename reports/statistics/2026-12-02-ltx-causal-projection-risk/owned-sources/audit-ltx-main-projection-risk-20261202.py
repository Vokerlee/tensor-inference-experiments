"""Independent numerical LTX local-risk replay using the existing audit reference.

Quantizer/controller modules are not imported. Torch/safetensors read and widen
checkpoint BF16 data only; the numerical replay is NumPy. Native network math,
capture alignment and statistical independence of PRNG streams remain inherited.
"""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).parent
EXPERIMENTS = ROOT.parents[1] / "code/tensor-inference-experiments"
sys.path.insert(0, str(EXPERIMENTS / "scripts"))

import numpy as np
from safetensors import safe_open
from array_evidence_audit import array_identity, digest
from audit_stochastic_projection import (
    checked_arrays,
    close,
    independent_weights,
    panels,
    reference_step,
)
from ltx_decoder_capture import REPOSITORY, REVISION


def main():
    capture_root = ROOT / "ltx-native-main-projections-20261202"
    probe_root = ROOT / "ltx-main-projection-risk-probe-20261202"
    capture = json.loads((capture_root / "report.json").read_text())
    probe = json.loads((probe_root / "report.json").read_text())
    assert (
        capture["status"] == probe["status"] == "complete"
        and capture["native_repeat_matches_bytes"]
    )
    assert probe["capture_report_sha256"] == digest(capture_root / "report.json")
    out = ROOT / "ltx-main-projection-risk-independent-audit-20261202"
    out.mkdir(exist_ok=False)
    checkpoint = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + REPOSITORY.replace("/", "--"))
        / "snapshots"
        / REVISION
    )
    report = {
        "status": "running",
        "scope": __doc__,
        "script_sha256": digest(Path(__file__)),
        "capture_report_sha256": digest(capture_root / "report.json"),
        "probe_report_sha256": digest(probe_root / "report.json"),
        "experiments_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=EXPERIMENTS, text=True
        ).strip(),
        "source_sha256": {
            name: digest(EXPERIMENTS / "scripts" / name)
            for name in (
                "audit_stochastic_projection.py",
                "array_evidence_audit.py",
                "ltx_decoder_capture.py",
            )
        },
        "native_state_pairs_checked": 0,
        "weights_checked": 0,
        "calls_checked": 0,
        "rows_checked": 0,
        "stochastic_realizations_checked": 0,
        "source_code_values_checked": 0,
        "numerical_projection_values_checked": 0,
    }
    target = out / "report.json"

    def save():
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(target)

    save()
    try:
        for name, expected in probe["source_sha256"].items():
            value = subprocess.check_output(
                ["git", "show", f'{probe["experiments_commit"]}:scripts/{name}'],
                cwd=EXPERIMENTS,
            )
            import hashlib

            assert hashlib.sha256(value).hexdigest() == expected
        assert len(capture["capture_steps"]) == len(capture["repeat_steps"]) == 50
        for original, repeated in zip(
            capture["capture_steps"], capture["repeat_steps"], strict=True
        ):
            assert original["step"] == repeated["step"]
            a = checked_arrays(capture_root, original)["latent"]
            b = checked_arrays(capture_root, repeated)["latent"]
            assert (
                array_identity(a) == original["latent_identity"]
                and array_identity(b) == repeated["latent_identity"]
            )
            assert (
                a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
            )
            report["native_state_pairs_checked"] += 1
        mapping_path = (
            checkpoint / "transformer/diffusion_pytorch_model.safetensors.index.json"
        )
        assert (
            digest(mapping_path)
            == capture["checkpoint_files_sha256"][
                "transformer/diffusion_pytorch_model.safetensors.index.json"
            ]
        )
        mapping = json.loads(mapping_path.read_text())["weight_map"]
        for relative, expected in capture["checkpoint_files_sha256"].items():
            if relative.startswith("transformer/"):
                assert digest(checkpoint / relative) == expected
        original_calls = {
            (c["step"], c["block"], c["operation"]): c for c in capture["calls"]
        }
        assert (
            len(original_calls) == len(capture["calls"]) == 288
            and len(probe["calls"]) == 288
        )
        visited = set()
        for original, metadata in zip(
            capture["weights"], probe["weights"], strict=True
        ):
            key = original["checkpoint_key"]
            assert key == metadata["checkpoint_key"]
            with safe_open(
                checkpoint / "transformer" / mapping[key], framework="pt", device="cpu"
            ) as tensors:
                native = tensors.get_tensor(key).float().numpy()
            assert (
                list(native.shape) == original["shape"]
                and array_identity(native) == metadata["native_weight_identity"]
            )
            weight, exponents, norms, spectral = independent_weights(
                native.T.astype(np.float64)
            )
            assert array_identity(weight) == metadata["fixed_weight_identity"]
            saved_meta = checked_arrays(probe_root, metadata)
            np.testing.assert_array_equal(exponents, saved_meta["weight_pot_exponents"])
            close(norms, saved_meta["panel_frobenius_squared"])
            close(spectral, saved_meta["panel_spectral_squared_upper"])
            report["weights_checked"] += 1
            save()
            calls = [c for c in probe["calls"] if c["checkpoint_key"] == key]
            assert len(calls) == 3
            for numerical in calls:
                identifier = (
                    numerical["step"],
                    numerical["block"],
                    numerical["operation"],
                )
                assert identifier not in visited
                visited.add(identifier)
                original_call = original_calls[identifier]
                data = checked_arrays(capture_root, original_call)
                saved = checked_arrays(probe_root, numerical)
                source = data["source_rows"].astype(np.float64)
                gates = data["gate_rows"].astype(np.float64)
                skip = data["skip_rows"].astype(np.float64)
                total = np.prod(original_call["input_shape"][:-1])
                np.testing.assert_array_equal(
                    data["indices"],
                    np.rint(np.linspace(0, total - 1, len(source))).astype(np.int64),
                )
                assert source.shape[1] == weight.shape[
                    0
                ] and gates.shape == skip.shape == (len(source), weight.shape[1])
                scales = np.empty((len(source), norms.shape[0]))
                active = np.empty(scales.shape, dtype=bool)
                expanded = np.empty_like(source)
                for row, values in enumerate(source):
                    for group, start in enumerate(range(0, len(values), 256)):
                        step, used = reference_step(values[start : start + 256])
                        scales[row, group] = step
                        active[row, group] = used
                        expanded[row, start : start + 256] = step
                close(scales, saved["source_scales"])
                np.testing.assert_array_equal(active, saved["source_active"])
                proxy = scales**2 / 4 * active
                residual = panels(np.square(skip))
                close(residual, saved["residual_panel_squared"])
                nearest = np.rint(source / expanded) * expanded
                e2 = np.square(nearest - source).sum(axis=1)
                close(e2, saved["source_rne_error_norm_squared"])
                reference = source @ weight
                close(reference, saved["reference_projection"])
                rne = panels(np.square((nearest @ weight - reference) * gates))
                close(rne, saved["rne_gated_error_panel_squared"])
                deterministic = []
                bounds = []
                for row, gate in enumerate(gates):
                    h2 = np.array(
                        [
                            np.square(gate[left : left + 128]).max()
                            for left in range(0, len(gate), 128)
                        ]
                    )
                    v = (proxy[row] @ norms) * h2
                    l = proxy[row].max() * (h2 * spectral)
                    q = 2 * v + 3 * np.log(len(h2) / probe["settings"]["alpha_row"]) * l
                    bounds.append(1.0625 * q + 17 * source.shape[1] * l / 2**32)
                    deterministic.append(e2[row] * (h2 * spectral))
                bounds = np.asarray(bounds)
                deterministic = np.asarray(deterministic)
                close(bounds, saved["stochastic_bound_squared"])
                close(deterministic, saved["rne_deterministic_bound_squared"])
                assert np.all(rne <= deterministic * (1 + 1e-10) + 1e-14)
                floor = np.floor(source / expanded)
                threshold = np.rint((source / expanded - floor) * 65536).astype(
                    np.int64
                )
                codes = saved["sr16_codes"]
                assert codes.shape == (8, *source.shape) and codes.dtype == np.int8
                for draw, quantized in enumerate(codes):
                    assert np.all(quantized >= -127) and np.all(quantized <= 127)
                    assert np.all((quantized == floor) | (quantized == floor + 1))
                    assert np.all(
                        quantized[threshold == 0] == floor[threshold == 0]
                    ) and np.all(
                        quantized[threshold == 65536] == floor[threshold == 65536] + 1
                    )
                    projection = (quantized.astype(np.float64) * expanded) @ weight
                    error = panels(np.square((projection - reference) * gates))
                    close(error, saved["sr16_gated_error_panel_squared"][draw])
                    report["stochastic_realizations_checked"] += 1
                    report["source_code_values_checked"] += quantized.size
                    report["numerical_projection_values_checked"] += projection.size
                for p in numerical["policies"]:
                    t = p["tolerance"]
                    stochastic = bounds <= t**2 * residual
                    fixed = deterministic <= t**2 * residual
                    np.testing.assert_array_equal(
                        stochastic, saved[f"stochastic_accepted_{t}"]
                    )
                    np.testing.assert_array_equal(
                        fixed, saved[f"deterministic_accepted_{t}"]
                    )
                    assert (
                        p["stochastic_accepted_windows"] == int(stochastic.sum())
                        and p["deterministic_accepted_windows"] == int(fixed.sum())
                        and p["total_windows"] == stochastic.size
                    )
                    assert p["all_stochastic_int8_rows"] == int(
                        np.all(stochastic, axis=1).sum()
                    ) and p["any_stochastic_int8_rows"] == int(
                        np.any(stochastic, axis=1).sum()
                    )
                    assert p[
                        "observed_draw_budget_violations_in_accepted_windows"
                    ] == int(
                        np.sum(
                            (
                                saved["sr16_gated_error_panel_squared"]
                                > t**2 * residual
                            )[:, stochastic]
                        )
                    )
                report["calls_checked"] += 1
                report["rows_checked"] += len(source)
                save()
                print("CALL", report["calls_checked"], flush=True)
            del weight, native
        assert len(visited) == 288 and report["weights_checked"] == 96
        for aggregate in probe["summary"]:
            entries = [
                p
                for c in probe["calls"]
                for p in c["policies"]
                if p["tolerance"] == aggregate["tolerance"]
            ]
            for field in (
                "stochastic_accepted_windows",
                "deterministic_accepted_windows",
                "total_windows",
            ):
                assert aggregate[field] == sum(p[field] for p in entries)
        report["status"] = "complete"
        save()
        print(json.dumps(report), flush=True)
    except Exception as error:
        report.update(
            status="failed",
            failure={"type": type(error).__name__, "message": str(error)},
        )
        save()
        raise


if __name__ == "__main__":
    main()
