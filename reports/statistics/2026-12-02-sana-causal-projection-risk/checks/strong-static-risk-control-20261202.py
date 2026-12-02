"""One fixed weight-only Gram row-sum control for the existing risk probe.

Gram matrices are constructed only offline during research/weight preparation.
The deployed decision still uses one static scalar per weight matrix; no current
activation Gram or reference matrix product. This is established matrix-norm
algebra, not a novelty claim or strict hardware floating-point certificate.
"""

import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent
CAPTURE = ROOT / "sana-gated-projection-capture-v3-20261202"
PROBE = ROOT / "sana-gated-stochastic-risk-probe-20261202"
OUT = ROOT / "sana-gated-risk-strong-static-control-20261202"


def main():
    OUT.mkdir(exist_ok=False)
    capture = json.loads((CAPTURE / "report.json").read_text())
    probe = json.loads((PROBE / "report.json").read_text())
    assert capture["status"] == probe["status"] == "complete"
    torch.set_num_threads(4)
    report = {"status": "running", "scope": __doc__, "weights": [], "calls": []}
    path = OUT / "report.json"

    def save():
        path.write_text(json.dumps(report, indent=2) + "\n")

    save()
    ratios = {}
    try:
        for record, previous in zip(capture["weights"], probe["weights"], strict=True):
            block = record["block"]
            assert block == previous["block"]
            with np.load(CAPTURE / record["arrays"]) as z:
                native = z["weight"].T.astype(np.float64)
            with np.load(PROBE / f"weight{block:02d}-metadata.npz") as z:
                exponents = z["pot_exponents"]
            weight = np.empty_like(native)
            for ki, start in enumerate(range(0, len(weight), 256)):
                for ni, left in enumerate(range(0, weight.shape[1], 128)):
                    step = 2.0 ** int(exponents[ki, ni])
                    block_values = native[start : start + 256, left : left + 128]
                    weight[start : start + 256, left : left + 128] = (
                        np.rint(block_values / step) * step
                    )
            gpu = torch.from_numpy(weight).cuda()
            gram = (gpu.T @ gpu).cpu().numpy()
            row_sum = np.abs(gram).sum(axis=1)
            # Standard FP64 dot-product absolute error bound, followed by a
            # positive-operation padding. Inputs are exact reconstructed dyadics.
            u = np.finfo(np.float64).eps / 2
            gamma_k = len(weight) * u / (1 - len(weight) * u)
            gamma_n = weight.shape[1] * u / (1 - weight.shape[1] * u)
            absolute = np.abs(weight)
            abs_gram_row = absolute.T @ absolute.sum(axis=1)
            upper = (
                row_sum.max() + gamma_k * abs_gram_row.max() * (1 + gamma_k + gamma_n)
            ) * (1 + 4 * gamma_n)
            upper = np.nextafter(upper, np.inf)
            ratio = float(upper / previous["spectral_squared_upper"])
            ratios[block] = ratio
            np.savez_compressed(
                OUT / f"weight{block:02d}-gram-control.npz",
                computed_gram=gram,
                abs_gram_row_sum_upper=abs_gram_row,
                gram_row_sum=row_sum,
                proposed_safe_spectral_squared_upper=upper,
            )
            report["weights"].append(
                {
                    "block": block,
                    "original_spectral_squared_upper": previous[
                        "spectral_squared_upper"
                    ],
                    "gram_row_sum_spectral_squared_upper": float(upper),
                    "new_over_old": ratio,
                }
            )
            save()
            print("WEIGHT", block, "RATIO", ratio, flush=True)
        t = np.log(1024)
        for call in probe["calls"]:
            with np.load(PROBE / call["arrays"]) as z:
                residual = z["residual_squared"]
                values = {"residual_squared": residual}
                policies = []
                for mode in ("panel_gate", "global_gate"):
                    v = z[f"{mode}_trace_upper"]
                    l = z[f"{mode}_spectral_upper"] * ratios[call["block"]]
                    q = 2 * v + 3 * t * l
                    finite = 1.0625 * q + 17 * call["k"] * l / 2.0**32
                    values[f"{mode}_bound_squared"] = finite
                    for epsilon in (0.01, 0.02, 0.05, 0.10):
                        accepted = finite <= epsilon**2 * residual
                        values[f"{mode}_accepted_{epsilon}"] = accepted
                        policies.append(
                            {
                                "gate_mode": mode,
                                "epsilon": epsilon,
                                "accepted_rows": int(accepted.sum()),
                                "total_rows": call["rows"],
                            }
                        )
                filename = call["arrays"]
                np.savez_compressed(OUT / filename, **values)
                report["calls"].append(
                    {
                        "call": call["call"],
                        "block": call["block"],
                        "rows": call["rows"],
                        "arrays": filename,
                        "policies": policies,
                    }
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
            for epsilon in (0.01, 0.02, 0.05, 0.10)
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
