"""Save all exact rounding paths and an explicitly hypothetical cost ledger."""

import argparse
from fractions import Fraction as F
import json
from pathlib import Path

from recurrent_state_budget import Step, enumerate_policy


def trace(forgetting, final_tolerance):
    steps = []
    for t, value in enumerate((F(5, 16), F(-3, 8), F(7, 16), F(1, 8))):
        alpha = F(1, 2) if forgetting and t else F(1)
        steps.append(Step(
            diagonal=(alpha / 2, alpha) if t == 0 else (alpha, alpha / 2),
            update=(value / 2, F(0)) if t == 0 else (F(0), value / 2),
            query=(F(16), F(0)) if t == 3 else (F(0), F(1)),
            rho=alpha,
        ))
    return (F(23, 32), F(-17, 64)), tuple(steps), (F(1, 64),) * 3 + (final_tolerance,)


def experiment(forgetting, final_tolerance, policy):
    initial, steps, tolerance = trace(forgetting, final_tolerance)
    layers = enumerate_policy(initial, steps, tolerance, policy)
    summary = []
    for layer in layers:
        bits = sum(d["probability"] * (32 if d["bits"] is None else d["bits"])
                   for d in layer["decisions"])
        summary.append(dict(
            t=layer["t"], pre_mse=layer["pre_write_mse"], post_mse=layer["post_write_mse"],
            tolerance=layer["tolerance"], expected_nominal_bits_per_element=bits,
            infeasible_probability=sum(d["probability"] for d in layer["decisions"] if not d["feasible"]),
            final_paths=len(layer["outcomes"]),
        ))
    return dict(forgetting=forgetting, final_tolerance=final_tolerance, policy=policy, initial=initial,
                steps=[vars(s) for s in steps], layers=layers, summary=summary)


def cost_gate():
    """Formula-based illustrations, NOT measurements of named neural networks.

    H heads have dk=dv and H*dk=D. Four dense projections cost 4D²
    MAC/token. State update/readout costs 3D*dk MAC/token, excluding decay
    multiplies, nonlinear gates, normalization, quantization and controller.
    An illustrative expansion-four two-layer FFN adds 8D². Chunking reduces
    persistent boundary writes; assume one read and one write per chunk.
    """
    rows = []
    for width, head_width in ((768, 64), (1536, 128), (4096, 128)):
        elements = width * head_width
        state_macs, projections = 3 * elements, 4 * width**2
        for chunk in (1, 16, 64, 256):
            rows.append(dict(
                width=width, head_width=head_width, heads=width // head_width,
                chunk=chunk, state_elements_per_layer=elements,
                fp32_state_bytes_per_layer=4 * elements,
                state_macs_per_token=state_macs,
                four_projection_macs_per_token=projections,
                state_mac_share_without_ffn=F(state_macs, state_macs + projections),
                state_mac_share_with_ffn=F(state_macs, state_macs + projections + 8 * width**2),
                fp32_boundary_read_write_bytes_per_token=F(8 * elements, chunk),
                int8_boundary_data_only_bytes_per_token=F(2 * elements, chunk),
                int4_boundary_data_only_bytes_per_token=F(elements, chunk),
                query_norm_multiplications_per_token=width,
                scalar_backward_envelope_steps_per_head_token=1,
                fused_quantization_elements_per_boundary=elements,
            ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = [experiment(forgetting, final_tolerance, policy) for forgetting in (False, True)
               for final_tolerance in (F(1, 64), F(1, 256))
               for policy in ("fixed4", "fixed8", "current", "lookahead", "diagonal", "exact")]
    report = dict(
        contract="fixed exogenous diagonal transitions and queries; ideal independent exact-probability SR; rational arithmetic",
        limits=["not an FP32 or hardware arithmetic certificate", "not a task-quality or energy guarantee",
                "32-bit fallback is an ideal zero-new-noise write, not a reference reset",
                "nominal payload excludes scales, metadata, RNG, conversion, control, buffering and alignment",
                "a random path ledger is not a conditional covariance bound",
                "output before writeback is a stronger practical comparator than post-write output"],
        experiments=records, illustrative_cost_gate=cost_gate(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps([dict(forgetting=r["forgetting"], final_tolerance=r["final_tolerance"],
                          policy=r["policy"], steps=r["summary"])
                      for r in records], default=str))


if __name__ == "__main__":
    main()
