"""Enumerate a declared RAW GLUMBConv fusion schedule with finite memories.

This is a geometry/cost control, not an implemented accelerator schedule or
an energy prediction. No network execution or new captured data is involved.
"""

import argparse
import json
from pathlib import Path

from experiment_evidence import source_provenance


ROOT = Path(__file__).resolve().parents[1]
ARG_BYTES = RES_BYTES = 2 * 1024**2
CHANNELS, HIDDEN, K, N = 1152, 2880, 128, 128
RHS_BYTES = K * N * 2
PRODUCER_CONTEXTS = 9 * 45
CONSUMER_CONTEXTS = 23 * 9


def candidate(width, height, stripe):
    cohorts = []
    for top in range(0, height, stripe):
        bottom = min(height, top + stripe)
        rows = (bottom - top) * width
        halo_rows = (min(height, bottom + 1) - max(0, top - 1)) * width
        # Source retained for all expansion tiles; one decoded K128 plane,
        # one RHS context, DW state/filter/bias and bounded scalar staging.
        arg = dict(source=halo_rows * CHANNELS * 2,
                   gated_plane=rows * K * 2,
                   rhs=RHS_BYTES, dw_lines=3 * width * N * 2,
                   dw_weights=9 * N * 2, biases=2 * N * 2, staging=7 * 256)
        # One expansion N128 plane (including halo) and complete output C.
        res = dict(expansion=halo_rows * N * 4, output=rows * CHANNELS * 4)
        cohorts.append(dict(top=top, bottom=bottom, rows=rows, halo_rows=halo_rows,
                            arg=arg, res=res, arg_bytes=sum(arg.values()), res_bytes=sum(res.values())))
    live_rows = width * height
    expansion_rows = sum(item["halo_rows"] for item in cohorts)
    count = len(cohorts)
    vectors = PRODUCER_CONTEXTS * expansion_rows + CONSUMER_CONTEXTS * live_rows
    partials = live_rows * CHANNELS * 23
    additions = live_rows * CHANNELS * 22
    return dict(stripe_height=stripe, cohorts=cohorts,
                feasible=all(item["arg_bytes"] <= ARG_BYTES and item["res_bytes"] <= RES_BYTES for item in cohorts),
                source_general_bytes=expansion_rows * CHANNELS * 2,
                gated_general_bytes=0,
                rhs_context_loads=count * (PRODUCER_CONTEXTS + CONSUMER_CONTEXTS),
                rhs_fixed_tile_bytes=count * (PRODUCER_CONTEXTS + CONSUMER_CONTEXTS) * RHS_BYTES,
                matrix_vectors=vectors, matrix_lhs_bytes=vectors * 256,
                matrix_fp32_return_bytes=vectors * N * 4,
                contraction_result_write_bytes=partials * 4,
                contraction_previous_partial_read_bytes=additions * 4,
                contraction_partial_adds=additions,
                expansion_rows=expansion_rows, valid_output_rows=live_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--residency", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, "experiment_evidence.py"))
    residency = json.loads(args.residency.read_text())
    assert residency["status"] == "complete"
    cases = []
    for width, height in ((32, 32), (8, 8)):
        options = [candidate(width, height, stripe) for stripe in range(1, height + 1)]
        legal = [item for item in options if item["feasible"]]
        assert legal
        # Ranking is solely a declared equal-byte general-memory comparison;
        # not an energy optimum, nor an exhaustive dataflow search.
        best = min(legal, key=lambda item: (item["rhs_fixed_tile_bytes"] + item["source_general_bytes"],
                                            item["matrix_vectors"]))
        cases.append(dict(width=width, height=height, candidates=options,
                          minimum_general_byte_candidate=best["stripe_height"]))
    result = dict(status="complete", **provenance, scope=__doc__,
                  operator_order="PW -> SiLU -> DW3x3 on both halves -> value * SiLU(gate) -> PW",
                  schedule="Per spatial stripe: retain raw source incl. halo; produce paired G64 planes; consume K128 across all nine output panels; retain all output channels in RES",
                  arg_capacity=ARG_BYTES, res_capacity=RES_BYTES,
                  rhs_contract="One resident BF16 K128xN128 context, full 32768B load; no extra resident context or free weight programming",
                  cases=cases,
                  limitations=[
                      "Proposed vector routing, RES read/modify/write and memory banking are not validated",
                      "Final output writes and fixed DW weights are common/excluded from the compared general-byte sum",
                      "All RHS loads are charged even for a partial K tile; physical loading/programming may differ",
                      "Expansion halo is recomputed; a retained-halo alternative is not analyzed",
                      "No new matrix arithmetic, lower-bit array mode, bitwise implementation equivalence or task quality is proved",
                      "Not exhaustive: output splits, result spilling, other cohort orders and compression can change the frontier",
                  ])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status="complete", selected=[dict(width=item["width"], stripe=item["minimum_general_byte_candidate"]) for item in cases])))


if __name__ == "__main__":
    main()
