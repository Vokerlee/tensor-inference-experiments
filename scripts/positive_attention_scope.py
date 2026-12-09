"""Screen saved SANA linear-attention geometry against dense projection ports.

No network/model execution. Counts padded issue capacities for two orientations
under declared K/N widths; they are not physical transactions, cycles or energy.
"""

import argparse
from fractions import Fraction
import gzip
import hashlib
import json
from math import prod
from pathlib import Path

from experiment_evidence import source_provenance


ROOT = Path(__file__).resolve().parents[1]
PROFILES = (
    "reports/statistics/2026-12-01-diffusion-decoder-scope/"
    "sana-sprint-1024-denoiser-decoder-scope-20261201/report.json.gz",
    "reports/statistics/2026-12-01-diffusion-decoder-scope/"
    "sana-sprint-256-denoiser-decoder-scope-20261201/report.json.gz",
)
PIPELINE = "reports/statistics/2026-12-02-sana-causal-projection-risk/checks/pipeline-profile.json"


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def issues(rows, contraction, columns, k_tile, n_tile=128):
    if min(rows, contraction, columns, k_tile, n_tile) < 1:
        raise ValueError("positive dimensions are required")
    return rows * ceil_div(contraction, k_tile) * ceil_div(columns, n_tile)


def attention_core(tokens, heads, dimension, layers, k_tile):
    """The appended normalizer channel participates in BOTH original GEMMs."""
    if min(tokens, heads, dimension, layers, k_tile) < 1:
        raise ValueError("positive dimensions are required")
    first = (
        ("value_key", dimension + 1, tokens, dimension),
        ("key_value_transposed", dimension, tokens, dimension + 1),
    )
    second = (
        ("context_query", dimension + 1, dimension, tokens),
        ("query_context_transposed", tokens, dimension, dimension + 1),
    )

    def choices(variants):
        return [dict(name=name, M=m, K=k, N=n, vectors=issues(m, k, n, k_tile))
                for name, m, k, n in variants]

    first_choices, second_choices = choices(first), choices(second)
    chosen_first = min(first_choices, key=lambda row: row["vectors"])
    chosen_second = min(second_choices, key=lambda row: row["vectors"])
    count = heads * layers
    best = count * (chosen_first["vectors"] + chosen_second["vectors"])
    original = count * (first_choices[0]["vectors"] + second_choices[0]["vectors"])
    return dict(macs=2 * count * tokens * dimension * (dimension + 1),
                first_choices=first_choices, second_choices=second_choices,
                chosen_first=chosen_first["name"], chosen_second=chosen_second["name"],
                best_vectors=best, original_vectors=original,
                lhs_capacity_bytes=256 * best, fp32_return_capacity_bytes=512 * best)


def load_profile(relative):
    raw = (ROOT / relative).read_bytes()
    return json.loads(gzip.decompress(raw) if relative.endswith(".gz") else raw), hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, "experiment_evidence.py", "array_evidence_audit.py"))
    pipeline, pipeline_hash = load_profile(PIPELINE)
    assert pipeline["checkpoint"]["revision"] == "aa76e7f4f4928f378716b6716a2130fba3caf5b1"
    pipeline_matrices = pipeline["components"]["denoiser"]["matrix_shapes"]
    convolution_projection_names = {row["name"] for row in pipeline_matrices if row["kind"] == "Conv2d"}
    records, hashes = [], {PIPELINE: pipeline_hash}
    for relative in PROFILES:
        profile, digest = load_profile(relative)
        hashes[relative] = digest
        assert profile["checkpoint"]["revision"] == pipeline["checkpoint"]["revision"]
        denoiser = profile["denoiser"]
        linears = denoiser["linear_calls"]
        q = [row for row in linears if row["name"].endswith(".attn1.to_q")]
        assert len(q) == 28 and all(row["output_shape"][-1] == 1152 for row in q)
        assert all(len(row["output_shape"]) == 3 and row["output_shape"][0] == 1 for row in q)
        tokens = prod(q[0]["output_shape"][:-1])
        assert all(prod(row["output_shape"][:-1]) == tokens for row in q)
        # Head metadata is verified in the pinned config, not inferred from width alone.
        heads, dimension, layers = 36, 32, len(q)
        residual = (denoiser["explicit_matrix_macs"] - sum(row["macs"] for row in linears))
        core = attention_core(tokens, heads, dimension, layers, 128)
        assert core["macs"] == residual
        conv_projections = [row for row in denoiser["convolution_calls"]
                            if row["name"] in convolution_projection_names]
        assert {row["name"] for row in conv_projections} == convolution_projection_names
        assert all(row["macs"] == prod(row["output_shape"][2:]) * row["output_shape"][0]
                   * row["input_shape"][1] * row["output_shape"][1] for row in conv_projections)
        rows = []
        for mode, k_tile in (("bf16", 128), ("one_byte", 256)):
            geometry = attention_core(tokens, heads, dimension, layers, k_tile)
            linear_vectors = sum(issues(prod(row["output_shape"][:-1]), row["input_shape"][-1],
                                         row["output_shape"][-1], k_tile) for row in linears)
            convolution_vectors = sum(issues(prod(row["output_shape"][2:]) * row["output_shape"][0],
                                              row["input_shape"][1], row["output_shape"][1], k_tile)
                                      for row in conv_projections)
            dense_vectors = linear_vectors + convolution_vectors
            if tokens == 1024:
                pipeline_linears = [row for row in pipeline["components"]["denoiser"]["matrix_shapes"]
                                    if row["kind"] == "Linear"]
                expected_key = "bf16" if mode == "bf16" else "fp8"
                assert sum(row["interface"][expected_key]["vector_count"] for row in pipeline_linears) == linear_vectors
                assert sum(row["interface"][expected_key]["vector_count"] for row in pipeline_matrices) == dense_vectors
            fraction = Fraction(geometry["best_vectors"], geometry["best_vectors"] + linear_vectors)
            # Price ratio required for this core to reach 10% of core+Linear energy,
            # under an explicitly separate per-issued-vector energy abstraction.
            threshold = Fraction(linear_vectors, 9 * geometry["best_vectors"])
            dense_fraction = Fraction(geometry["best_vectors"], geometry["best_vectors"] + dense_vectors)
            dense_threshold = Fraction(dense_vectors, 9 * geometry["best_vectors"])
            rows.append(dict(
                mode=mode,
                **geometry,
                linear_vectors=linear_vectors,
                core_fraction_of_core_plus_linear_vectors=str(fraction),
                core_energy_per_vector_over_linear_for_ten_percent=str(threshold),
                convolution_projection_vectors=convolution_vectors,
                dense_projection_vectors=dense_vectors,
                core_fraction_of_core_plus_dense_vectors=str(dense_fraction),
                core_energy_per_vector_over_dense_for_ten_percent=str(dense_threshold),
            ))
        records.append(dict(path=relative, tokens=tokens, heads=heads, dimension=dimension, layers=layers,
                            denoiser_matrix_conv_macs=denoiser["matrix_and_convolution_macs"],
                            core_macs=core["macs"],
                            core_mac_fraction=str(Fraction(core["macs"], denoiser["matrix_and_convolution_macs"])),
                            modes=rows))
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(status="complete", **provenance, records=records, input_sha256=hashes,
                  head_config=dict(heads=36, dimension=32, layers=28,
                                   checkpoint_revision=pipeline["checkpoint"]["revision"]),
                  scope=__doc__, limitations=[
                      "One recorded denoiser, two sizes; not all linear attention or video models",
                      "Appended denominator row retained; epsilon, division, cast and controller are not priced",
                      "Two orientations only; transposes, tensor layouts, fill/drain, weight programming and ports are not priced",
                      "Linear-only fraction excludes all convolutions; expanded dense fraction adds inventoried 1x1 convolutions, still excluding depthwise, SDPA and vector work",
                      "INT8 compute and new packing/fusion modes are proposals; one-byte geometry alone is not equal-quality quantization",
                      "Per-vector energy ratio is a conditional abstraction, not a target-chip measurement",
                  ])
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status="complete", records=records)))


if __name__ == "__main__":
    main()
