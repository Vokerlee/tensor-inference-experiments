#!/usr/bin/env python3
"""Independently verify LTX request work from shapes and pinned configurations.

No Torch or producer import. This checks recorded geometry and dense arithmetic
contracts, not numerical model execution, implemented work elision or energy.
"""

import argparse
import ast
import json
from math import ceil, isclose, prod
from pathlib import Path
import subprocess

from array_evidence_audit import digest
from campaign_source_audit import verify_source


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "audit_ltx_pipeline.py",
    "array_evidence_audit.py",
    "campaign_source_audit.py",
)


def positive(values):
    if any(type(value) is not int or value < 1 for value in values):
        raise ValueError("positive integer geometry required")


def check_component(record, *, eager_attention=0, sdpa_attention=0):
    geometry = record["geometry"]
    linear = 0
    for row in record["linear_projections"]:
        m, k, n = [row[key] for key in ("M", "K", "N")]
        positive((m, k, n))
        if row["macs"] != m * k * n:
            raise ValueError("linear MAC count differs from M/K/N")
        linear += m * k * n
        for kind, width in (("bf16", 128), ("fp8", 256)):
            vectors = m * ceil(k / width) * ceil(n / 128)
            expected = dict(
                k_slice=width,
                output_columns=128,
                vector_count=vectors,
                lhs_capacity_bytes=vectors * 256,
                fp32_output_capacity_bytes=vectors * 512,
                product_slots=vectors * width * 128,
            )
            if row["interface"][kind] != expected:
                raise ValueError(
                    "matrix interface capacity differs from independent geometry"
                )
    convolution = spatial = full3d = 0
    for row in geometry["convolution_calls"]:
        source, output = row["input_shape"], row["output_shape"]
        dims = row["dimensions"]
        positive(
            (
                *source,
                *output,
                row["groups"],
                *row["kernel"],
                *row["stride"],
                *row["dilation"],
            )
        )
        if (
            dims not in (2, 3)
            or len(source) != dims + 2
            or len(output) != dims + 2
            or source[0] != output[0]
            or source[1] != row["channels"]
            or output[1] != row["outputs"]
            or source[1] % row["groups"]
            or output[1] % row["groups"]
            or len(row["module_padding"]) != dims
            or any(type(p) is not int or p < 0 for p in row["module_padding"])
        ):
            raise ValueError("convolution source/output/group geometry is inconsistent")
        expected = [
            (size + 2 * pad - dilation * (kernel - 1) - 1) // stride + 1
            for size, pad, dilation, kernel, stride in zip(
                source[2:],
                row["module_padding"],
                row["dilation"],
                row["kernel"],
                row["stride"],
            )
        ]
        count = prod(output) * (source[1] // row["groups"]) * prod(row["kernel"])
        candidate = (
            row["groups"] == 1
            and all(s == 1 for s in row["stride"] + row["dilation"])
            and row["kernel"][-2:] == [3, 3]
        )
        full = candidate and dims == 3 and row["kernel"][0] == 3
        if (
            output[2:] != expected
            or row["macs"] != count
            or row["spatial_winograd_shape_candidate"] != candidate
            or row["full_3d_winograd_shape_candidate"] != full
        ):
            raise ValueError("convolution arithmetic or candidate coverage differs")
        convolution += count
        spatial += count if candidate else 0
        full3d += count if full else 0
    total = convolution + linear + eager_attention + sdpa_attention
    expected = dict(
        convolution_macs=convolution,
        explicit_matrix_macs=linear + eager_attention,
        attention_macs=sdpa_attention,
        matrix_and_convolution_macs=total,
        spatial_winograd_shape_candidate_macs=spatial,
        full_3d_winograd_shape_candidate_macs=full3d,
        independent_dispatch_flops=2 * total,
    )
    for key, value in expected.items():
        if geometry[key] != value:
            raise ValueError(f"component dense count differs: {key}")
    positive((record["parameter_elements_model"],))
    if (
        record["parameter_storage_bytes_if_bf16"]
        != record["parameter_elements_model"] * 2
    ):
        raise ValueError("hypothetical parameter byte count differs")
    return total


def pipeline_defaults(path, names):
    tree = ast.parse(path.read_text())
    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LTXPipeline"
    ]
    methods = [
        node
        for cls in classes
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "__call__"
    ]
    if len(methods) != 1:
        raise ValueError("one installed LTX pipeline call definition required")
    arguments = methods[0].args
    defaults = dict(
        zip(
            [node.arg for node in arguments.args][-len(arguments.defaults) :],
            arguments.defaults,
        )
    )
    return {name: ast.literal_eval(defaults[name]) for name in names}


def read_attachment(campaign, name, sha):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("profile attachment escapes its declared directory")
    path = campaign / relative
    if digest(path) != sha:
        raise ValueError("profile configuration or installed source bytes changed")
    return path


def audit(args):
    source = json.loads((args.campaign / "report.json").read_text())
    verify_source(source, ROOT)
    if (
        source.get("schema") != 1
        or source.get("kind") != "ltx-complete-request-work"
        or source["checkpoint"]["weights_loaded"] is not False
    ):
        raise ValueError("complete config-only request profile required")
    config = {
        name: json.loads(
            read_attachment(args.campaign, "configuration/" + name, sha).read_text()
        )
        for name, sha in source["checkpoint"]["config_sha256"].items()
    }
    for installed in source["installed_sources"].values():
        read_attachment(args.campaign, installed["file"], installed["sha256"])
    pipeline = args.campaign / source["installed_sources"]["pipeline"]["file"]
    if (
        pipeline_defaults(pipeline, source["pipeline_defaults"])
        != source["pipeline_defaults"]
    ):
        raise ValueError(
            "declared defaults differ from archived installed pipeline source"
        )
    settings = source["settings"]
    prompt = settings["prompt_tokens"]
    positive((prompt, *settings["steps"], *settings["guidance_batches"]))
    text = config["text_encoder/config.json"]
    transformer = config["transformer/config.json"]
    text_attention = (
        2 * text["num_layers"] * text["num_heads"] * prompt**2 * text["d_kv"]
    )
    text_macs = check_component(
        source["text_encoder_one_prompt"], eager_attention=text_attention
    )
    if source["text_encoder_one_prompt"]["geometry"]["output_shape"] != [
        1,
        prompt,
        text["d_model"],
    ]:
        raise ValueError("text encoder output shape differs from configuration")
    keys = [
        (row["frames"], row["height"], row["width"], row["denoiser_guidance_batch"])
        for row in source["scopes"]
    ]
    if keys != [
        (*shape, batch)
        for shape in settings["shapes"]
        for batch in settings["guidance_batches"]
    ]:
        raise ValueError("request shape/guidance inventory is incomplete or reordered")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("clean committed independent auditor sources required")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        schema=1,
        kind="ltx-complete-request-work-audit",
        status="running",
        experiments=dict(
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            dirty=False,
        ),
        source_sha256={name: digest(ROOT / "scripts" / name) for name in SOURCES},
        campaign_report_sha256=digest(args.campaign / "report.json"),
        scopes=[],
        checks=[
            "Configuration/source bytes and installed pipeline literal defaults",
            "Linear M/K/N MACs and hypothetical BF16/FP8 interface capacities",
            "Convolution geometry, groups, MACs and filter candidate coverage",
            "T5 eager and LTX self/cross attention counts from configuration dimensions",
            "Separate dispatch FLOPs and complete cold/cached request arithmetic",
        ],
        limitations=[
            "Geometry/contracts are checked; numerical execution and third-party kernels are inherited",
            "Model parameter inventories are not independently rebuilt by this auditor",
            "Dense MACs do not establish energy, physical transfers, sparse mask elision or compute-bound behavior",
            "Step scenarios do not establish a numerically valid distilled checkpoint",
        ],
    )
    path = args.output / "report.json"
    for row in source["scopes"]:
        frames, height, width, batch = [
            row[key] for key in ("frames", "height", "width", "denoiser_guidance_batch")
        ]
        positive((frames, height, width, batch))
        if frames % 8 != 1 or height % 32 or width % 32 or batch not in (1, 2):
            raise ValueError("request shape/guidance contract changed")
        shape = [1, 128, (frames - 1) // 8 + 1, height // 32, width // 32]
        tokens = prod(shape[2:])
        if row["latent_shape"] != shape or row["text_prompt_calls"] != batch:
            raise ValueError("latent packing or cold-prompt calls differ")
        decoder = check_component(row["decoder"])
        attention = (
            2
            * transformer["num_layers"]
            * batch
            * transformer["num_attention_heads"]
            * transformer["attention_head_dim"]
            * tokens
            * (tokens + prompt)
        )
        denoiser = check_component(row["denoiser_one_call"], sdpa_attention=attention)
        if (
            row["decoder"]["geometry"]["output_shape"] != [1, 3, frames, height, width]
            or row["denoiser_one_call"]["geometry"]["output_shape"]
            != [batch, tokens, transformer["out_channels"]]
            or [item["steps"] for item in row["step_cases"]] != settings["steps"]
        ):
            raise ValueError("executed component output or step inventory differs")
        for item in row["step_cases"]:
            cached = decoder + item["steps"] * denoiser
            cold = cached + batch * text_macs
            if (
                item["cold_prompt_request_macs"] != cold
                or item["cached_prompt_request_macs"] != cached
                or not isclose(
                    item["decoder_mac_fraction"], decoder / cold, rel_tol=1e-14
                )
                or not isclose(
                    item["decoder_mac_fraction_cached"], decoder / cached, rel_tol=1e-14
                )
            ):
                raise ValueError(
                    "complete request totals or component fractions differ"
                )
        report["scopes"].append(
            dict(
                frames=frames,
                height=height,
                width=width,
                guidance_batch=batch,
                decoder_macs=decoder,
                denoiser_macs=denoiser,
                checked_step_cases=len(row["step_cases"]),
            )
        )
        path.write_text(json.dumps(report, indent=2) + "\n")
        print("PASS", frames, height, width, batch, flush=True)
    report["status"] = "complete"
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
