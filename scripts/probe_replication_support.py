#!/usr/bin/env python3
"""Check whether source quantization preserves replication-derived F2 zeros.

Constructed inputs isolate a representation effect, not its frequency in a
trained network. Counts of zero K groups are not executed hardware savings.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional

from activation_pilot import ROOT, digest, revision, write_json
from producer_grid import quantize
from producer_grid_winograd import encode
from winograd_reference import input_tiles, transform_inputs, transforms


def examples() -> dict[str, torch.Tensor]:
    fixed = torch.tensor([[100., 1.125, .03125, 3.], [2., 7., .25, 1.],
                          [.5, 8., 32., .0625], [1., 2., 3., 4.]])
    generator = torch.Generator().manual_seed(769)
    gaussian = torch.randn(1, 32, 8, 8, generator=generator)
    jumps = torch.randn(1, 256, 7, 9, generator=generator)
    powers = torch.randint(-8, 9, (1, 1, 7, 9), generator=generator)
    return {name: values.bfloat16().float() for name, values in {
        "explicit": fixed[None, None].expand(1, 32, 4, 4).contiguous(),
        "gaussian": gaussian,
        "range-jumps": torch.ldexp(jumps, powers),
    }.items()}


def probe(base: torch.Tensor, *, spatial: int = 2, origin: int = 0, bits: int = 8):
    source = base.repeat_interleave(2, -2).repeat_interleave(2, -1)
    grid = quantize(source, spatial=spatial, origin=origin, bits=bits)
    reconstructed = grid.reconstructed()
    windows, _ = input_tiles(source, 2)
    encoded = encode(grid.windows(0, len(windows)), tile=2, working_bits=24)
    floating_windows, _ = input_tiles(reconstructed, 2)
    floating = transform_inputs(floating_windows, transforms(dtype=torch.float64))
    floating = functional.pad(floating, (0, (-base.shape[1]) % 256))
    floating_zero = ~floating.reshape(16, len(windows), -1, 256).ne(0).any(-1)
    integer_zero = ~encoded.codes.reshape(16, len(windows), -1, 256).ne(0).any(-1)
    structural = torch.tensor([row == 2 or column == 2 for row in range(4) for column in range(4)])
    first_copy = reconstructed[..., ::2, ::2].repeat_interleave(2, -2).repeat_interleave(2, -1)
    stats = {
        "spatial": spatial, "origin": origin, "bits": bits,
        "source_shape": list(source.shape), **grid.statistics(), **encoded.statistics,
        "changed_source_values": int(reconstructed.ne(source).sum()),
        "maximum_source_error": float((reconstructed - source).abs().max()),
        "copies_differing_from_first": int(reconstructed.ne(first_copy).sum()),
        "maximum_copy_disagreement": float((reconstructed - first_copy).abs().max()),
        "structurally_zero_groups_before_quantization": 7 * integer_zero.shape[1] * integer_zero.shape[2],
        "lost_structural_zero_groups_float": int((~floating_zero[structural]).sum()),
        "lost_structural_zero_groups_encoded": int((~integer_zero[structural]).sum()),
        "all_zero_groups_float": int(floating_zero.sum()),
        "all_zero_groups_encoded": int(integer_zero.sum()),
        "actual_hardware_work_elision_measured": False,
    }
    arrays = {"source": source.numpy(), "reconstructed": reconstructed.numpy(),
              "codes": encoded.codes.numpy(), "exponents": encoded.exponents.numpy(),
              "floating_coefficients": floating.numpy(), "floating_zero": floating_zero.numpy(),
              "encoded_zero": integer_zero.numpy()}
    return stats, arrays


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"schema": 1, "status": "running", "experiments": revision(ROOT),
              "torch": torch.__version__, "device": "cpu", "cases": [],
              "scope": "three constructed BF16-valued sources; nearest2 replication; no pretrained model",
              "source_sha256": {name: digest(ROOT / "scripts" / name) for name in (
                  "probe_replication_support.py", "producer_grid.py", "producer_grid_winograd.py",
                  "winograd_input_encoding.py", "winograd_reference.py")},
              "limitations": ["Constructed cases are not a prevalence estimate",
                              "FP64 transform is an independent support diagnostic, not proposed hardware",
                              "Zero groups require a legal gating/elision schedule before saving work",
                              "Metadata/cache/packing, observer retention and other graph consumers still cost"]}
    for name, base in examples().items():
        for spatial in (2, 4, 8):
            for bits in (4, 8):
                for origin in (0, -1):
                    stats, arrays = probe(base, spatial=spatial, origin=origin, bits=bits)
                    label = f"{name}-g{spatial}-a{bits}-o{origin}"
                    path = args.output / f"{label}.npz"
                    np.savez_compressed(path, **arrays)
                    report["cases"].append({"case": label, **stats,
                                            "arrays": str(path), "arrays_sha256": digest(path)})
                    write_json(args.output / "report.json", report)
                    print(label, stats["lost_structural_zero_groups_float"],
                          stats["lost_structural_zero_groups_encoded"], flush=True)
    report["status"] = "complete"
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
