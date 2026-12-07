"""Bounded, hash-checked access to existing full-row receiver validation inputs.

Selected parameter panels are rehashed against an earlier complete receiver.
The earlier whole-weight scan is parent provenance, not repeated by this reader.
No network download or persistent tensor copy is performed.
"""

import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from bounded_bf16_parameters import Parameters
from experiment_evidence import complete_report, local_checkpoint


class ReceiverInputs:
    def __init__(self, root, receiver, native_parent):
        self.root = root
        self.parent = json.loads(receiver.read_text())
        assert self.parent["status"] == "complete" and len(self.parent["calls"]) == 12
        assert all(row["full_tensor_verified"] for row in self.parent["weights"])
        self.native = complete_report(native_parent)
        native_hash = digest(native_parent / "report.json")
        self.captured = {}
        for capture in self.parent["captures"]:
            directory = root / capture["directory"]
            assert digest(directory / "report.json") == capture["report_sha256"]
            report = complete_report(directory)
            assert report["parent_report_sha256"] == native_hash
            for call in report["calls"]:
                self.captured[call["step"], call["block"], call["operation"]] = (
                    directory,
                    call,
                )
        checkpoint = local_checkpoint(
            self.native["repository"], self.native["revision"]
        )
        self.reader = Parameters(
            checkpoint / "transformer",
            index_sha256=self.native["checkpoint_files_sha256"][
                "transformer/diffusion_pytorch_model.safetensors.index.json"
            ],
        )
        self.selected_parameters = []

    def cases(self):
        for old_weight in self.parent["weights"]:
            block, operation = old_weight["block"], old_weight["operation"]
            metadata = next(
                row
                for row in self.native["weights"]
                if row["block"] == block and row["operation"] == operation
            )
            tensor = self.reader.tensor(
                metadata["checkpoint_key"], shape=tuple(metadata["shape"])
            )
            weights, raw = self.reader.rows(tensor, 0, 128)
            assert raw == old_weight["all_payload_blocks"][0]["bf16_sha256"]
            assert tensor.header_sha256 == old_weight["header_sha256"]
            bias, bias_hash = self.reader.rows(
                self.reader.tensor(metadata["bias_key"], shape=(4096,)), 0, 128
            )
            assert bias_hash == old_weight["selected_bias_bf16_sha256"]
            self.selected_parameters.append(
                dict(
                    block=block,
                    operation=operation,
                    weight_bf16_sha256=raw,
                    bias_bf16_sha256=bias_hash,
                )
            )
            for step in (0, 49):
                directory, call = self.captured[step, block, operation]
                path = directory / call["arrays"]
                assert digest(path) == call["arrays_sha256"]
                with np.load(path) as arrays:
                    bits = arrays["bf16_bits"]
                    assert array_identity(bits) == call["bf16_bits_identity"]
                    values = (bits.astype(np.uint32) << 16).view(np.float32)
                previous = next(
                    row
                    for row in self.parent["calls"]
                    if (row["step"], row["block"], row["operation"])
                    == (step, block, operation)
                )
                assert previous["source_archive_sha256"] == call["arrays_sha256"]
                yield values, weights, bias, previous
