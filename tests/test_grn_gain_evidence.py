"""Exercise the complete native/parent/probe/audit evidence handoff offline."""

import json
from pathlib import Path
import sys

import numpy as np
from safetensors.numpy import save_file
from timm.layers.grn import GlobalResponseNorm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_grn_gain_placement as audit
import probe_grn_gain_placement as probe
import audit_grn_post_baselines as post_audit
import probe_grn_post_baselines as post_probe
from array_evidence_audit import array_identity, digest
from spatial_grn_replay import spatial


def test_real_framework_evidence_schema_and_all_fifteen_receivers(
    tmp_path, monkeypatch
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(20261204)
    x = rng.normal(size=(1, 4, 4, 5)).astype(np.float32)
    gamma = rng.uniform(-0.2, 0.3, 5).astype(np.float32)
    beta = rng.uniform(-0.5, 0.5, 5).astype(np.float32)
    w, b = rng.normal(size=(3, 5)).astype(np.float32), rng.normal(size=3).astype(
        np.float32
    )
    save_file({"mlp.fc2.weight": w, "mlp.fc2.bias": b}, tmp_path / "model.safetensors")
    layer = GlobalResponseNorm(5, eps=1e-6)
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy(gamma))
        layer.bias.copy_(torch.from_numpy(beta))
        native = layer(torch.from_numpy(x)).numpy()
    g = torch.from_numpy(x).norm(p=2, dim=(1, 2), keepdim=True)
    n = (g / (g.mean(-1, keepdim=True) + 1e-6)).numpy()
    np.savez(tmp_path / "source.npz", source=x, gamma=gamma, beta=beta, original_n=n)
    modes = np.full((1, 16), 8, np.uint8)
    modes[0, 1:4] = [0, 4, 6]
    np.savez(
        tmp_path / "modes.npz",
        **{name + "-widths": modes for name in ("basis-joint-t4", "basis-joint-t6")}
    )
    capture = dict(
        status="complete",
        experiments=dict(dirty=False),
        checkpoint=dict(
            repository="fixture",
            revision="local",
            files_sha256={"model.safetensors": digest(tmp_path / "model.safetensors")},
        ),
        calls=[
            dict(
                layer="mlp.grn",
                eps=1e-6,
                arrays="source.npz",
                arrays_sha256=digest(tmp_path / "source.npz"),
                native_output_identity=array_identity(native),
            )
        ],
    )
    capture_path = tmp_path / "capture.json"
    capture_path.write_text(json.dumps(capture))
    cases = []
    for name in ("raw5", "raw6", "raw8", "basis8", "basis-joint-t4", "basis-joint-t6"):
        value, _, _, _, transformed = audit.source(
            x, name, modes if "joint" in name else None
        )
        unit = (
            np.zeros((1, 4, 4, 1), np.float32)
            if transformed
            else np.ones((1, 4, 4, 1), np.float32)
        )
        if transformed:
            unit[0, 0, 0] = 4
        v = torch.from_numpy(value)
        changed = (
            v
            + torch.addcmul(
                torch.from_numpy(unit * beta),
                torch.from_numpy(gamma),
                v * torch.from_numpy(n),
            )
        ).numpy()
        if transformed:
            changed = spatial(changed, inverse=True)
        cases.append(
            dict(
                case=name,
                storage_bytes=123,
                metrics=dict(reconstructed_output_identity=array_identity(changed)),
            )
        )
    parent = dict(
        status="complete",
        experiments=dict(dirty=False),
        parent=dict(sha256=digest(capture_path)),
        calls=[
            dict(
                layer="mlp.grn",
                arrays="modes.npz",
                arrays_sha256=digest(tmp_path / "modes.npz"),
                cases=cases,
            )
        ],
    )
    transport_path = tmp_path / "transport.json"
    transport_path.write_text(json.dumps(parent))
    for module in (probe, audit, post_probe, post_audit):
        monkeypatch.setattr(module, "ROOT", tmp_path)
        monkeypatch.setattr(module, "local_checkpoint", lambda *args: tmp_path)
    out = tmp_path / "output"
    out.mkdir()
    calls = probe.run(capture_path, transport_path, out)
    candidate = dict(
        status="complete",
        experiments=dict(dirty=False),
        calls=calls,
        parents=[
            dict(report=p.name, sha256=digest(p))
            for p in (capture_path, transport_path)
        ],
    )
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps(candidate))
    checked = audit.check(capture_path, transport_path, candidate_path)
    assert len(checked) == 1 and checked[0]["cases"] == 12
    assert checked[0]["all_integer_outputs_byte_identical"]
    post_dir = tmp_path / "post"
    post_dir.mkdir()
    post_calls = post_probe.run(capture_path, post_dir)
    post_path = tmp_path / "post.json"
    post_path.write_text(
        json.dumps(
            dict(
                status="complete",
                experiments=dict(dirty=False),
                calls=post_calls,
                parent=dict(report=capture_path.name, sha256=digest(capture_path)),
            )
        )
    )
    post_checked = post_audit.check(capture_path, post_path)
    assert len(post_checked) == 1 and post_checked[0]["cases"] == 3
    assert post_checked[0]["all_integer_outputs_byte_identical"]
