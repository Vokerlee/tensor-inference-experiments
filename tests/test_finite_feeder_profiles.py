import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import probe_finite_window_feeder as probe


def test_select_actual_aligned_shape_without_claiming_temporal_execution(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    base = dict(
        groups=1,
        channels=128,
        kernel=[3, 3],
        stride=[1, 1],
        dilation=[1, 1],
        input_shape=[1, 128, 8, 8],
    )
    invalid = dict(base, channels=129)
    temporal = dict(
        base,
        channels=512,
        kernel=[3, 3, 3],
        stride=[1, 1, 1],
        dilation=[1, 1, 1],
        input_shape=[1, 512, 3, 8, 8],
    )
    paths = []
    for model, calls in (("image", [invalid, base]), ("video", [temporal])):
        path = tmp_path / (model + ".json.gz")
        path.write_bytes(
            gzip.compress(
                json.dumps(
                    dict(model=model, geometry=dict(convolution_calls=calls))
                ).encode()
            )
        )
        paths.append(path)
    parents, selected = probe.selected_shapes(paths)
    assert len(parents) == len(selected) == 2
    assert selected[0]["operator_index"] == 1 and selected[0]["operator"] == base
    assert (
        selected[1]["operator"] == temporal and selected[1]["resident_channels"] == 512
    )
    assert "one temporal slice" in selected[1]["scope"]
