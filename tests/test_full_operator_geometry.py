"""Analytical domains and hostile HTTP responses, without model inference."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bounded_remote_parameters import decode, fetch_range
from full_operator_geometry import geometry, reconstruct_w8


def test_full_domain_can_restore_injectivity_lost_by_panel():
    weight = np.vstack((np.eye(192), np.eye(192)))
    full, _ = geometry(weight)
    panel, _ = geometry(weight[:128])
    assert full["linear"]["source_lambda_min"] == pytest.approx(2)
    assert panel["linear"]["source_lambda_min"] == 0


def test_centering_removes_square_full_space_lower_bound():
    record, _ = geometry(np.eye(3))
    assert record["linear"]["condition"] == 1
    assert record["centered"]["rank_cap"] == 2
    assert record["centered"]["condition"] is None


def test_centered_tall_domain_can_remain_injective():
    record, _ = geometry(np.vstack((np.eye(2), -np.eye(2))))
    assert record["centered"]["source_lambda_min"] == pytest.approx(2)


def test_condition_and_relative_limits_for_known_singular_values():
    record, _ = geometry(np.array([[3., 0.], [0., 1.], [0., 0.]]))
    linear = record["linear"]
    assert linear["condition"] == pytest.approx(3)
    assert linear["source_relative_limits"]["0.02"] == pytest.approx(0.02 / 3)
    source_angle = np.deg2rad(linear["source_angle_degrees"]["0.02"])
    assert 3 * np.tan(source_angle / 2) == pytest.approx(0.02 / np.sqrt(4 - 0.02**2))


def test_w8_ties_are_even_and_tail_has_separate_step():
    weight = np.zeros((2, 257))
    weight[0, :4] = [127, 0.5, 1.5, 2.5]
    weight[1, 256] = 0.125
    result, exponents = reconstruct_w8(weight)
    assert result[0, :4].tolist() == [127, 0, 2, 2]
    assert exponents == [0, -9]


def test_complete_domain_scales_are_not_per_panel_scales():
    weight = np.ones((256, 2)) * 0.125
    weight[-1, 0] = 128
    full, _ = reconstruct_w8(weight)
    panel, _ = reconstruct_w8(weight[:128])
    assert full[0, 0] == 0 and panel[0, 0] == 0.125


def test_bf16_and_f32_raw_decoding():
    for dtype, raw in [("BF16", np.array([0x3f80, 0xc000], dtype="<u2").tobytes()),
                       ("F32", np.array([1., -2.], dtype="<f4").tobytes())]:
        assert decode(raw, {"dtype": dtype, "shape": [2, 1]}).ravel().tolist() == [1, -2]


def test_nonfinite_raw_parameters_rejected():
    with pytest.raises(ValueError):
        decode(np.array([np.nan], dtype="<f4").tobytes(), {"dtype": "F32", "shape": [1]})


class Response:
    def __init__(self, status, content_range, data):
        self.status, self.headers, self.data = status, {"Content-Range": content_range}, data

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, size):
        return self.data[:size]


@pytest.mark.parametrize("status,content_range,data", [
    (200, "", b"ab"), (206, "bytes 0-1/20", b"ab"),
    (206, "bytes 2-3/20", b"a"), (206, "bytes 2-3/20", b"abc"),
])
def test_range_fails_closed_on_ignored_wrong_or_changed_response(status, content_range, data):
    with patch("urllib.request.urlopen", return_value=Response(status, content_range, data)):
        with pytest.raises(ValueError):
            fetch_range("https://example.test/weights", 2, 2)
