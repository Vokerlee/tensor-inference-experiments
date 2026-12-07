"""Selection boundaries: support semantics, short reductions and crop mapping."""

import pytest
from decoder_operator_scope import select
from post_control_geometry import geometry


def contracts():
    return {
        "large": dict(
            shape=dict(channels=512, outputs=512, height=256, width=256),
            active_planes=[True] * 16,
            layers=["large"],
        ),
        "medium": dict(
            shape=dict(channels=256, outputs=256, height=512, width=512),
            active_planes=[True] * 16,
            layers=["medium"],
        ),
        "short": dict(
            shape=dict(channels=128, outputs=128, height=1024, width=1024),
            active_planes=[True] * 16,
            layers=["short"],
        ),
        "resize": dict(
            shape=dict(channels=512, outputs=512, height=256, width=256),
            active_planes=[True] * 9 + [False] * 7,
            layers=["resize"],
        ),
    }


def test_scope_uses_support_and_hardware_geometry_with_actual_crop_shapes():
    crop = dict(latent_size=8, original_input_shape=[32, 32, 32])
    default = select(contracts(), "ordinary-c512", crop)
    broad = select(contracts(), "ordinary-full-k", crop)
    assert [r["layer"] for r in default["layers"]] == ["large"]
    assert [r["layer"] for r in broad["layers"]] == ["large", "medium"]
    assert broad["layers"][0]["input_shape"] == [1, 512, 64, 64]
    assert broad["layers"][1]["output_shape"] == [1, 256, 128, 128]


@pytest.mark.parametrize(
    "c,n,groups,panels",
    ((256, 256, 1, 2), (512, 512, 2, 4), (256, 512, 1, 4), (768, 256, 3, 2)),
)
def test_geometry_separates_reduction_groups_and_output_panels(c, n, groups, panels):
    g = geometry(dict(input_shape=[1, c, 8, 12], output_shape=[1, n, 8, 12]))
    assert (g.groups, g.panels) == (groups, panels)
    assert g.contexts == 16 * 4 * 6 * groups * panels
    assert g.starts == list(range(0, c, 256))


@pytest.mark.parametrize("c,n,h", ((128, 128, 8), (256, 129, 8), (256, 256, 6)))
def test_incomplete_geometry_rejects(c, n, h):
    with pytest.raises(ValueError):
        geometry(dict(input_shape=[1, c, h, 8], output_shape=[1, n, h, 8]))


def test_fractional_crop_does_not_silently_truncate_geometry():
    with pytest.raises(ValueError):
        select(
            contracts(),
            "ordinary-full-k",
            dict(latent_size=7, original_input_shape=[32, 33, 32]),
        )
