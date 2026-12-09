"""Shared receiver-box statistics; no model execution or precision policy."""

import numpy as np


def block_geometry(value, groups):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or not value.size or not np.isfinite(value).all():
        raise ValueError("a nonempty finite key-by-channel matrix is required")
    if groups <= 0 or value.shape[0] % groups:
        raise ValueError("groups must divide the key count")
    low, high = value.min(axis=0), value.max(axis=0)
    diameter = float(np.max(high - low))
    center = (high + low) / 2
    energy = float(np.square(value).sum())
    radii, displacements, residual_energy = [], [], 0.0
    width = value.shape[0] // groups
    for group in range(groups):
        rows = value[group * width : (group + 1) * width]
        gl, gh = rows.min(axis=0), rows.max(axis=0)
        anchor = (gl + gh) / 2
        radii.append(float(np.max(gh - gl) / 2))
        displacements.append(float(np.max(np.abs(anchor - center))))
        residual_energy += float(np.square(rows - rows.mean(axis=0)).sum())
    return dict(
        diameter=diameter,
        group_radii=radii,
        group_displacements=displacements,
        maximum_radius_over_diameter=max(radii) / diameter if diameter else 0,
        mean_radius_over_diameter=float(np.mean(radii)) / diameter if diameter else 0,
        removed_squared_norm_fraction=1 - residual_energy / energy if energy else 1,
    )


def summarize(values):
    array = np.asarray(values, dtype=np.float64)
    if not array.size:
        raise ValueError("cannot summarize an empty observation set")
    return dict(
        count=len(values),
        minimum=float(array.min()),
        median=float(np.median(array)),
        p90=float(np.quantile(array, 0.9)),
        maximum=float(array.max()),
    )
