"""Local residual/interpolation controls on matched-input output observations.

Withheld high values are diagnostic references, never supplied to a runtime
geometry selector. Local error and observation counts do not prove task quality
or complete-path performance. Interpolation is a classical comparison control.
"""

import numpy as np


def metric(error, reference):
    error = np.asarray(error, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    mse = float(np.mean(error**2))
    energy = float(np.mean(reference**2))
    return {
        "rmse": float(np.sqrt(mse)),
        "maximum": float(np.abs(error).max()),
        "relative_rmse": float(np.sqrt(mse / energy)) if energy else None,
    }


def weights(nodes, target):
    """Classical Lagrange weights at a finite scalar target."""
    nodes = np.asarray(nodes, dtype=np.float64)
    if (
        nodes.ndim != 1
        or not nodes.size
        or not np.isfinite(nodes).all()
        or len(np.unique(nodes)) != len(nodes)
        or not np.isfinite(target)
    ):
        raise ValueError("finite distinct interpolation nodes and target required")
    return np.array(
        [
            np.prod([
                (target - other) / (node - other)
                for j, other in enumerate(nodes) if j != i
            ])
            for i, node in enumerate(nodes)
        ],
        dtype=np.float64,
    )


def channel_mean(value):
    """Project a BCHW field onto one constant per channel."""
    return np.asarray(value, dtype=np.float64).mean(axis=(0, 2, 3), keepdims=True)


def field_gate(high, low, times):
    """Evaluate three anchor positions; choose one using only time geometry.

    All values are finite BCHW observations on the same recorded high path.
    Withheld high values supply error/decomposition metrics only. Candidate
    corrections use the three low observations and the one selected high value.
    The paired and cache controls require different observations and costs.
    """
    high = [np.asarray(value, dtype=np.float64) for value in high]
    low = [np.asarray(value, dtype=np.float64) for value in low]
    times = np.asarray(times, dtype=np.float64)
    if not high or len(high) != len(low) or times.shape != (len(high),):
        raise ValueError("one high/low observation and timestep per call required")
    if high[0].ndim != 4 or any(
        value.shape != high[0].shape or not value.size or not np.isfinite(value).all()
        for value in (*high, *low)
    ):
        raise ValueError("finite nonempty BCHW observations of equal shape required")
    weights(times, times[-1])  # Validate even short traces without an observer.
    residual = [a - b for a, b in zip(low, high, strict=True)]
    steps = []
    for i, error in enumerate(residual):
        energy = float(np.sum(error**2))
        cosine = None
        if i:
            denominator = float(np.linalg.norm(error) * np.linalg.norm(residual[i - 1]))
            if denominator:
                cosine = float(np.sum(error * residual[i - 1]) / denominator)
        mean = channel_mean(error)
        steps.append({
            "step": i,
            "raw": metric(error, high[i]),
            "channel_mean_oracle_fraction": (
                float(np.mean(mean**2) / np.mean(error**2)) if energy else None
            ),
            "previous_residual_cosine": cosine,
        })
    if len(high) != 4:
        return {"steps": steps, "horizon": "four-point observer unavailable"}
    raw = metric(residual[-1], high[-1])
    candidates = []
    for anchor in (0, 1, 2):
        indices = [i for i in range(4) if i != anchor]
        w = weights([times[i] for i in indices], times[anchor])
        predicted = sum(c * low[i] for c, i in zip(w, indices, strict=True)) - high[anchor]
        curvature = sum(c * high[i] for c, i in zip(w, indices, strict=True)) - high[anchor]
        drift = sum(c * residual[i] for c, i in zip(w, indices, strict=True)) - residual[-1]
        if not np.allclose(
            residual[-1] - predicted, -curvature - drift, rtol=0, atol=1e-12
        ):
            raise ValueError("residual/curvature decomposition failed")
        paired = low[anchor] - high[anchor]
        row = {
            "anchor": anchor,
            "weights": w.tolist(),
            "weight_l1": float(np.abs(w).sum()),
            "raw": raw,
            "dense": metric(residual[-1] - predicted, high[-1]),
            "channel_mean": metric(residual[-1] - channel_mean(predicted), high[-1]),
            "paired_dense": metric(residual[-1] - paired, high[-1]),
            "paired_channel_mean": metric(residual[-1] - channel_mean(paired), high[-1]),
            "physical_curvature": metric(curvature, high[-1]),
            "residual_drift": metric(drift, high[-1]),
        }
        for key in ("dense", "channel_mean", "paired_dense", "paired_channel_mean"):
            row[key]["ratio_to_raw"] = (
                row[key]["rmse"] / raw["rmse"] if raw["rmse"] else None
            )
        candidates.append(row)
    # This selector consumes only known timestep geometry, never withheld H3.
    selected = min(
        candidates, key=lambda row: (row["weight_l1"], -row["anchor"])
    )["anchor"]
    cache_linear = sum(
        c * high[i]
        for c, i in zip(weights(times[[0, 2]], times[3]), (0, 2), strict=True)
    )
    cache_quadratic = sum(
        c * high[i]
        for c, i in zip(weights(times[:3], times[3]), (0, 1, 2), strict=True)
    )
    return {
        "steps": steps,
        "candidates": candidates,
        "geometry_selected_anchor": selected,
        "cache_linear": metric(cache_linear - high[-1], high[-1]),
        "cache_quadratic": metric(cache_quadratic - high[-1], high[-1]),
        "limits": [
            "Withheld high values evaluate controls; geometry selection does not use them",
            "Dense/mean correction, paid paired anchors and cache controls have distinct costs",
            "Local predictions on high-path inputs are not complete modified trajectories",
        ],
    }
