"""Fixed-isolate1 receiver with separate isolated and remaining weight scales.

This is a stronger standard weight-grid control for the existing live activation
policy. It does not choose weights from activation data. Its explicit contract
rejects source modes that would mix unequal weight scales in raw integer roles.
"""

from dataclasses import dataclass

import numpy as np
import torch

from axis_batch_receiver import prepare as prepare_axis
from packed_inverse_receiver import PackedPrepared, replay as packed_replay
from packed_inverse_scatter import PackedInverseScatter
from three_plus_one_scales import isolate


@dataclass(frozen=True)
class IsolatedWeightPrepared(PackedPrepared):
    """Marker for beta_1 and a common beta_0/2/3 in each inverse column."""


class IsolatedWeightScatter(PackedInverseScatter):
    def _validate_weights(self, weights, mode, outlier):
        if np.any(mode != 2) or np.any(outlier != 1):
            raise ValueError("isolated weight grid requires fixed source isolate1")
        for j in range(4):
            if not np.all(weights[[j, j + 8, j + 12]] == weights[j]):
                raise ValueError("remaining weight coordinates must share a scale")

    def _isolated_weight(self, column, window):
        return self.weights[column + 4]


def weight_encoding(values, axis):
    encoded, _decision = isolate(values, axis=axis, index=1)
    return encoded


@torch.inference_mode()
def prepare(weight, bias=None, *, axis, shared_weights=True):
    if shared_weights is not True:
        raise ValueError("explicit isolated prepared-weight grouping required")
    base = prepare_axis(
        weight,
        bias,
        axis=axis,
        shared_weights=True,
        weight_encoding=weight_encoding,
    )
    return IsolatedWeightPrepared(**vars(base))


@torch.inference_mode()
def replay(
    patches,
    prepared,
    *,
    mode,
    precombine=False,
    forced_flags=None,
    allow_packing=True,
):
    if not isinstance(prepared, IsolatedWeightPrepared) or mode != "isolate-fixed1":
        raise ValueError("matching isolated weights and fixed source isolate1 required")
    return packed_replay(
        patches,
        prepared,
        mode=mode,
        precombine=precombine,
        forced_flags=forced_flags,
        collector_type=IsolatedWeightScatter,
        allow_packing=allow_packing,
    )


def configured(*, allow_packing):
    if type(allow_packing) is not bool:
        raise ValueError("explicit Boolean packing control required")

    def run(patches, prepared, *, mode, precombine=False, forced_flags=None):
        return replay(
            patches,
            prepared,
            mode=mode,
            precombine=precombine,
            forced_flags=forced_flags,
            allow_packing=allow_packing,
        )

    return run
