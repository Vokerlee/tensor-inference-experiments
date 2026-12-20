"""Audit exact W8 support on a dense E4M3 array with BF16 correction."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from attention_packet_operands import E4_CODES
from check_wan_fp8_precision_frontier import fp8_weights
from learned_wan_receiver_admission import PROTOCOL, files, read_npz, wan_weights


OUTPUTS = 128
HALF = 128
PANELS = 27


def fits_binary_scale():
    """Cover all binary shifts for nonzero signed INT8 and finite E4M3."""
    magnitudes = np.arange(129, dtype=np.int64)
    # E4_CODES is in units of 2**-9. A nonzero integer magnitude can fit
    # only if the shift from this lattice is between -17 and 7 inclusive.
    fits = []
    for shift in range(25):
        scaled_values = {value << shift for value in E4_CODES}
        fits.append([(int(magnitude) << 17) in scaled_values for magnitude in magnitudes])
    fits = np.array(fits)
    assert fits[:, 0].all()
    assert fits.any(axis=0).sum() == 41
    return fits


def incompatible_columns(magnitude):
    """Allow an arbitrary positive shared scale per half-column."""
    codes = set(E4_CODES)
    candidates = tuple(sorted(codes - {0}))
    rejected = np.zeros((PANELS, 2, OUTPUTS), dtype=np.bool_)
    for fragment, halves in enumerate(magnitude):
        for half, weights in enumerate(halves):
            for column, values in enumerate(weights.T):
                distinct = sorted(set(map(int, values)) - {0}, reverse=True)
                if not distinct:
                    continue
                anchor, *remainder = distinct
                admissible = candidates
                for value in remainder:
                    admissible = [
                        code for code in admissible
                        if (value * code) % anchor == 0 and value * code // anchor in codes
                    ]
                    if not admissible:
                        rejected[fragment, half, column] = True
                        break
    return rejected


def summarize(residual):
    halves = residual.reshape(PANELS, 2, HALF, OUTPUTS)
    half_coverage = halves.any(axis=(2, 3))
    # A hypothetical partition into 16 x 16 blocks is diagnostic only.
    subtiles = halves.reshape(PANELS, 2, 8, 16, 8, 16).any(axis=(3, 5))
    return dict(
        residual_scalars=int(np.count_nonzero(residual)),
        active_half_panels=int(half_coverage.sum()),
        active_subtiles_16x16=int(subtiles.sum()),
        half_panels_per_fragment=half_coverage.sum(axis=1).tolist(),
        corrected_k128_issue_units=int(PANELS + half_coverage.sum()),
        wide_k128_issue_units=2 * PANELS,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    payloads = files(spec)
    fits = fits_binary_scale()
    layers = {}
    for layer in sorted({layer for layer, _ in spec["pairs"]}):
        blob = payloads[f"{spec['weights']}/layer{layer:03d}-weights.npz"]
        raw, unit = wan_weights(blob, OUTPUTS)
        coded, _ = fp8_weights(raw, unit)
        chosen_residual = ((np.array(raw, dtype=np.int64) << 16)
                           != np.array(coded, dtype=np.int64)).transpose(0, 2, 1)
        _, code_bytes = read_npz(blob, "codes")
        signed = np.frombuffer(code_bytes, dtype=np.int8).reshape(PANELS, 2, HALF, 256)
        magnitude = np.abs(signed[..., :OUTPUTS].astype(np.int16))
        encodable = fits[:, magnitude]
        impossible = ~encodable.any(axis=0)
        # Allow a different multiplier for each column of each K128 half.
        # This is more freedom than the K256 issue and never forces a
        # correction that a shared binary multiplier would have avoided.
        column_scale = encodable.sum(axis=3).argmax(axis=0)
        selected = np.take_along_axis(encodable, column_scale[None, :, :, None, :], axis=0)[0]
        assert np.all(~impossible | ~selected)
        assert np.all(~impossible.reshape(chosen_residual.shape) | chosen_residual)
        incompatible = incompatible_columns(magnitude)
        assert not np.any(incompatible & selected.all(axis=2))
        layers[layer] = dict(
            arbitrary_scale_incompatible_columns=int(incompatible.sum()),
            arbitrary_scale_active_half_panels=int(incompatible.any(axis=2).sum()),
            nearest_archive=summarize(chosen_residual),
            best_binary_scale_per_half_column=summarize(~selected),
            individually_inexpressible=summarize(impossible),
        )

    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(protocol_sha256=sha256(protocol).hexdigest(),
                                           layers=layers, panels_per_layer=PANELS,
                                           weights_per_layer=PANELS * 2 * HALF * OUTPUTS),
                                     indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
