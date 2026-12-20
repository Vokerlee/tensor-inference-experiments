"""Replay repeated N128 feedback through a long archived Wan contraction."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from grn_fc2_feedback_precision import FORMATS, PAYLOAD, convert, relative
from wan_endpoint_action_sets import CONTRAST, LIMITS
from wan_endpoint_projection_reuse import DIRECT, PROTOCOL, direct_output, get_weights, normed, window_inputs


TILE_K = 128
PATTERNS = {
    "once_8": (8,),
    "once_24": (24,),
    "twice_8_16": (8, 16),
    "twice_24_32": (24, 32),
    "periodic_8": tuple(range(8, 54, 8)),
    "periodic_2": tuple(range(2, 54, 2)),
}


def trace(terms, cuts, mode):
    state = np.zeros(terms.shape[1:], dtype=np.float32)
    formats = []
    total_delta = np.zeros(terms.shape[1:], dtype=np.float64)
    local_norm_sum = 0.0
    local_norms = []
    for k, product in enumerate(terms, 1):
        state = (state.astype(np.float64) + product).astype(np.float32)
        if k not in cuts:
            continue
        before = state.astype(np.float64)
        choices = []
        for i, row in enumerate(state):
            encoded = convert(row, mode)
            choice = mode if encoded is not None else "fp32"
            if encoded is not None:
                state[i] = encoded
            choices.append(choice)
        formats.append(choices)
        delta = state.astype(np.float64) - before
        total_delta += delta
        norm = float(np.linalg.norm(delta))
        local_norm_sum += norm
        local_norms.append(norm)
    return state, formats, total_delta, local_norm_sum, local_norms


def evaluate(raw, weight):
    inputs = raw[DIRECT].reshape(4, -1)
    filters = weight.transpose(2, 0, 1, 3).reshape(128, -1)
    assert inputs.shape == (4, TILE_K * 54)
    terms = inputs.T[:, :, None] * filters.T[:, None, :]
    wide, *_ = trace(terms, (), "fp32")
    direct = direct_output(raw[DIRECT], weight)
    reference = normed(wide.astype(np.float64))
    assert relative(reference, normed(direct)) < 1 / 4096
    contrast = CONTRAST @ reference
    outcomes = []
    for label, blocks in PATTERNS.items():
        cuts = tuple(i * TILE_K for i in blocks)
        for mode in FORMATS:
            output, saved, total_delta, sum_norms, local_norms = trace(terms, cuts, mode)
            if mode == "fp32":
                assert np.array_equal(output.view(np.uint32), wide.view(np.uint32))
            receiver = normed(output.astype(np.float64))
            contrast_error = relative(CONTRAST @ receiver, contrast)
            relative_rms = relative(receiver, reference)
            charged = sum((PAYLOAD[code] + 255) // 256 * 256 for choices in saved for code in choices)
            outcomes.append(dict(pattern=label, blocks=blocks, mode=mode, saved=saved,
                                 charged_bytes=charged, fp32_error=relative(output, wide),
                                 introduced_norm_sum=sum_norms, checkpoint_error_norms=local_norms,
                                 introduced_signed_norm=float(np.linalg.norm(total_delta)),
                                 arithmetic_interaction=float(np.linalg.norm(
                                     output.astype(np.float64) - wide - total_delta,
                                 )),
                                 rms_error=relative_rms, contrast_error=contrast_error,
                                 rms_pass=relative_rms <= LIMITS["rms"],
                                 contrast_pass=contrast_error <= LIMITS["contrast"]))
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = []
    for call, position, raw, blob in window_inputs():
        cases.append(dict(call=call, position=position, weight_sha256=sha256(blob).hexdigest(),
                          results=evaluate(raw, get_weights(blob, 128))))
        print(call, position, flush=True)
    data = dict(status="complete", protocol_sha256=sha256(PROTOCOL.read_bytes()).hexdigest(),
                script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), limits=LIMITS,
                k=TILE_K * 54, results=cases)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(data, indent=2) + chr(10))


if __name__ == "__main__":
    main()
