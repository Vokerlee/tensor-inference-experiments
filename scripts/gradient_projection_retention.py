"""Check whether two late matrix queries admit a small common row basis."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from gradient_receiver_certificate import PARENT, SIZE
from gradient_stripe_retention import ARENA, K, REPORTS, ROWS, TOLERANCE, VECTOR, ceil_div, load_transfer


CERTIFICATE = REPORTS / "2026-12-20-gradient-receiver-certificate" / "result.json"
PRIME = 65521


def modular_rank(rows):
    residues = np.array([[value % PRIME for value in row] for row in rows], dtype=np.int64)
    rank = 0
    for column in range(residues.shape[1]):
        pivots = np.flatnonzero(residues[rank:, column])
        if not len(pivots):
            continue
        pivot = rank + int(pivots[0])
        residues[[rank, pivot]] = residues[[pivot, rank]]
        rest = residues[rank + 1:, column:]
        head = residues[rank, column:]
        factors = rest[:, 0] * pow(int(head[0]), -1, PRIME) % PRIME
        rest[:] = (rest - factors[:, None] * head) % PRIME
        rank += 1
        if rank == len(rows):
            break
    return rank


def bf16_output(values):
    bits = values.astype(np.float32).view(np.uint32)
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return rounded.view(np.float32)


def relative(observed, expected):
    return float(np.linalg.norm(observed.astype(np.float64) - expected) / np.linalg.norm(expected))


def errors(observed, expected):
    return dict(fp32=relative(observed.astype(np.float32), expected.astype(np.float32)),
                bf16=relative(bf16_output(observed), bf16_output(expected)))


def normalized_basis(gradients):
    joined = np.concatenate([g / np.linalg.norm(g) for g in gradients], axis=1)
    return np.linalg.svd(joined, full_matrices=False)[0]


def projection(activations, gradients, basis):
    # Store coefficients and state in the proposed FP32 representation.
    basis = basis.astype(np.float32).astype(np.float64)
    state = (basis.T @ activations).astype(np.float32).astype(np.float64)
    return [state.T @ (basis.T @ g).astype(np.float32).astype(np.float64) for g in gradients]


def price_rank(channels, width, rank):
    source = ROWS * channels * 2
    table = SIZE * rank * 4
    state = channels * rank * 4
    return dict(input_group=source, table=table, state=state, descriptor=64,
                peak=source + table + state + 64, late_k_groups=ceil_div(rank, VECTOR),
                early_projection_vectors=rank * ceil_div(channels, VECTOR),
                late_projection_vectors=rank * ceil_div(width, VECTOR))


def run():
    assert modular_rank([[0, 2], [4, 0]]) == 2
    assert modular_rank([[1, 2], [2, 4]]) == 1
    assert modular_rank([[PRIME, 0], [0, 1]]) == 1
    parent_data = PARENT.read_bytes()
    cert_data = CERTIFICATE.read_bytes()
    parent = json.loads(parent_data)
    stripe = json.loads(cert_data)["template_common"]["minimum"]
    transfer = load_transfer()
    release, _ = transfer.previous()
    shared, _ = release.previous()
    model = shared.load()
    offsets = parent["cohorts"]
    rows = parent["protocol"]["selected"]
    matrix, source, bias, _, metadata = model.captured(
        json.loads(model.PROTOCOL.read_text()), selected_rows=rows, return_source_exponent=True)
    channels, width = len(source[0]), len(matrix)
    cap_ranks = {
        str(cap): max(rank for rank in range(1, SIZE + 1) if price_rank(channels, width, rank)["peak"] <= cap)
        for cap in (stripe["peak"], ARENA)
    }
    sizes = {str(r): price_rank(channels, width, r) for r in sorted(set(cap_ranks.values()))}
    fitted = None
    cohorts = []
    for index, offset in enumerate(offsets):
        inputs = source[index * SIZE:(index + 1) * SIZE]
        output = [[model.dot(w, row) + b for w, b in zip(matrix, bias, strict=True)] for row in inputs]
        contrast = [transfer.contrast_gradient(values) for values in output]
        templates = (output, contrast)
        joined = [left + right for left, right in zip(*templates, strict=True)]
        ranks = [modular_rank(g) for g in (*templates, joined)]

        x = np.ldexp(np.asarray(inputs, dtype=np.float64), metadata["source_exponent"])
        gradients = [np.ldexp(np.asarray(g, dtype=np.float64), metadata["common_exponent"]) for g in templates]
        targets = [x.T @ g for g in gradients]
        normalized = np.concatenate([y / np.linalg.norm(y) for y in targets], axis=1)
        singular = np.linalg.svd(normalized, compute_uv=False)
        oracle = normalized_basis(gradients)
        if fitted is None:
            fitted = oracle

        stripe_rows = []
        for i, row in enumerate(inputs):
            residual = model.encoded(row, 8)
            stripe_rows.append([
                value if stripe["layout"][column // K] & (1 << (i // ROWS)) else value + delta
                for column, (value, delta) in enumerate(zip(row, residual, strict=True))
            ])
        stripe_x = np.ldexp(np.asarray(stripe_rows, dtype=np.float64), metadata["source_exponent"])
        static = [errors(stripe_x.T @ gradient, target)
                  for gradient, target in zip(gradients, targets, strict=True)]
        modes = {}
        for label in sizes:
            rank = int(label)
            modes[label] = dict(
                optimal_unrounded_pair_tail=float(np.linalg.norm(singular[rank:]) / np.linalg.norm(singular)),
                frozen=[errors(y, t) for y, t in zip(projection(x, gradients, fitted[:, :rank]), targets, strict=True)],
                oracle=[errors(y, t) for y, t in zip(projection(x, gradients, oracle[:, :rank]), targets, strict=True)],
            )
        cohorts.append(dict(offset=offset, rank_lower_bounds=ranks, static_stripe=static, projections=modes))
    return dict(
        status="complete", shape=dict(rows=SIZE, channels=channels, outputs=width),
        parent_sha256=sha256(parent_data).hexdigest(), certificate_sha256=sha256(cert_data).hexdigest(),
        modulus=PRIME, tolerance=1 / TOLERANCE, cap_ranks=cap_ranks, rank_prices=sizes,
        raw_bf16_bytes=SIZE * channels * 2,
        precomputed_pair_bytes={str(bits): 2 * channels * width * bits // 8 for bits in (16, 32)},
        raw_late_k_groups=ceil_div(SIZE, VECTOR), cohorts=cohorts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
