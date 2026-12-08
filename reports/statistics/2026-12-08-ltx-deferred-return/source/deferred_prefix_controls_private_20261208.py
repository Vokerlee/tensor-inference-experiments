"""Known FP32 compute plus the same exact compact-state lattice control."""

from collections import Counter
import hashlib

import numpy as np

from fp32_lattice_codec import lattice_integers


def compact_fp32(partials, exponents, reference, cohort):
    rows, groups, columns = partials.shape
    panels = columns // 128
    q = np.zeros((rows, panels, 128), np.int32)
    exponent = np.full((rows, panels), 32767, np.int32)
    active = np.ones((rows, panels), bool)
    consumed = np.zeros_like(q, dtype=np.float32)
    ordinary = np.zeros_like(consumed)
    prefixes = np.zeros((rows, panels), np.int16)
    count = Counter(contexts=rows * panels, raw_vectors=rows * panels * groups,
                    fp32_near_core_returns=rows * panels)
    events = []
    for group in range(groups):
        incoming = partials[:, group].reshape(rows, panels, 128)
        scaled = np.ldexp(incoming.astype(np.float32), exponents[:, group, :, None])
        ordinary += scaled
        grid = np.minimum(exponent, exponents[:, group])
        old = np.ldexp(q.astype(np.float32), exponent[..., None])
        updated = old + scaled
        candidate, flags = lattice_integers(updated.reshape(-1, 128), grid.reshape(-1))
        candidate = candidate.reshape(q.shape)
        fit = flags.all(axis=-1).reshape(active.shape)
        if cohort > 1:
            fit = np.repeat(fit.reshape(rows // cohort, cohort, panels).all(axis=1), cohort, axis=0)
        keep = active & fit
        flush = active & ~fit
        direct = ~active
        consumed[flush] += updated[flush]
        consumed[direct] += scaled[direct]
        prefixes[active] += 1
        count["fp32_lane_adds"] += int(active.sum()) * 128
        count["lattice_value_admissions"] += int(active.sum()) * 128
        count["prefix_flush_returns"] += int(flush.sum())
        count["direct_returns"] += int(direct.sum())
        count["first_failures"] += int(flush.sum())
        q[keep], exponent[keep] = candidate[keep], grid[keep]
        active[flush] = False
        reconstructed = consumed.copy()
        reconstructed[active] += np.ldexp(q[active].astype(np.float32), exponent[active, None])
        assert reconstructed.tobytes() == ordinary.tobytes()
        events.append(dict(group=group, accepted=int(keep.sum()), first_failures=int(flush.sum()),
                           flush_returns=int(flush.sum()), direct_returns=int(direct.sum()), live=int(active.sum())))
    consumed[active] += np.ldexp(q[active].astype(np.float32), exponent[active, None])
    count["final_prefix_returns"] = int(active.sum())
    count["candidate_returns"] = count["prefix_flush_returns"] + count["direct_returns"] + count["final_prefix_returns"]
    count["returns_avoided"] = count["raw_vectors"] - count["candidate_returns"]
    assert consumed.reshape(rows, columns).tobytes() == reference.tobytes()
    return dict(counts=dict(count), prefix_length_histogram=np.bincount(prefixes.reshape(-1), minlength=groups + 1).tolist(),
                prefix_lengths=prefixes.tolist(), final_fp32_sha256=hashlib.sha256(consumed.tobytes()).hexdigest(),
                every_prefix_byte_exact=True, events=events)
