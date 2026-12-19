"""Measure admissible actions within equal early-code neighborhoods."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from wan_endpoint_projection_reuse import (
    DIRECT, FILTER, PROTOCOL, RETURN, TILES, TRANSFORM, direct_output, forward, get_weights,
    normed, quantize, scale_for, window_inputs,
)


N = 128
LIMITS = {"rms": 1 / 128, "contrast": 1 / 16}
CONTRAST = np.array((-0.5, 0.5, -0.5, 0.5))
ACTIONS = ("wide", "direct8", "plane8", "endpoint8")
ISSUES = np.array((216, 108, 72, 81))
DIRECT_TICKS = 3510
ENDPOINT_TICKS = 4887
STOCK_TICKS = 5656
READY_TICKS = np.array((DIRECT_TICKS, DIRECT_TICKS, STOCK_TICKS, ENDPOINT_TICKS))
AVAILABILITY = {"raw_retained": np.array((True, True, True, True)),
                "endpoint_only": np.array((False, True, False, True))}


def reference_and_candidates(raw, weight):
    reference = direct_output(raw[DIRECT], weight)
    direct = direct_output(quantize(raw[DIRECT], 8), weight)
    transformed = np.einsum("pd,dknc->pknc", FILTER, weight, optimize=True)
    planes = quantize(forward(raw[TILES], TRANSFORM), 8)
    products = np.einsum("bpkc,pknc->bpn", planes, transformed, optimize=True)
    adaptive = np.einsum("jp,bpn->bjn", RETURN, products, optimize=True).reshape(4, -1)
    endpoint = np.einsum("tkc,knc->tn", quantize(raw[::2], 8), weight[0], optimize=True)
    modified = products.copy()
    modified[:, 0] = endpoint[:-1] - endpoint[1:]
    reuse = np.einsum("jp,bpn->bjn", RETURN, modified, optimize=True).reshape(4, -1)
    # This wide diagnostic rounds each decoded-real projection once to
    # FP32. It is not a trace of a particular hardware accumulation tree.
    wide = reference.astype(np.float32).astype(np.float64)
    return reference, np.stack((wide, direct, adaptive, reuse))


def settings(raw):
    early, late = raw[0], raw[2]
    early_scale = scale_for(early[None], 127)[0][:, None]
    late_scale = scale_for((early-late)[None], 127)[0][:, None]
    return early, late, early_scale, late_scale


def neighbors(base):
    early, late, early_scale, late_scale = base
    codes = early.astype(np.float32).view(np.uint32) >> 16
    peak = np.max(np.abs(early), axis=-1, keepdims=True)
    late_peak = np.max(np.abs(early - late), axis=-1, keepdims=True)
    observed = np.rint(early / early_scale)
    given = np.rint((early - late) / late_scale)
    positions = []
    alternatives = []
    deltas = []
    for sign in (-1, 1):
        next_codes = (codes.astype(np.int64) + sign) & 0xFFFF
        candidate = (next_codes.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        candidate_code = np.rint((candidate - late) / late_scale)
        # Keep all old extremal lanes untouched. Every valid combination
        # of these changes preserves both original covering scales.
        valid = (np.isfinite(candidate) & (np.abs(early) < peak)
                 & (np.abs(candidate) < peak) & (np.abs(early-late) < late_peak)
                 & (np.abs(candidate-late) < late_peak)
                 & (candidate != early) & (np.rint(candidate / early_scale) == observed))
        selected = np.flatnonzero(valid)
        positions.extend(selected.tolist())
        alternatives.extend(candidate.ravel()[selected].tolist())
        deltas.extend(((candidate_code - given) * late_scale).ravel()[selected].tolist())
    return np.array(positions, dtype=np.int64), np.asarray(alternatives), np.asarray(deltas)


def relative_scores(reference, candidates):
    """The last two axes of every tensor are temporal rows and channels."""
    truth = normed(reference)
    residual = normed(candidates) - truth[:, None]
    rms = np.linalg.norm(residual, axis=(-2, -1)) / np.linalg.norm(truth, axis=(-2, -1))[:, None]
    shift = np.einsum("t,batn->ban", CONTRAST, residual)
    reference_shift = np.einsum("t,btn->bn", CONTRAST, truth)
    contrast = np.linalg.norm(shift, axis=-1) / np.linalg.norm(reference_shift, axis=-1)[:, None]
    return np.stack((rms, contrast), axis=1)


def updated_scores(reference, candidates, raw_delta, plane_delta):
    count = raw_delta.shape[0]
    target = np.broadcast_to(reference, (count, *reference.shape)).copy()
    outputs = np.broadcast_to(candidates, (count, *candidates.shape)).copy()
    target[:, 0] += raw_delta
    outputs[:, 0, 0] = target[:, 0].astype(np.float32)
    outputs[:, 2, 0] += plane_delta
    return relative_scores(target, outputs)


def directional_combinations(indices, single, original, plane):
    """Construct collective in-cell examples without moving either threshold."""
    selected = set()
    for metric in range(single.shape[1]):
        for action in (1, 2, 3):
            values = single[:, metric, action] - original[metric, action]
            for sign in (-1, 1):
                order = np.argsort(sign * values, kind="stable")
                picked = {}
                for i in order:
                    if sign * values[i] >= 0:
                        break
                    picked.setdefault(int(indices[i]), int(i))
                if picked:
                    selected.add(tuple(sorted(picked.values())))
    if len(plane):
        selected.add((int(np.argmax(np.abs(plane))),))
    return sorted(selected)


def balanced_combinations(indices, single, original, first, alternatives):
    """Preserve both signed residual sum and residual L1 in each tap."""
    errors = (first - quantize(first[None], 8)[0]).ravel()
    departures = alternatives - first.ravel()[indices]
    buckets = {}
    for i, index in enumerate(indices):
        before = errors[index]
        after = before + departures[i]
        if before * after <= 0:
            continue
        key = (int(index // 256), abs(float(departures[i])), before > 0)
        pair = buckets.setdefault(key, ([], []))
        pair[int(departures[i] < 0)].append(i)
    output = set()
    for metric in range(single.shape[1]):
        for action in (1, 2, 3):
            values = single[:, metric, action] - original[metric, action]
            for sign in (-1, 1):
                selected = []
                used = set()
                for positive, negative in buckets.values():
                    left = sorted(positive, key=lambda i: sign * values[i])
                    right = sorted(negative, key=lambda i: sign * values[i])
                    for j in left:
                        if int(indices[j]) in used:
                            continue
                        k = next((i for i in right
                                  if int(indices[i]) not in used and indices[i] != indices[j]), None)
                        if k is None or sign * (values[j] + values[k]) >= 0:
                            continue
                        selected.extend((j, k))
                        used.update((int(indices[j]), int(indices[k])))
                if selected:
                    output.add(tuple(sorted(selected)))
    return sorted(output)


def audit_witness(raw, weight, base, indices, values, computed, selection, balanced=False):
    early, late, early_scale, late_scale = base
    alternative = raw.copy()
    updated = alternative[0].reshape(-1)
    updated[indices[list(selection)]] = values[list(selection)]
    np.testing.assert_array_equal(scale_for(alternative[0:1], 127)[0], early_scale[:, 0])
    np.testing.assert_array_equal(scale_for((alternative[0]-late)[None], 127)[0], late_scale[:, 0])
    encoded = quantize(early[None], 8)[0]
    np.testing.assert_array_equal(quantize(alternative[0:1], 8)[0], encoded)
    if balanced:
        old_error = early - encoded
        new_error = alternative[0] - encoded
        np.testing.assert_allclose(old_error.sum(axis=-1), new_error.sum(axis=-1), atol=1e-13)
        np.testing.assert_allclose(np.abs(old_error).sum(axis=-1),
                                   np.abs(new_error).sum(axis=-1), atol=1e-13)
    ref, actions = reference_and_candidates(alternative, weight)
    independent = relative_scores(ref[None], actions[None])[0]
    np.testing.assert_allclose(computed, independent, rtol=2e-8, atol=2e-11)
    return dict(changed=len(selection), balanced=balanced, alternative_sha256=sha256(alternative[0].tobytes()).hexdigest(),
                scores=independent.tolist())


def evaluate(raw, weight):
    reference, candidates = reference_and_candidates(raw, weight)
    base = settings(raw)
    indices, values, plane = neighbors(base)
    originals = relative_scores(reference[None], candidates[None])[0]
    mu = raw[0].ravel()
    weight_rows = weight[0].transpose(0, 2, 1).reshape(-1, N)
    directions = weight_rows[indices]
    raw_delta = (values - mu[indices])[:, None] * directions
    plane_delta = plane[:, None] * directions
    single = np.concatenate([updated_scores(reference, candidates, raw_delta[i:i+128], plane_delta[i:i+128])
                             for i in range(0, len(indices), 128)], axis=0) if len(indices) else np.empty((0, 2, 4))
    combos = set(directional_combinations(indices, single, originals, plane))
    thresholds = np.array(tuple(LIMITS.values()))[:, None]
    status = single <= thresholds
    observed = originals <= thresholds
    audited_masks = set()
    for i, decision in enumerate(status):
        key = decision.tobytes()
        if np.any(decision != observed) and key not in audited_masks:
            combos.add((i,))
            audited_masks.add(key)
    balanced = balanced_combinations(indices, single, originals, raw[0], values)
    combination_scores = []
    balanced_scores = []
    witnesses = []
    for selection in sorted(combos | set(balanced)):
        chosen = list(selection)
        score = updated_scores(reference, candidates, raw_delta[chosen].sum(axis=0, keepdims=True),
                               plane_delta[chosen].sum(axis=0, keepdims=True))[0]
        is_balanced = selection in balanced
        witnesses.append(audit_witness(raw, weight, base, indices, values, score,
                                       selection, balanced=is_balanced))
        combination_scores.append(score)
        if is_balanced:
            balanced_scores.append(score)
    all_scores = np.concatenate((originals[None], single, np.asarray(combination_scores).reshape(-1, 2, 4)))
    restricted = np.concatenate((originals[None], np.asarray(balanced_scores).reshape(-1, 2, 4)))
    return dict(single_changes=len(single), late_plane_changes=int(np.count_nonzero(plane)),
                witness_sets=witnesses, native_scores=originals.tolist(),
                summaries=summarize(all_scores), balanced_summaries=summarize(restricted))


def summarize(all_scores):
    summaries = []
    for index, (metric, threshold) in enumerate(LIMITS.items()):
        passes = all_scores[:, index] <= threshold
        for contract, legal in AVAILABILITY.items():
            decisions = passes & legal
            intersection = np.all(decisions, axis=0)
            union = np.any(decisions, axis=0)
            frontier = {
                name: cheapest(decisions, intersection, cost)
                for name, cost in (("issues", ISSUES), ("calendar", READY_TICKS))
            }
            summaries.append(dict(
                metric=metric, threshold=threshold, contract=contract,
                native=[name for name, good in zip(ACTIONS, decisions[0], strict=True) if good],
                always=[name for name, good in zip(ACTIONS, intersection, strict=True) if good],
                sometimes=[name for name, good in zip(ACTIONS, union & ~intersection, strict=True) if good],
                minimum=all_scores[:, index].min(axis=0).tolist(),
                maximum=all_scores[:, index].max(axis=0).tolist(),
                distinct_sets=int(np.unique(decisions, axis=0).shape[0]), **frontier,
            ))
    return summaries


def cheapest(allowed, common, costs):
    row_costs = np.min(np.where(allowed, costs, np.inf), axis=1)
    oracle = row_costs[np.isfinite(row_costs)]
    best = int(min(costs[common])) if np.any(common) else None
    return dict(common_cost=best, min_oracle=int(oracle.min()) if len(oracle) else None,
                max_oracle=int(oracle.max()) if len(oracle) else None,
                unresolved=int(len(row_costs) - len(oracle)),
                oracle_strictly_better=int(np.count_nonzero(row_costs < best)) if best is not None else None)


def whole_archive(rows, family):
    summaries = []
    for metric in LIMITS:
        for contract in AVAILABILITY:
            cases = [next(s for s in row[family] if (s["metric"],s["contract"]) == (metric,contract))
                     for row in rows]
            common = set(ACTIONS).intersection(*(set(c["always"]) for c in cases))
            summaries.append(dict(
                metric=metric, contract=contract, global_static_actions=sorted(common),
                different_sets=sum(c["distinct_sets"] > 1 for c in cases),
                forced_issues=sum(c["issues"]["oracle_strictly_better"] not in (0, None) for c in cases),
                forced_calendar=sum(c["calendar"]["oracle_strictly_better"] not in (0, None) for c in cases),
                without_common=sum(not c["always"] for c in cases),
            ))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [dict(call=call, position=position, **evaluate(raw, get_weights(packed, N)))
            for call, position, raw, packed in window_inputs()]
    if len(rows) != 12:
        raise ValueError("the archived overlap sample changed")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status="complete", source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  protocol_sha256=sha256(PROTOCOL.read_bytes()).hexdigest(),
                  actions=ACTIONS, issue_counts=ISSUES.tolist(), modeled_ticks=READY_TICKS.tolist(),
                  limits=LIMITS, cases=rows, aggregate=whole_archive(rows, "summaries"),
                  balanced_aggregate=whole_archive(rows, "balanced_summaries"))
    (args.output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
