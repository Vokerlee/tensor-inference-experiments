"""Price information about common descriptor error in a fixed class receiver."""

from collections import Counter
import json
from hashlib import sha256

import numpy as np

from compare_attention_task_receiver import DATA, K, POLICIES, normalized, queries, shifts, vote


PADDING = 1e-12
ANCHORS = 32


def cap_upper(score, length, cosine):
    orthogonal = np.sqrt(np.maximum(0.0, length*length - score*score))
    edge = cosine*score + np.sqrt(max(0.0, 1 - cosine*cosine))*orthogonal
    return np.where(score >= length * cosine, length, edge)


def cap_bounds(scores, radius):
    cosine = max(-1.0, 1 - radius*radius / 2)
    return (-cap_upper(-scores, 1.0, cosine) - PADDING,
            cap_upper(scores, 1.0, cosine) + PADDING)


def pair_constraints(scores, gallery, anchors, radius):
    anchor_vectors = gallery[anchors]
    squared = np.square(anchor_vectors).sum(axis=1)[:, None] + np.square(gallery).sum(axis=1)[None, :]
    lengths = np.sqrt(np.maximum(0.0, squared - 2*anchor_vectors @ gallery.T))
    gaps = scores[anchors, None] - scores[None, :]
    cosine = max(-1.0, 1 - radius*radius / 2)
    ahead = -cap_upper(-gaps, lengths, cosine) > PADDING
    ahead[np.arange(len(anchors)), anchors] = False
    excluded = ahead.sum(axis=0) >= K
    required = np.zeros(len(scores), dtype=bool)
    required[anchors] = ahead.sum(axis=1) >= len(scores) - K
    assert not np.any(excluded & required)
    return required, excluded


def constrained_vote(lower, upper, labels, target, required, excluded):
    # Enumerate the largest lower endpoint of the omitted candidates.
    # Known exclusions are still in the score ranking and must remain
    # below the cut. Known inclusions must reach the cut.
    classes = max(int(labels.max()), target) + 1
    worst = np.full(classes, -K, dtype=np.int64)
    found = False
    for cut in np.unique(np.sort(lower)[-(K + 1):]):
        if np.any(lower[excluded] > cut) or np.any(upper[required] < cut):
            continue
        mandatory = required | (lower > cut)
        optional = (upper >= cut) & ~mandatory & ~excluded
        needed = K - int(mandatory.sum())
        size = int(optional.sum())
        if not 0 <= needed <= size:
            continue
        found = True
        forced = np.bincount(labels[mandatory], minlength=classes)
        choices = np.bincount(labels[optional], minlength=classes)
        least = forced[target] + max(0, needed - (size - int(choices[target])))
        worst = np.maximum(worst, forced + np.minimum(choices, needed) - least)
    assert found, "a sound relaxation must retain the actual ranking"
    return bool(np.all(np.delete(worst, target) < 0))


def with_direction(scores, unit, reference, gallery, order, radius):
    axis = normalized(gallery[order[K - 1]] - gallery[order[K]])
    coefficient = float((reference - unit) @ axis)
    projection = gallery @ axis
    remaining = np.sqrt(max(0.0, radius*radius - coefficient*coefficient))
    center = scores + coefficient * projection
    width = np.sqrt(np.maximum(0.0, 1 - projection*projection)) * remaining + PADDING
    return center - width, center + width


def main():
    manifest = json.loads((DATA / "task-evidence.json").read_text())
    path = DATA / "gallery.npz"
    assert sha256(path.read_bytes()).hexdigest() == manifest["gallery_sha256"]
    with np.load(path, allow_pickle=False) as archive:
        gallery = archive["features"].astype(np.float64)
        labels = archive["labels"].astype(np.int64)
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
    totals = {policy: Counter() for policy in POLICIES}
    records = []
    for query in queries(manifest):
        reference = normalized(query["split_reference"])
        wide = gallery @ reference
        wide_ids = np.argsort(-wide, kind="stable")[:K]
        wide_label = vote(labels[wide_ids])
        assert wide_ids.tolist() == query["reference_neighbors"][0]
        for row in query["runs"]:
            policy = row["policy"]
            if policy not in totals:
                continue
            unit = normalized(row["output"])
            scores = gallery @ unit
            order = np.argsort(-scores, kind="stable")
            target = vote(labels[order[:K]])
            radius = float(np.linalg.norm(unit - reference)) + PADDING
            required, excluded = pair_constraints(scores, gallery, order[:ANCHORS], radius)
            mask = np.zeros(len(scores), dtype=bool)
            mask[wide_ids] = True
            assert np.all(mask[required]) and not np.any(mask[excluded])
            lo, hi = cap_bounds(scores, radius)
            dl, du = with_direction(scores, unit, reference, gallery, order, radius)
            lo_dir, hi_dir = np.maximum(lo, dl), np.minimum(hi, du)
            assert np.all(lo_dir <= wide) and np.all(wide <= hi_dir)
            flags = dict(
                box=bool(np.all(shifts(scores - radius, scores + radius, labels, target, K) < 0)),
                cap=bool(np.all(shifts(lo, hi, labels, target, K) < 0)),
                pairs=constrained_vote(lo, hi, labels, target, required, excluded),
                direction=constrained_vote(lo_dir, hi_dir, labels, target, required, excluded),
            )
            assert (not flags["box"] or flags["cap"]) and (not flags["cap"] or flags["pairs"])
            assert not flags["pairs"] or flags["direction"]
            assert target == wide_label or not any(flags.values())
            totals[policy].update({k: int(v) for k, v in flags.items()})
            records.append(dict(image=query["image_id"], policy=policy, required=int(required.sum()),
                                excluded=int(excluded.sum()), **flags))
    assert len(records) == 400
    assert {k: v["box"] for k, v in totals.items()} == {
        "uniform8": 25, "q4-k8-v8": 0, "q8-k4-v8": 0, "qkv4-balanced-r4": 0,
    }
    print(json.dumps(dict(results=records, totals=totals, anchors=ANCHORS), indent=2))


if __name__ == "__main__":
    main()
