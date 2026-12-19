"""Audit top-k and class-vote contracts on frozen recognition descriptors."""

from collections import Counter
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

import numpy as np


DATA = Path(__file__).resolve().parents[1] / "reports" / "statistics" / "2026-11-24-attention-task" / "discovery"
POLICIES = ("uniform8", "q4-k8-v8", "q8-k4-v8", "qkv4-balanced-r4")
K = 5


def vote(labels):
    counts = Counter(map(int, labels))
    return next(int(label) for label in labels if counts[int(label)] == max(counts.values()))


def shifts(lower, upper, labels, target, k):
    """Return each competing class's maximum count advantage on the score box."""
    classes = max(int(labels.max()), target) + 1
    max_advantage = np.full(classes, -k, dtype=np.int64)
    # The maximum score lower bound outside any k-set must be one
    # of the highest k+1 lower endpoints. At its value t, all
    # lower endpoints above t are forced and selected upper
    # endpoints must reach t.
    for cut in np.unique(np.sort(lower)[-(k + 1):]):
        forced = lower > cut
        optional = (upper >= cut) & ~forced
        need = k - int(forced.sum())
        size = int(optional.sum())
        if not 0 <= need <= size:
            continue
        required = np.bincount(labels[forced], minlength=classes)
        choices = np.bincount(labels[optional], minlength=classes)
        least_vote = required[target] + max(0, need - (size - int(choices[target])))
        greatest_votes = required + np.minimum(choices, need)
        max_advantage = np.maximum(max_advantage, greatest_votes - least_vote)
    return delete_target(max_advantage, target)


def delete_target(values, target):
    return np.concatenate((values[:target], values[target + 1:]))


def finite_checks():
    rng = Random(21)
    checked = 0
    for _ in range(120):
        lower = np.array([rng.randrange(-5, 6) for _ in range(7)])
        upper = lower + np.array([rng.randrange(4) for _ in lower])
        labels = np.array([rng.randrange(3) for _ in lower])
        target = rng.randrange(3)
        scores = []
        for indices in combinations(range(len(lower)), 3):
            excluded = sorted(set(range(len(lower))) - set(indices))
            if upper[list(indices)].min() >= lower[excluded].max():
                counts = np.bincount(labels[list(indices)], minlength=3)
                scores.append(delete_target(counts - counts[target], target))
        assert np.array_equal(
            np.maximum.reduce(scores)[:int(labels.max()) + 1 - int(target <= labels.max())],
            shifts(lower, upper, labels, target, 3),
        ) if target <= int(labels.max()) else scores
        checked += 1
    scores = np.array([10, 9, 8, 7.05, 7, 6.95, 6.9])
    labels = np.array([0, 0, 0, 1, 2, 1, 2])
    lower, upper = scores - 0.1, scores + 0.1
    assert exact_prefix(lower, upper, np.arange(K)) == (False, False)
    assert np.all(shifts(lower, upper, labels, 0, K) < 0)
    return checked + 1


def normalized(values):
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    return vector / np.linalg.norm(vector)


def exact_prefix(lower, upper, selected):
    inside = np.zeros(len(lower), dtype=bool)
    inside[selected] = True
    fixed_set = lower[selected].min() > upper[~inside].max()
    fixed_order = fixed_set and bool(np.all(lower[selected[:-1]] > upper[selected[1:]]))
    return bool(fixed_set), bool(fixed_order)


def fixed_vote(lower, upper, selected, labels, target):
    inside = labels[selected]
    counts = Counter(map(int, inside))
    rivals = [label for label, count in counts.items() if label != target and count == counts[target]]
    champion = lower[selected[inside == target]].max()
    return all(champion > upper[selected[inside == rival]].max() for rival in rivals)


def queries(manifest):
    for shard in manifest["shards"]:
        path = DATA / shard["file"]
        assert sha256(path.read_bytes()).hexdigest() == shard["sha256"]
        with ZipFile(path) as z:
            for item in shard["members"]:
                payload = z.read(item["file"])
                assert sha256(payload).hexdigest() == item["sha256"]
                yield json.loads(gzip.decompress(payload))


def main():
    checks = finite_checks()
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
        wide_scores = gallery @ reference
        wide_ids = np.argsort(-wide_scores, kind="stable")[:K]
        wide_label = vote(labels[wide_ids])
        assert wide_ids.tolist() == query["reference_neighbors"][0]
        assert wide_label == query["reference_prediction"]
        for row in query["runs"]:
            policy = row["policy"]
            if policy not in totals:
                continue
            candidate = normalized(row["output"])
            scores = gallery @ candidate
            chosen = np.argsort(-scores, kind="stable")[:K]
            label = vote(labels[chosen])
            assert chosen.tolist() == row["neighbors"][0] and label == row["prediction"]
            radius = float(np.linalg.norm(candidate - reference)) + 1e-12
            lower, upper = scores - radius, scores + radius
            assert np.all(lower <= wide_scores) and np.all(wide_scores <= upper)
            order_set, order = exact_prefix(lower, upper, chosen)
            membership = order_set and fixed_vote(lower, upper, chosen, labels, label)
            vote_only = bool(np.all(shifts(lower, upper, labels, label, K) < 0))
            certified = bool(order or membership or vote_only)
            same_set = set(map(int, chosen)) == set(map(int, wide_ids))
            same_label = label == wide_label
            assert not certified or same_label
            row_metrics = dict(
                unchanged_label=same_label, unchanged_set=same_set,
                changed_set_same_label=same_label and not same_set,
                order_certificate=order, membership_certificate=bool(order or membership),
                vote_certificate=vote_only, combined_certificate=certified,
            )
            totals[policy].update({name: int(x) for name, x in row_metrics.items()})
            records.append(dict(image=query["image_id"], policy=policy, radius=radius, **row_metrics))
    assert len(records) == manifest["queries"] * len(POLICIES) == 400
    print(json.dumps(dict(finite_checks=checks, totals=totals, records=records), indent=2))


if __name__ == "__main__":
    main()
