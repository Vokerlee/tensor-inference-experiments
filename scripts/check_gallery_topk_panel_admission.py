"""Measure whether a native top-five receiver can cancel dense gallery issues."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from compare_attention_task_receiver import DATA, K, normalized, queries, vote
from topk_feedback_contract import reference


WIDE = 128
SEEDS = (1, 2, 4)
ISSUE_TICKS = 4
SCAN = 32


def inputs():
    manifest_bytes = (DATA / "task-evidence.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    blob = DATA / "gallery.npz"
    assert sha256(blob.read_bytes()).hexdigest() == manifest["gallery_sha256"]
    with np.load(blob, allow_pickle=False) as archive:
        gallery = archive["features"].astype(np.float64)
        labels = archive["labels"]
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
    records = list(queries(manifest))
    assert len(records) == manifest["queries"]
    return sha256(manifest_bytes).hexdigest(), gallery, labels, records


def panels(order, width):
    return [order[start:start + width] for start in range(0, len(order), width)]


def maps(gallery, labels):
    ids = np.arange(len(gallery))
    fixed_similarity = gallery @ gallery.mean(axis=0)
    return dict(native=ids, label=np.lexsort((ids, labels)),
                centroid=np.lexsort((ids, -fixed_similarity)))


def scan(query, gallery, cuts):
    norms = {}
    prefixes = {}
    for cut in cuts:
        tail = np.linalg.norm(query[cut:]) * np.linalg.norm(gallery[:, cut:], axis=1)
        prefix = gallery[:, :cut] @ query[:cut]
        # Both inputs have unit L2 norm. Float64 error in each dot or
        # norm is small compared with this uniform guard for D <= 2048.
        # Apply the same FP32 rounding as the archived rank contract.
        norms[cut] = tail
        prefixes[cut] = prefix
    return norms, prefixes


def simulate(groups, wide_scores, norms, prefixes, cut, chunks, seeds, expected, *, bound, oracle):
    completed = []
    skipped = 0
    tested = 0
    issue_count = 0
    cutoff = float(wide_scores[expected[-1]]) if oracle else -float("inf")
    for group_id, ids in enumerate(groups):
        if group_id >= seeds:
            partial = prefixes[cut][ids]
            radius = norms[cut][ids]
            upper = (partial.max() + radius.max() if bound == "panel"
                     else (partial + radius).max()) + 1e-12
            issue_count += cut // WIDE
            tested += 1
            if np.float32(upper) < cutoff:
                assert float(wide_scores[ids].max()) < cutoff
                skipped += 1
                continue
            issue_count += chunks - cut // WIDE
        else:
            issue_count += chunks
        completed = reference(wide_scores, [*completed, *ids])
        if len(completed) == K and not oracle:
            cutoff = float(wide_scores[completed[-1]])
    assert completed == expected
    return dict(issues=issue_count, skipped=skipped, tested=tested)


def compact_last_issue(order, scores, norms, prefixes, cut, chunks, expected, *, oracle):
    """Use one full seed panel, then pack surviving 16-column strips."""
    seed = order[:WIDE]
    seeded = reference(scores, seed)
    threshold = scores[expected[-1]] if oracle else scores[seeded[-1]]
    remaining_groups = panels(order[WIDE:], 16)
    kept = []
    for ids in remaining_groups:
        upper = prefixes[cut][ids].max() + norms[cut][ids].max() + 1e-12
        if np.float32(upper) >= threshold:
            kept.extend(ids)
        else:
            assert scores[ids].max() < threshold
    assert reference(scores, [*seeded, *kept]) == expected
    last_width = len(scores) - len(seed)
    dense_remaining = -(-last_width // WIDE)
    compact_remaining = -(-len(kept) // WIDE)
    kept_strips = -(-len(kept) // 16)
    result = dict(final_dense=dense_remaining, final_compact=compact_remaining,
                  kept_strips=kept_strips, skipped_strips=len(remaining_groups) - kept_strips)
    result["saved_issue_ticks"] = (dense_remaining - compact_remaining) * ISSUE_TICKS
    # FP32 partials must remain addressable until their final issue.
    result["partial_bytes"] = last_width * 4
    result["priced_scan_ticks"] = -(-last_width // SCAN) + cut // SCAN
    result["dense_issues"] = chunks * (1 + dense_remaining)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    digest, gallery, labels, queries_in = inputs()
    count, dimension = gallery.shape
    assert dimension <= 2048 and np.all(abs(gallery) <= 1)
    cuts = tuple(range(WIDE, dimension, WIDE))
    assert cuts
    chunks = len(cuts) + 1
    orders = maps(gallery, labels)
    results = []
    for query in queries_in:
        vector = normalized(query["split_reference"])
        assert vector.shape == (dimension,) and np.all(abs(vector) <= 1)
        scores = (gallery @ vector).astype(np.float32)
        expected = reference(scores, range(len(scores)))
        assert expected == query["reference_neighbors"][0]
        assert vote(labels[expected]) == query["reference_prediction"]
        norms, prefixes = scan(vector, gallery, cuts)
        trial = {}
        for name, order in orders.items():
            groups = panels(order, WIDE)
            dense = len(groups) * chunks
            identity_bound = chunks * sum(bool(set(ids) & set(expected)) for ids in groups)
            for cut in cuts:
                for seed in SEEDS:
                    causal = simulate(groups, scores, norms, prefixes, cut, chunks, seed, expected,
                                      bound="panel", oracle=False)
                    # Serialize one scan of each tested panel and the query norm pass.
                    # Common exact ranking and output delivery are outside the price.
                    charged = (causal["issues"] * ISSUE_TICKS - (-dimension // SCAN)
                               + causal["tested"] * (WIDE // SCAN))
                    trial[f"{name}/{cut}/{seed}"] = dict(**causal, paid_ticks=charged)
                oracle = simulate(groups, scores, norms, prefixes, cut, chunks, 0, expected,
                                  bound="lane", oracle=True)
                trial[f"{name}/{cut}/oracle"] = dict(**oracle, identity_bound=identity_bound)
        fine = simulate(panels(orders["native"], 16), scores, norms, prefixes,
                        cuts[-1], chunks, 0, expected, bound="lane", oracle=True)
        compact = {
            name: {mode: compact_last_issue(order, scores, norms, prefixes, cuts[-1],
                                            chunks, expected, oracle=use_oracle)
                   for mode, use_oracle in (("causal", False), ("oracle", True))}
            for name, order in orders.items()
        }
        results.append(dict(dense_issues=dense, dense_ticks=dense * ISSUE_TICKS, trials=trial,
                            diagnostic_n16_skips=fine["skipped"], compact=compact))
    args.output.write_text(json.dumps(dict(manifest_sha256=digest, shape=[count, dimension],
                                           cuts=cuts, results=results),
                                     sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
