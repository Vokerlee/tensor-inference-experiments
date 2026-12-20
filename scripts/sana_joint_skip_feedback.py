"""Enumerate matched skip and feedback formats at the finite SANA join."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest, round_bf16
from sana_fc2_feedback_precision import BLOCKS, CAPTURE, fetch_tensor, load_rows, open_tree, replay
from sana_feedback_format_menu import CUTS, LIMIT, N, PANELS, PATTERNS, WINDOW, count_mode, errors, outcome, panel_modes
from sana_skip_continuation_budget import ALIGNED, LINE, WORD, quantize


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-20-sana-feedback-format-menu/formats.json.gz"
BATCH = 1024
MARGINS = (8, 9)
RAW = PANELS * WORD


def gated(projection, gate):
    return round_bf16(round_bf16(projection) * gate)


def features(candidate, reference, centered):
    return np.stack((np.sum((candidate - reference)**2, axis=-1),
                     np.sum(candidate, axis=-1),
                     np.sum(candidate**2, axis=-1),
                     np.sum(candidate * centered, axis=-1)), axis=-1)


def capture(call, weight):
    source, raw, gate, native = load_rows(call)
    wide, _ = replay(source, weight, (), "fp32")
    full = gated(wide, gate)
    ref = round_bf16(raw + full)
    archived_error = outcome(round_bf16(raw + gated(native, gate)), ref)
    assert np.max(archived_error) < 1 / 128
    gates = []
    for modes in PATTERNS:
        projected, fallbacks = replay(source, weight, CUTS, modes)
        assert not any(any(items) for items in fallbacks)
        gates.append(gated(projected, gate))
    shape = (-1, PANELS, WINDOW)
    reshaped = raw.reshape(shape)
    for skip in [reshaped, quantize(reshaped, 127), quantize(reshaped, 7)]:
        assert np.isfinite(skip).all()
    return ref, [reshaped, quantize(reshaped, 127), quantize(reshaped, 7)], gates, full, dict(
        block=call["block"], arrays_sha256=call["arrays_sha256"], archive_error=float(archived_error.max()))


class Reference:
    def __init__(self, blocks):
        ref = np.concatenate([r[0] for r in blocks]).astype(np.float64)
        self.ref = ref
        self.skip = np.concatenate([r[1] for r in blocks], axis=1)
        self.addends = np.concatenate([r[2] for r in blocks], axis=1).reshape(4, -1, PANELS, WINDOW)
        self.exact_add = np.concatenate([r[3] for r in blocks]).reshape(-1, PANELS, WINDOW)
        centered = ref - np.mean(ref, axis=1, keepdims=True)
        square = np.sum(centered**2, axis=1)
        norm = np.sqrt(square / N + 1e-6)
        self.denominators = np.sum(ref**2, axis=1), norm, square / norm**2
        shaped = ref.reshape(-1, PANELS, WINDOW)
        center_panels = centered.reshape(-1, PANELS, WINDOW)
        total = round_bf16(self.skip[:, None] + self.addends[None, :]).astype(np.float64)
        solo = round_bf16(self.skip + self.exact_add).astype(np.float64)
        self.joint = features(total, shaped, center_panels).transpose(3, 0, 1, 2, 4)
        self.skip_features = features(solo, shaped, center_panels).transpose(2, 0, 1, 3)

    def verify(self, feedback, skip, row=None):
        rows = slice(None) if row is None else slice(row, row+1)
        chosen = np.stack([self.skip[mode, rows, panel] for panel, mode in enumerate(skip)], axis=1)
        add = np.stack([self.addends[mode, rows, panel] for panel, mode in enumerate(feedback)], axis=1)
        expected = self.ref[rows]
        solo_skip = round_bf16(chosen + self.exact_add[rows]).reshape(-1, N)
        solo_feedback = round_bf16(self.skip[0, rows] + add).reshape(-1, N)
        final = round_bf16(chosen + add).reshape(-1, N)
        joined = outcome(final, expected)
        assert np.max(joined) <= LIMIT + 1e-13
        s = outcome(solo_skip, expected)
        f = outcome(solo_feedback, expected)
        d_skip = chosen.astype(np.float64) - self.skip[0, rows]
        d_feedback = add.astype(np.float64) - self.exact_add[rows]
        cross = 2 * np.sum(d_skip * d_feedback, axis=(1, 2))
        return dict(max_joint=joined.max(axis=0).tolist(), max_skip=s.max(axis=0).tolist(),
                    max_feedback=f.max(axis=0).tolist(), pre_round_cross=[float(cross.min()), float(cross.max())],
                    cross_negative=int(np.count_nonzero(cross < 0)),
                    cross_positive=int(np.count_nonzero(cross > 0)))


def bank_bytes(masks):
    sizes = np.asarray(ALIGNED)[masks]
    changed = np.count_nonzero(masks, axis=1)
    tags = np.where(changed, LINE, 0)
    old = np.sum(sizes, axis=1) + tags
    ideal = np.sum(np.where(masks == 0, WORD, 2*sizes), axis=1) + 2*tags
    return old, ideal, ideal + WORD * changed


def record(best, key, score, entry):
    old = best.get(key)
    if old is None or score < old[0]:
        best[key] = (score, entry)


class Comparison:
    def __init__(self, reference, held):
        self.ref = reference
        self.held = held
        self.fixed = {}
        self.oracle = {}
        self.counts = {label: dict(evaluated=0, new_shared=0, isolated_unsafe_but_joint=0,
                                  standalone_pass_joint_fail=0) for label in ("raw", "one_skip", "full_skip")}

    def evaluate(self, modes, skips, joint_stats, feedback_errors, skip_errors, category):
        signed = np.stack(errors(joint_stats, *self.ref.denominators), axis=-1)
        good = np.max(signed, axis=-1) <= LIMIT
        triangle = np.max(feedback_errors + skip_errors, axis=-1) <= LIMIT
        isolated = (np.max(feedback_errors, axis=-1) <= LIMIT) & (np.max(skip_errors, axis=-1) <= LIMIT)
        # This control has the same output budget, grants a different split
        # for each row and adds the individual errors without cancellation.
        certified_joint = good & triangle
        equal = good & (np.max(feedback_errors, axis=-1) <= LIMIT/2) & (np.max(skip_errors, axis=-1) <= LIMIT/2)
        statistic = self.counts[category]
        statistic["evaluated"] += int(good.size)
        changed = np.any(skips != 0, axis=-1)
        statistic["new_shared"] += int(np.count_nonzero((good & ~triangle)[changed]))
        statistic["isolated_unsafe_but_joint"] += int(np.count_nonzero((good & ~isolated)[changed]))
        statistic["standalone_pass_joint_fail"] += int(np.count_nonzero((isolated & ~good)[changed]))
        n8, n16, _ = count_mode(modes)
        storage, traffic, late = bank_bytes(skips)
        for label, accepted in (("equal", equal), ("split", certified_joint), ("shared", good)):
            for margin in MARGINS:
                in_band = (n8 >= margin) & (n16 >= margin)
                if not in_band.any():
                    continue
                indexed = np.flatnonzero(in_band)
                minimum = int(storage[indexed].min())
                maximum = np.max(accepted[indexed], axis=0)
                for row_index in np.flatnonzero(maximum):
                    key = (label, margin, int(row_index))
                    if key in self.oracle and self.oracle[key][0][0] < minimum:
                        continue
                    legal = indexed[accepted[indexed, row_index]]
                    rank = np.lexsort((legal, -n8[legal] - n16[legal], traffic[legal], storage[legal]))
                    i = legal[rank[0]]
                    score = (int(storage[i]), int(traffic[i]), -int(n8[i]+n16[i]))
                    if key not in self.oracle or score < self.oracle[key][0]:
                        record(self.oracle, key, score, (modes[i].copy(), skips[i].copy(), late[i]))
                for group, rows in (("design", ~self.held), ("all", slice(None))):
                    keep = indexed[accepted[indexed][:, rows].all(axis=1)]
                    if not len(keep):
                        continue
                    rank = np.lexsort((keep, -n8[keep] - n16[keep], traffic[keep], storage[keep]))
                    i = keep[rank[0]]
                    score = (int(storage[i]), int(traffic[i]), -int(n8[i]+n16[i]))
                    record(self.fixed, (label, margin, group), score,
                           (modes[i].copy(), skips[i].copy(), late[i], accepted[i, self.held].copy()))

    def result(self):
        fixed = []
        for (criterion, margin, group), (score, entry) in sorted(self.fixed.items()):
            feedback, skip, late, held = entry
            rows = np.flatnonzero(~self.held) if group == "design" else np.arange(len(self.held))
            for row in rows:
                self.ref.verify(feedback, skip, int(row))
            for row in np.flatnonzero(self.held)[held]:
                self.ref.verify(feedback, skip, int(row))
            fixed.append(dict(criterion=criterion, min_int8=margin, fit=group, bytes=score[0], ideal_bus=score[1],
                              late_bus=int(late), feedback=feedback.tolist(), skip=skip.tolist(),
                              held_pass=int(np.count_nonzero(held))))
        oracle = []
        for (criterion, margin, row), (score, entry) in sorted(self.oracle.items()):
            feedback, skip, late = entry
            witness = self.ref.verify(feedback, skip, row)
            oracle.append(dict(criterion=criterion, min_int8=margin, row=row, bytes=score[0],
                               ideal_bus=score[1], late_bus=int(late), feedback=feedback.tolist(),
                               skip=skip.tolist(), witness=witness))
        return dict(counts=self.counts, fixed=fixed, oracle=oracle)


def feedback_sums(modes, table):
    values = np.zeros((len(modes), table.shape[-2], 4))
    for panel in range(PANELS):
        values += table[panel, modes[:, panel]]
    return values


def search(ref, held, anchor):
    compare = Comparison(ref, held)
    # Exhaustive feedback modes on raw skip and one changed skip panel.
    enums = [(panel, mode) for panel in range(PANELS) for mode in (1, 2)]
    zero = np.zeros((1, len(held), 2))
    skip_only = {point: np.stack(errors(ref.skip_features[point[0], point[1]]
                                       + sum(ref.skip_features[p, 0] for p in range(PANELS) if p != point[0]),
                                       *ref.denominators), axis=-1)[None] for point in enums}
    for start in range(0, 4**PANELS, BATCH):
        modes = panel_modes(np.arange(start, start + BATCH))
        # The reported choices are under the prior strongest layout or a
        # physically narrower checkpoint. Discard fewer-than-eight here.
        n8, n16, _ = count_mode(modes)
        modes = modes[(n8 >= min(MARGINS)) & (n16 >= min(MARGINS))]
        if not len(modes):
            continue
        masks = np.zeros_like(modes)
        baseline = feedback_sums(modes, ref.joint[:, 0])
        base_err = np.stack(errors(baseline, *ref.denominators), axis=-1)
        compare.evaluate(modes, masks, baseline, base_err, zero, "raw")
        for panel, mode in enums:
            masks[:, panel] = mode
            chosen = modes[:, panel]
            joined = baseline - ref.joint[panel, 0, chosen] + ref.joint[panel, mode, chosen]
            compare.evaluate(modes, masks, joined, base_err, skip_only[(panel, mode)], "one_skip")
            masks[:, panel] = 0

    # All skip masks on the strongest previously verified fixed feedback
    # pattern and the maximum-compression feedback pattern.
    for pattern in (anchor, [3] * PANELS):
        base = np.asarray(pattern)
        total_fb = feedback_sums(base[None], ref.joint[:, 0])
        feedback_errors = np.stack(errors(total_fb, *ref.denominators), axis=-1)
        for start in range(0, 3**PANELS, BATCH):
            ids = np.arange(start, min(start + BATCH, 3**PANELS))
            skips = ((ids[:, None] // (3**np.arange(PANELS))) % 3).astype(np.int8)
            both = np.zeros((len(skips), len(held), 4))
            solo = np.zeros_like(both)
            for panel in range(PANELS):
                both += ref.joint[panel, skips[:, panel], base[panel]]
                solo += ref.skip_features[panel, skips[:, panel]]
            skip_errors = np.stack(errors(solo, *ref.denominators), axis=-1)
            compare.evaluate(np.broadcast_to(base, skips.shape), skips, both, feedback_errors, skip_errors, "full_skip")
    return compare.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    anchors = json.loads(gzip.decompress(PARENT.read_bytes()))
    anchor = anchors["controls"][-1]["best"]["pattern"]
    manifest = CAPTURE / "report.json.gz"
    archived = json.loads(gzip.decompress(manifest.read_bytes()))
    assert archived["status"] == "complete" and archived["read_only_capture_matches_native_bytes"]
    url, size, header, parsed = open_tree(archived["checkpoint"])
    blocks, receipts = [], []
    for block in BLOCKS:
        entry = next(row for row in archived["weights"] if row["block"] == block)
        w, receipt = fetch_tensor(entry, url, size, header, parsed)
        receipts.append(receipt)
        for call in archived["calls"]:
            if call["block"] == block:
                blocks.append(capture(call, w))
    held = np.concatenate([np.full(len(b[0]), b[-1]["block"] != BLOCKS[0]) for b in blocks])
    result = search(Reference(blocks), held, anchor)
    output = dict(parent=digest(PARENT), capture=digest(manifest), weights=receipts,
                  tolerance=LIMIT, calls=[b[-1] for b in blocks], **result)
    args.output.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n")
    print(output["counts"], output["fixed"], flush=True)


if __name__ == "__main__":
    main()
