"""Check position-dependent static masks on the connected LTX convolution."""

import argparse
from pathlib import Path

import numpy as np

from array_evidence_audit import round_bf16
from ltx_native_silu_order import CHANNELS, MASKS, PANEL, bf16_receiver, fixed_lifetimes
from ltx_silu_conv_precision_transfer import RELATIVE_LIMIT, ROW_LIMIT, row_error, run_studies, windows


BUDGET = 1536
ENLARGED = 1664
BATCH = 32


class Field:
    def __init__(self, menus, inverses, gain, shift, native, kernel, bias, wide, profile):
        self.native = native
        self.kernel = kernel
        self.bias = bias
        self.wide = wide
        self.target = round_bf16(wide).astype(np.float64)
        self.limit_squared = RELATIVE_LIMIT**2 * np.mean(self.target**2, axis=-1)
        self.profile = profile
        self.peak, self.ticks = (np.stack(rows) for rows in zip(*[
            fixed_lifetimes(panels, profile, return_peak=True) for panels, _ in menus], strict=True))
        self.square = np.zeros_like(self.peak, dtype=np.float64)
        self.deltas = []
        input_abs = float(np.max(np.abs(native)))
        for i in range(MASKS.shape[1]):
            span = slice(i * PANEL, (i + 1) * PANEL)
            exact = native[..., span]
            delta = [np.zeros(exact.shape), np.zeros(exact.shape)]
            for mode in (2, 3):
                values = np.stack([options[i][mode] for _, options in menus])
                received = bf16_receiver(values, inverses, gain[span], shift[span]).reshape(exact.shape)
                input_abs = max(input_abs, float(np.max(np.abs(received))))
                change = received.astype(np.float64) - exact
                loss = np.sum(change.reshape(-1, PANEL)**2, axis=1)
                self.square[:, MASKS[:, i] == mode] += loss[:, None]
                delta.append(change)
            self.deltas.append(delta)
        term = (4 * kernel.shape[0] + 8) * np.finfo(np.float64).eps
        self.guard = 16 * term / (1 - term) * (input_abs * np.abs(kernel).sum(axis=0) + np.abs(bias))

    def eligible(self, region, cap):
        covered = region.ravel()
        return np.flatnonzero(np.all(self.peak[covered] <= cap, axis=0)
                              & np.all(self.square[covered] <= CHANNELS * ROW_LIMIT**2, axis=0))

    def responses(self, region, choices):
        out = np.zeros((len(choices), *self.wide.shape), dtype=np.float64)
        for i, delta in enumerate(self.deltas):
            columns = slice(i * PANEL * 27, (i + 1) * PANEL * 27)
            for mode in (2, 3):
                assigned = MASKS[choices, i] == mode
                if assigned.any():
                    out[assigned] += windows(delta[mode] * region[..., None]) @ self.kernel[columns]
        return out

    def direct(self, regions, ids):
        field = self.native.astype(np.float64).copy()
        counts = []
        for region, index in zip(regions, ids, strict=True):
            for i, mode in enumerate(MASKS[index]):
                channels = slice(i * PANEL, (i + 1) * PANEL)
                field[..., channels][region] += self.deltas[i][mode][region]
            counts.append((int(self.peak[region.ravel(), index].max()),
                           int(self.ticks[region.ravel(), index].max())))
        local = row_error(field, self.native)
        relative = row_error(round_bf16(windows(field) @ self.kernel + self.bias), self.target)
        failures = relative**2 > self.limit_squared
        return dict(ids=list(map(int, ids)), masks=MASKS[list(ids)].tolist(),
                    peak=max(x[0] for x in counts), ticks=max(x[1] for x in counts),
                    local_fail=int(np.count_nonzero(local > ROW_LIMIT)),
                    receiver_fail=int(np.count_nonzero(failures)),
                    relative_max=float(max(relative / np.sqrt(self.limit_squared) * RELATIVE_LIMIT)))

    def search(self, regions, cap):
        choices = [self.eligible(region, cap) for region in regions]
        assert sum(len(c) for c in choices) < 4000, "bounded mask response budget exceeded"
        deltas = [self.responses(region, c) for region, c in zip(regions, choices, strict=True)]
        # First reject against the tightest eight output sites, then
        # check all sites for every remaining candidate pair.
        focus = np.argsort(self.limit_squared)[:8]
        candidates = []
        repairs = 0

        def bounds(value, sites):
            low = round_bf16(value - self.guard).astype(np.float64) - self.target[sites]
            high = round_bf16(value + self.guard).astype(np.float64) - self.target[sites]
            lower = np.mean(np.maximum(0, np.maximum(low, -high))**2, axis=-1)
            upper = np.mean(np.maximum(np.abs(low), np.abs(high))**2, axis=-1)
            return np.any(lower > self.limit_squared[sites], axis=-1), np.all(
                upper <= self.limit_squared[sites], axis=-1)

        if len(choices) == 1:
            block = [((), choices[0], deltas[0], self.wide)]
        else:
            block = (((a,), choices[1], deltas[1], self.wide + d)
                     for a, d in zip(choices[0], deltas[0], strict=True))
        for prefix, right, response, base in block:
            for offset in range(0, len(right), BATCH):
                stop = offset + BATCH
                rejected, _ = bounds(base[focus] + response[offset:stop, focus], focus)
                keep = np.flatnonzero(~rejected)
                if not len(keep):
                    continue
                rejected, accepted = bounds(base + response[offset + keep], slice(None))
                for i, passed, excluded in zip(keep, accepted, rejected, strict=True):
                    if excluded:
                        continue
                    ids = (*prefix, right[offset + i])
                    if not passed:
                        repairs += 1
                        if self.direct(regions, ids)["receiver_fail"]:
                            continue
                    candidates.append(tuple(map(int, ids)))

        def score(ids):
            costs = [(int(self.ticks[r.ravel(), i].max()), int(self.peak[r.ravel(), i].max()))
                     for r, i in zip(regions, ids, strict=True)]
            return max(t for t, _ in costs), max(p for _, p in costs), ids

        best = self.direct(regions, min(candidates, key=score)) if candidates else None
        if best:
            assert best["peak"] <= cap and best["receiver_fail"] == best["local_fail"] == 0
        return dict(per_region=list(map(len, choices)), legal=len(candidates), repaired=repairs, best=best)


def experiment():
    frozen = {}

    def compare(resolution, cut, menus, source, inverses, gain, shift, native, kernel, bias, wide, profile):
        del source
        field = Field(menus, inverses, gain, shift, native, kernel, bias, wide, profile)
        coords = np.indices(native.shape[:-1])
        fixed = field.search([np.ones(native.shape[:-1], dtype=bool)], ENLARGED)
        outcomes = {}
        for axis, name in enumerate(("time", "y", "x")):
            region = coords[axis] < native.shape[axis] // 2
            regions = (region, ~region)
            result = field.search(regions, BUDGET)
            key = cut["name"], name
            if resolution == 128:
                frozen[key] = result["best"]
            elif frozen[key] is not None:
                result["frozen_128"] = field.direct(regions, frozen[key]["ids"])
            outcomes[name] = result
        print(resolution, cut["name"], {k: v["legal"] for k, v in outcomes.items()}, flush=True)
        return dict(regions=outcomes, fixed_1664=fixed)

    return compare


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run_studies(parser.parse_args().output, experiment=experiment())
