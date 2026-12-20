"""Price one retained state for the late subtraction of temporal Winograd."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_convolution_overlap_error import (
    BITS, DIRECT, FILTER, RETURN, TILES, TRANSFORM, direct_output, forward, metrics, normed, quantize,
)
from wan_endpoint_projection_reuse import get_weights, signed_width, window_inputs
from wan_feedback_readout_bound import accumulate
from wan_subframe_last_read import Model, PARTS, ROOT, Scenario


PARENT = ROOT / "reports/statistics/2026-12-20-wan-subframe-last-read/result.json"
WIDTH = 128
LIMITS = (1 / 128, 1 / 16)
GRIDS = (-20, -16, -12, -8)


def fold(u, terms):
    state = u.copy()
    for term in terms:
        state -= term
    return state


def packed_pair(u, terms):
    with np.errstate(over="ignore"):
        q = u.astype(np.float16).astype(np.float32)
        state = np.zeros_like(u)
        for term in terms:
            state = (state + term).astype(np.float16).astype(np.float32)
    if not np.isfinite(q).all() or not np.isfinite(state).all():
        return None
    return q - state


def grid_fit(u, terms, exponent):
    units = np.ldexp(np.concatenate((u[None], terms)).astype(np.float64), -exponent)
    limit = (1 << 31) - 1
    if np.max(np.abs(units)) > limit or np.any(np.rint(units) != units):
        return None
    seed, *steps = units.astype(np.int64)
    states = seed - np.cumsum(steps, axis=0, dtype=np.int64)
    if max(signed_width(states), signed_width(units.astype(np.int64))) > 32:
        return None
    return np.ldexp(states[-1].astype(np.float64), exponent).astype(np.float32)


def diagnostic_grid(u, terms):
    fractions = [float(value).as_integer_ratio() for value in np.concatenate((u[None], terms)).flat]
    exponent = -max(den.bit_length() - 1 for _, den in fractions)
    units = np.asarray([num << (-exponent - (den.bit_length() - 1)) for num, den in fractions],
                       dtype=object).reshape(1 + len(terms), -1)
    live = units[0] - np.cumsum(units[1:], axis=0, dtype=object)
    bits = max(signed_width(units), signed_width(live))
    output = np.ldexp(np.asarray(live[-1], dtype=np.float64), exponent).astype(np.float32)
    return dict(exponent=exponent, bits=bits), output


def output(residual, unaffected):
    return np.stack((unaffected, residual), axis=1).reshape(4, WIDTH)


def values(raw, packed, bits):
    weights = get_weights(packed, WIDTH)
    transformed = np.einsum("pd,dknc->pknc", FILTER, weights, optimize=False)
    planes = forward(raw[TILES], TRANSFORM)
    if bits:
        planes = quantize(planes, bits)
    part_x = planes.reshape(2, 4, PARTS, 3, 256)
    part_w = transformed.reshape(4, PARTS, 3, WIDTH, 256)
    terms = np.einsum("bptkc,ptknc->bptn", part_x, part_w, optimize=False)
    precise = np.einsum("bptn,jp->bjn", terms, RETURN, optimize=False).reshape(4, WIDTH)
    terms = terms.astype(np.float32)
    sums = np.stack([accumulate(term) for term in terms.reshape(8, PARTS, WIDTH)]).reshape(2, 4, WIDTH)
    unaffected = (sums[:, 0] + sums[:, 1]) + sums[:, 2]
    prefix = sums[:, 1] - sums[:, 2]
    baseline = output(prefix - sums[:, 3], unaffected)
    target = direct_output(raw[DIRECT], weights)
    assert metrics(baseline, precise, normed(precise))["rms_relative"] < 1 / 4096
    terms = terms[:, 3]
    results = dict(original=baseline,
                   fused_fp32=output(np.stack([fold(u, t) for u, t in zip(prefix, terms, strict=True)]), unaffected))
    pair = [packed_pair(u, t) for u, t in zip(prefix, terms, strict=True)]
    results["pair_fp16"] = None if any(x is None for x in pair) else output(np.stack(pair), unaffected)
    evidence = []
    for u, t in zip(prefix, terms, strict=True):
        unrestricted, diagnostic = diagnostic_grid(u, t)
        covered = {exp: grid_fit(u, t, exp) is not None for exp in GRIDS}
        # A guard looking only at the two values at the first saved cut can
        # validate the first step, but cannot certify both future terms.
        first_grid = [exp for exp in GRIDS if grid_fit(u, t[:1], exp) is not None]
        evidence.append(dict(**unrestricted, fixed=covered, first_only=first_grid,
                             matches_original=bool(np.array_equal(diagnostic, u - accumulate(t)))))
    for exponent in GRIDS:
        converted = [grid_fit(u, t, exponent) for u, t in zip(prefix, terms, strict=True)]
        results[f"int32_{exponent}"] = (
            None if any(x is None for x in converted) else output(np.stack(converted), unaffected)
        )
    return dict(grids=evidence, readers={
        key: None if got is None else dict(
            incremental=metrics(got, baseline, normed(baseline)),
            direct=metrics(got, target, normed(target)),
            changed=int(np.count_nonzero(got.view(np.uint32) != baseline.view(np.uint32))),
        ) for key, got in results.items()
    })


class StateModel(Model):
    """Reuse the subframe scheduler with a different value representation."""

    def __init__(self, path, scenario, overhead, split=True, issue_extra=0):
        super().__init__("direct" if path == "direct" else "winograd", scenario, split, feedback=True)
        self.path = path
        self.overhead = overhead
        self.issue_extra = issue_extra
        graph = self.jobs
        self.partial = {f"plane-{i}-3" for i in range(2)}
        self.prefix = {f"inverse-{i}-1-0" for i in range(2)}
        self.pair = self.partial | self.prefix
        if path == "pair_fp16":
            self.jobs = [replace(job, bytes_out=256) if job.name in self.pair else job for job in graph]
        if path == "fused":
            index = {job.name: i for i, job in enumerate(graph)}
            removed = {index[f"inverse-{i}-1-1"]: index[f"plane-{i}-3"] for i in range(2)}
            reindex = {i: k for k, i in enumerate(i for i in range(len(graph)) if i not in removed)}
            rewrite = {index[f"plane-{i}-3"]: (index[f"inverse-{i}-1-0"],) for i in range(2)}
            self.jobs = [replace(job, parents=tuple(reindex[removed.get(j, j)]
                                                     for j in rewrite.get(i, job.parents)))
                         for i, job in enumerate(graph) if i not in removed]
        self.sizes = tuple(PARTS if job.frames else 1 for job in self.jobs)
        self.readers = tuple(tuple(i for i, job in enumerate(self.jobs) if frame in job.frames)
                             for frame in range(len(self.arrivals) // PARTS))
        self.children = tuple(tuple(j for j, job in enumerate(self.jobs) if i in job.parents)
                              for i in range(len(self.jobs)))

    def choices(self, state, time):
        admitted, _ = state
        deadline = self.arrivals[admitted] if admitted < len(self.arrivals) else float("inf")
        for after, finish, action, peak, feedback, blocks in super().choices(state, time):
            if action is not None:
                index, begin, _ = action
                job = self.jobs[index]
                if self.path == "pair_fp16":
                    conversions = int(job.name in self.pair)
                    conversions += int(bool(begin) and job.name in self.pair)
                    if not begin:
                        conversions += sum(self.jobs[parent].name in self.pair for parent in job.parents)
                    finish += self.overhead * conversions
                if self.path == "fused" and job.name in self.partial:
                    finish += self.overhead
                finish += blocks * self.issue_extra
                if finish > deadline:
                    continue
            yield after, finish, action, peak, feedback, blocks


def schedules(previous):
    comparison = []
    for geometry in ((640, 128, 12288, 128), (640, 128, 12800, 128),
                     (640, 48, 16384, 128), (640, 128, 12288, 32)):
        scenario = Scenario(*geometry)
        direct = Model("direct", scenario, True, feedback=True).solve()
        Model.live.cache_clear()
        paths = []
        for route, overhead in (("original", 0), ("fused", 0), ("fused", 1), ("fused", 2),
                                ("pair_fp16", 0), ("pair_fp16", 1), ("pair_fp16", 2)):
            model = StateModel(route, scenario, overhead)
            result = model.solve()
            model.live.cache_clear()
            if result["feasible"]:
                assert result["rhs_blocks"] == 2 * 4 * PARTS * 6
                if route == "pair_fp16" and scenario.separation == 128:
                    saves = [[e[3] for e in result["calendar"] if e[2] == f"plane-{i}-3"] for i in range(2)]
                    assert saves == [[[0, 1], [1, 2], [2, 3]]] * 2
            paths.append(dict(route=route, overhead=overhead, **result))
        old = paths[0]
        if geometry == (640, 128, 12800, 128):
            archive = next(c["minimum"] for c in previous["minima"] if c["route"] == "winograd"
                           and c["split"] and c["scenario"]["separation"] == 128)
            assert old["finish"] == archive["finish"] and [list(event) for event in old["calendar"]] == archive["calendar"]
        if geometry[2] == 12288:
            assert not old["feasible"]
        comparison.append(dict(scenario=vars(scenario), direct=direct, paths=paths))
        print(geometry, [(r["route"], r["overhead"], r.get("finish")) for r in paths], flush=True)
    return comparison


def issue_sensitivity():
    scenario = Scenario(640, 128, 12 * 1024, 128)
    rows = []
    for issue_extra in (0, 1, 2, 4):
        cases = {}
        for path in ("direct", "fused", "pair_fp16"):
            model = StateModel(path, scenario, 1, issue_extra=issue_extra)
            result = model.solve()
            model.live.cache_clear()
            cases[path] = dict(finish=result.get("finish"), peak=result.get("peak"), issues=result.get("rhs_blocks"))
        rows.append(dict(issue_extra=issue_extra, routes=cases))
        print("issue_extra", issue_extra, cases, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = PARENT.read_bytes()
    records = [dict(call=call, position=position, activation=bits, **values(raw, weights, bits))
               for call, position, raw, weights in window_inputs() for bits in (0, *BITS)]
    assert len(records) == 48
    result = dict(parent_sha256=sha256(prior).hexdigest(), limits=LIMITS, cases=records,
                  schedules=schedules(json.loads(prior)), issue_sensitivity=issue_sensitivity())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
