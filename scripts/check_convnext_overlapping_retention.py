"""Price two live ConvNeXt cohorts at a shared forward/backward activation cap."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from check_convnext_dual_backward import (
    AddressedBoth, MeasuredBoth, PANEL, RAW_BYTES, REPORTS, ROWS, STREAMED, add_input_gradient,
)
from gradient_streamed_landing import ARENA, ALIGNMENT, exact_source, make_calendar, prepare, slab_records, storage
from residual_k_service_calendar import Calendar, PRIORITIES


PARENT = REPORTS / "2026-12-20-convnext-dual-backward/primary.json.gz"
MIB = 2 ** 20
PACK_SCRATCH = 2 * RAW_BYTES
CONTRACTS = (("fifo", 0), ("lifo", 0), ("fifo", 512), ("lifo", 512))


def footprint(prepared, mode, capacity):
    raw, slabs, lengths, committed, final = prepared
    order = sorted((p.panels[0], p.start) for p in raw)
    return storage(order, lengths, committed, final, mode == "packed", 2, "prefix",
                   frames=slab_records(slabs, lengths, ALIGNMENT), retention_capacity=capacity)


def compile_cohort(source, prepared, mode, cap, profile):
    result_rate, move = profile
    def calendar(dma, result, rhs):
        if mode == "result":
            model = AddressedBoth(dma, result, rhs, move, len(source[0]) // PANEL, "relayed", 2)
        else:
            model = MeasuredBoth(dma, result, rhs)
            model.lhs_limit = 2
            model.trace_native_chain = False
        model.input_grad_panels = len(source[0]) // PANEL
        model.input_grad_ranges = {}
        calendars.append(model)
        return model

    calendars = []
    packed = mode == "packed"
    layout = make_calendar(source, prepared, "K-major", 4, packed, 2, "slab" if packed else "prefix",
                           result_rate=result_rate, spill_port="result" if mode == "result" else "dma",
                           calendar_type=calendar, lhs_slots=2, handoff="relayed" if mode == "result" else "captured",
                           second_gradient=add_input_gradient, second_gradient_order="weight_first",
                           policies=(), retention_capacity=cap)
    graph, = calendars
    assert layout["peak"] <= cap
    if mode == "result":
        assert graph.spill_base + len(graph.spills) * RAW_BYTES <= MIB
    # Result addresses can move by whole banks without changing the
    # underlying full-width port locks. Each active cohort receives
    # one half of result SRAM; arguments are reused after each phase.
    result_upper = graph.input_grad_panels * (PANEL * PANEL * 4 + ROWS * PANEL * 4)
    result_upper += 2 * ROWS * PANEL * 4 + (layout["spill_count"] * RAW_BYTES if mode == "result" else 0)
    assert result_upper <= MIB
    return graph, dict(mode=mode, cap=cap, peak=layout["peak"], settled=layout["settled"],
                       spilled=layout["spill_count"] * RAW_BYTES, result_upper=result_upper)


class Composed(Calendar):
    def __init__(self, models):
        super().__init__(4, models[0].rates["result"], models[0].rates["matrix"])
        for model in models:
            self.rates.update(model.rates)
        self.rates["release"] = 1
        self.models = models
        self.maps = [{}, {}]

    def phase(self, cohort, backward, gate):
        model = self.models[cohort]
        mapping = self.maps[cohort]
        cut = model.gradient_fence
        selected = range(cut + 1, len(model.tasks)) if backward else range(cut + 1)
        for i in selected:
            resource, duration, tag, old_parents = model.tasks[i]
            deps = [mapping[j] for j in old_parents]
            job = self.add(resource, model.task_bytes[i], tag, gate, *deps, ticks=duration)
            mapping[i] = job
            if i in model.exclusive_accesses:
                self.exclusive_accesses[job] = model.exclusive_accesses[i]
        return self.join(*(mapping[i] for i in selected))

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        for model, mapping in zip(self.models, self.maps, strict=True):
            starts = [started[mapping[i]] for i in range(len(model.tasks))]
            ends = [finished[mapping[i]] for i in range(len(model.tasks))]
            model.audit(starts, ends, work)
        self.finished = finished


def calendar(models, first_backward, stagger, policy):
    composed = Composed(models)
    f0 = composed.phase(0, False, None)
    f1 = composed.phase(1, False, f0)
    other_release = composed.add("release", 0, "late_dY", f1, ticks=stagger)
    b0 = composed.phase(first_backward, True, f1)
    composed.phase(1 - first_backward, True, composed.join(b0, other_release))
    replay = composed.simulate(policy)
    metrics = {}
    for cohort, (model, mapping) in enumerate(zip(models, composed.maps, strict=True)):
        for name, kind in (("forward", "fc2_result"), ("weight", "gradient_return"),
                           ("input", "input_gradient_return")):
            ends = [composed.finished[mapping[i]] for i, t in enumerate(model.tasks) if t[2] == kind]
            metrics[f"{cohort}_{name}_first"] = min(ends)
            metrics[f"{cohort}_{name}_final"] = max(ends)
    return dict(metrics=metrics, finish=replay["finish"], policy=policy,
                bytes=dict(composed.bytes), services=replay["service_by_resource"],
                digest=replay["completions_sha256"])


def candidates(prepared, first_backward):
    packed = [footprint(p, "packed", ARENA) for p in prepared]
    controls = []
    # The first owner can borrow the second owner's as-yet unused
    # bytes. Once complete, its settled footprint has a fixed base.
    for modes in (("dma", "dma"), ("result", "result"), ("packed", "dma"), ("dma", "packed"),
                  ("packed", "result"), ("result", "packed")):
        if modes[0] == "packed":
            caps = (ARENA,)
        elif modes[1] == "packed":
            caps = (ARENA - packed[1]["peak"],)
        else:
            caps = tuple(f * ARENA // 4 for f in (1, 2, 3))
        for cap0 in caps:
            a = footprint(prepared[0], modes[0], cap0)
            cap1 = ARENA - a["settled"]
            b = footprint(prepared[1], modes[1], cap1)
            overlap = a["settled"] + b["settled"]
            extra_b = PACK_SCRATCH if modes[first_backward] == "packed" else 0
            peak = max(a["peak"], a["settled"] + b["peak"], overlap + extra_b)
            if b["peak"] > cap1 or peak > ARENA:
                continue
            controls.append((modes, (cap0, cap1), peak, overlap))
    return controls


def run(reverse):
    origin = STREAMED.read_bytes()
    source_rows = json.loads(origin)["cohorts"]
    # Two distinct length records from a single authenticated checkpoint.
    pair = source_rows[:2]
    offsets = [row["offset"] for row in pair]
    if reverse:
        offsets.reverse()
    assert len(set(offsets)) == 2
    sources, capture = exact_source(offsets)
    prep = tuple(map(prepare, sources))
    packed = [footprint(a, "packed", ARENA) for a in prep]
    plain = [len(a[0]) * RAW_BYTES for a in prep]
    overlap_floor = dict(packed=sum(p["settled"] for p in packed),
                         raw=sum(plain), minimum_packed_backed=max(0, sum(p["settled"] for p in packed) - ARENA),
                         minimum_raw_backed=max(0, sum(plain) - ARENA))
    assert overlap_floor["minimum_packed_backed"] > 0
    profiles = []
    for profile in ((256, 16), (32, 64)):
        for order, stagger in CONTRACTS:
            first = int(order == "lifo")
            rows = []
            for modes, caps, peak, overlap in candidates(prep, first):
                built = [compile_cohort(s, p, m, c, profile)
                         for s,p,m,c in zip(sources, prep, modes, caps, strict=True)]
                assert sum(r[1]["settled"] for r in built) == overlap
                for policy in PRIORITIES:
                    row = calendar([r[0] for r in built], first, stagger, policy)
                    rows.append(dict(modes=modes, caps=caps, peak=peak, overlap=overlap,
                                     placement=[r[1] for r in built], **row))
            controls = [r for r in rows if "result" not in r["modes"]]
            incumbent = min(controls, key=lambda r: r["finish"])
            deadlines = {k: v for k,v in incumbent["metrics"].items() if k.endswith("first") or "forward" in k}
            legal = [r for r in rows if all(r["metrics"][k] <= v for k,v in deadlines.items())]
            best = min(legal, key=lambda r: r["finish"])
            print(profile, order, stagger, [(r["modes"], r["finish"], r["peak"])
                                            for r in (incumbent, best)], flush=True)
            profiles.append(dict(rate=profile[0], move=profile[1], order=order, stagger=stagger,
                                 incumbent=incumbent, best=best, candidates=rows))
    return dict(capture=capture, offsets=offsets, capacity=ARENA, overlap_floor=overlap_floor,
                streamed_sha256=sha256(origin).hexdigest(),
                paired_sha256=sha256(PARENT.read_bytes()).hexdigest(), profiles=profiles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.reverse), separators=(",", ":"), allow_nan=False) + "
")
