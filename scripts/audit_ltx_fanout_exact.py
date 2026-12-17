"""Audit the exact state that survives an earlier approximate consumer."""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path

from audit_ltx_fused_pair_producer import study
from audit_ltx_pair_backing import Profile, check_parent, schedule, sizes
from audit_ltx_paired_format_commit import FORMATS


PANELS = 128
KINDS = ("wide", "patch", "replay")
DEMANDS = ("all", "known-one", "late-one")
RECOVERY = ("demand", "eager", "stream")


def widths(channels):
    return tuple(min(PANELS, channels-start) for start in range(0, channels, PANELS))


def tail_cost(route, kind, lanes, escapes=0, stream=False):
    """Return resident bytes and extra late-reader products and bytes."""
    size = sizes(lanes, 8, route)
    result_write = 0 if stream else size.wide
    if kind == "wide":
        return size.wide, 0, 0
    if kind == "patch":
        tags = (2*lanes+3)//4 + 4*escapes
        retained = size.wide+tags
        return retained, 4*lanes, retained+result_write
    return size.replay_bytes, size.original_ops, size.replay_bytes+result_write


def select_backing(profile, route, kind, panels, demand, notice, timing="demand", lag=8):
    """Use geometry and the declared patch cap before a request is revealed."""
    if kind == "wide":
        return kind
    # One quarter of each panel's words may need a full escape. Use a
    # per-panel bound derived from the previously implemented pair-level cap.
    # In the extreme, the whole pair's allowed escapes can hit one panel.
    cap = sum(panels)//2
    stream = timing == "stream"
    costs = [tail_cost(route, kind, width, min(2*width, cap), stream) for width in panels]
    full_recovery = demand == "all" or (demand == "late-one" and timing == "eager")
    if full_recovery:
        base = [tail_cost(route, kind, width, stream=stream) for width in panels]
        operations, local = (sum(row[column] for row in base) for column in (1, 2))
        if kind == "patch":
            local += 4*cap
    else:
        operations, local = (max(row[column] for row in costs) for column in (1, 2))
    spacing = 2*len(panels)
    available = spacing
    if demand == "late-one":
        available = min(spacing, lag*len(panels)-notice if timing == "eager" else notice)
    return kind if profile.duration(operations, local) <= available else "wide"


def storage_timeline(intervals):
    events = Counter()
    area = 0
    for start, stop, count in intervals:
        assert stop >= start >= 0 and count >= 0
        events[start] += count
        events[stop] -= count
        area += (stop-start)*count
    live = peak = 0
    for tick in sorted(events):
        live += events[tick]
        assert live >= 0
        peak = max(peak, live)
    assert live == 0
    return peak, area


def suffix(events, escape_rows, route, kind, panels, demand, lag, notice, seed, profile, timing="demand"):
    """Reserve independent late exact service for each already published pair."""
    n = len(panels)
    aperture = 2*n
    if demand == "late-one":
        aperture = min(aperture, lag*n-notice if timing == "eager" else notice)
    if kind != "wide":
        assert select_backing(profile, route, kind, panels, demand, notice, timing, lag) == kind
    intervals = []
    accepted = []
    counts = Counter()
    previous_finish = 0
    for index, (event, escapes) in enumerate(zip(events, escape_rows, strict=True)):
        early = (index+1)*2*n
        late = early+lag*n
        # This is an external diagnostic selector. Its value is not read by
        # select_backing. The other policies have the same realized demand.
        requested = tuple(range(n)) if demand == "all" else ((seed+index) % n,)
        possible = tuple(range(n)) if demand == "late-one" else requested
        revealed = late-notice if demand == "late-one" else early
        assert early <= revealed <= late
        representation = kind if event == "narrow" else "wide"
        rows = [tail_cost(route, representation, panels[p], escapes[p], timing == "stream") for p in range(n)]
        possible_bytes = sum(rows[p][0] for p in possible)
        requested_bytes = sum(rows[p][0] for p in requested)
        wide_bytes = 8*sum(panels[p] for p in requested)
        eager = timing == "eager" and representation != "wide"
        needed = possible if eager else requested
        replay_ops, replay_bytes = (sum(rows[p][j] for p in needed) for j in (1, 2))
        duration = profile.duration(replay_ops, replay_bytes) if representation != "wide" else 0
        if eager:
            start, done = early, early+duration
            eventual = 8*sum(panels[p] for p in possible)
            leases = ((early, done, possible_bytes), (early, revealed, eventual), (revealed, late, wide_bytes))
        else:
            start, done = late-duration, late
            assert start >= revealed
            leases = ((early, revealed, possible_bytes), (revealed, late, requested_bytes))
        assert duration <= aperture
        if duration:
            assert start >= previous_finish
            previous_finish = done
        intervals.extend(leases)
        if event == "narrow":
            accepted.extend(leases)
        counts["exact_recovery_ops"] += replay_ops
        counts["exact_recovery_bytes"] += replay_bytes
        counts["exact_output_bytes"] += wide_bytes
        counts["extra_materialized_bytes"] += 8*sum(panels[p] for p in needed)-wide_bytes if eager else 0
        counts["wide_backing_after_narrow"] += int(event == "narrow" and representation == "wide")
        counts["late_recoveries"] += int(representation != "wide")
    peak, ticks = storage_timeline(intervals)
    narrow_peak, narrow_ticks = storage_timeline(accepted)
    return counts | dict(late_peak=peak, byte_ticks=ticks, narrow_late_peak=narrow_peak, narrow_byte_ticks=narrow_ticks)


def controls():
    p = Profile(2048, 2048, 24, 24576)
    panes = (128, 128, 128, 128)
    for mode, knowledge in product(("direct-im2col", "spatial-f2"), DEMANDS):
        a = suffix(["narrow"], [(4,)*4], mode, "wide", panes, knowledge, 16, 1, 0, p)
        b = suffix(["narrow"], [(4,)*4], mode, "wide", panes, knowledge, 16, 1, 3, p)
        assert a == b
    assert select_backing(p, "spatial-f2", "replay", panes, "late-one", 1) == "wide"
    assert select_backing(p, "spatial-f2", "replay", panes, "late-one", 4) == "replay"
    low = suffix(["narrow"], [(4,)*4], "spatial-f2", "wide", panes, "known-one", 16, 1, 0, p)
    high = suffix(["narrow"], [(4,)*4], "spatial-f2", "wide", panes, "late-one", 16, 1, 0, p)
    assert low["exact_output_bytes"] == high["exact_output_bytes"] and low["late_peak"]*4 == high["late_peak"]
    assert storage_timeline(((1, 3, 10), (3, 4, 20))) == (20, 40)
    assert select_backing(p, "spatial-f2", "replay", panes, "late-one", 1, "eager") == "replay"
    pre = suffix(["narrow"], [(4,)*4], "spatial-f2", "replay", panes, "late-one", 16, 1, 0, p, "eager")
    assert pre["exact_output_bytes"] == high["exact_output_bytes"] and pre["extra_materialized_bytes"] == 3072
    assert select_backing(p, "spatial-f2", "replay", panes, "late-one", 2, "demand") == "wide"
    assert select_backing(p, "spatial-f2", "replay", panes, "late-one", 2, "stream") == "replay"
    return 14


def experiment():
    records = study(trace="panels")["records"]
    parent = check_parent(records)
    profiles = (Profile(2048, 2048, 24, 24576), Profile(2048, 512, 24, 24576))
    summaries = {}
    controls_checked = controls()
    for entry in records:
        channels = entry["channels"]
        pwidth = widths(channels)
        for route, data in entry["modes"].items():
            series = data["pair_trace"]
            for case, regions in series["certified"].items():
                cell = summaries.setdefault(f"{route}/{case}", {})
                size = sizes(channels, FORMATS[case.split("/")[0]], route)
                for r, (escape, accept) in enumerate(zip(series["escapes"], regions, strict=True)):
                    by_panel = list(zip(*(values[r] for values in series["panel_escapes"]), strict=True))
                    assert [sum(p) for p in by_panel] == escape
                    evidence = list(zip(escape, accept, strict=True))
                    for profile in profiles:
                        early = {kind: schedule(evidence, size, profile, kind, "unified")[1] for kind in KINDS}
                        for kind, demand, lag, notice, timing in product(KINDS, DEMANDS, (8, 32), (1, 2, 4), RECOVERY):
                            backing = select_backing(profile, route, kind, pwidth, demand, notice, timing, lag)
                            events = early[backing]
                            result = suffix(events, by_panel, route, backing, pwidth, demand, lag, notice,
                                            entry["operator"]+r, profile, timing)
                            early_capacity = size.wide*min(len(events), (profile.slack_panels+1)//2)
                            assert (result["late_peak"]+early_capacity+profile.scratch
                                    +size.replay_bytes+2*size.wide <= 2**21)
                            row = cell.setdefault(f"{profile.link}/{lag}/{notice}/{demand}/{kind}/{timing}", Counter())
                            for metric in ("late_peak", "narrow_late_peak"):
                                row[metric] = max(row[metric], result.pop(metric))
                            row.update(result)
                            row.update(pairs=len(events), early_narrow=events.count("narrow"),
                                       preflight_wide_regions=int(backing == "wide" and kind != "wide"))
    return dict(controls=controls_checked, source_records=len(records), parent_sha256=parent, summaries=summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(Path.cwd()/"results")
    report = experiment()
    payload = json.dumps(report, sort_keys=True, allow_nan=False).encode()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"Checked {report['controls']} lifetime controls and {report['source_records']} frozen producer records.")


if __name__ == "__main__":
    main()
