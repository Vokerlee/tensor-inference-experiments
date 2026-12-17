"""Match native packed readers and prune cache publication by frame last use."""

import argparse
from bisect import bisect_right
from collections import Counter
import gzip
from hashlib import file_digest, sha256
from itertools import product
import json
from math import gcd
from pathlib import Path
from zipfile import ZipFile

from decoder_source_audit import audit
from wan_frame_lineage import frame_slice, trace_frames


ROOT = Path(__file__).resolve().parents[1]
STATISTICS = ROOT / "reports/statistics"
GRAPH = STATISTICS / "2026-12-01-decoder-source-consumers"
TRACE = "wan22-source-consumers-options-20261201.json.gz"
GEOMETRY = "wan22-decoder-meta-20261130-clean.json.gz"


def load_report(base, name):
    index = json.loads((base / "index.json").read_bytes())
    identity, = [v for v in index["files"] if v["archive"] == name]
    packed = (base / name).read_bytes()
    assert sha256(packed).hexdigest() == identity["archive_sha256"] and len(packed) == identity["archive_bytes"]
    payload = gzip.decompress(packed)
    assert sha256(payload).hexdigest() == identity["payload_sha256"] and len(payload) == identity["payload_bytes"]
    return json.loads(payload), identity["payload_sha256"]


def read_case(clip, bits, native):
    mode = "native-packed" if native else "packed"
    base = STATISTICS / f"2026-12-01-wan-{clip}-{mode}-cache"
    name = f"wan-{clip}-{mode}-cache{bits}-two-tap-20261201"
    report, _ = load_report(base, f"{name}/report.json.gz")
    case, = report["cases"]
    assert report["status"] == case["status"] == "complete"
    assert report["settings"]["cache_bits"] == bits and report["settings"].get("packed_cache_receiver", False) is native
    original_path = Path(case["arrays"])
    assert original_path.parent.name == name
    output = f"{name}/{original_path.name}"
    manifest = json.loads((base / "evidence.json").read_bytes())
    identity, = [v for v in manifest["files"] if v["archive"] == output]
    with (base / output).open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == identity["sha256"] == case["arrays_sha256"]
    with ZipFile(base/output) as arrays:
        members = {}
        for key in ("raw", "images"):
            path = key+".npy"
            with arrays.open(path) as stream:
                members[key] = file_digest(stream, "sha256").hexdigest()
    return report, case, members


def check_receivers(native, expanded, trace):
    packed, case, arrays = native
    materialized, before, previous_arrays = expanded
    assert arrays == previous_arrays
    for key in ("checkpoint", "capture_sha256", "baseline_sha256", "eligible_layers"):
        assert packed[key] == materialized[key]
    assert packed["checkpoint"]["revision"] == trace["checkpoint"]["revision"]
    assert packed["checkpoint"]["files_sha256"]["vae/config.json"] == trace["checkpoint"]["config_sha256"]
    assert case.get("weight_preparation") == before.get("weight_preparation")
    assert case["encoded_history_state"] == before["encoded_history_state"]
    assert {k:v for k,v in packed["settings"].items() if k != "packed_cache_receiver"} == {
        k:v for k,v in materialized["settings"].items() if k != "packed_cache_receiver"}
    ignored = ("encoded_history_receiver", "encoded_history_carrier_temporary_bytes")
    expanded_bytes = 0
    for new, old in zip(case["calls"], before["calls"], strict=True):
        assert {k:v for k,v in new.items() if k not in ignored} == {k:v for k,v in old.items() if k not in ignored}
        expanded_bytes += old.get("encoded_history_carrier_temporary_bytes", 0)
        assert new.get("encoded_history_carrier_temporary_bytes", 0) == 0
    assert expanded_bytes > 0
    return expanded_bytes


def frame_bytes(shape, bits):
    batch, channels, _, height, width = shape
    values = batch*channels*height*width
    cells = values//gcd(channels, 128)
    assert cells % 2 == 0
    return (values*bits+7)//8 + 3*(cells//2)


class PackedBudget:
    """Immutable external backing with a streaming read and no reinstallation."""

    def __init__(self, capacity, order, future):
        self.capacity = capacity
        self.order = order
        self.future = future
        self.local = set()
        self.external = set()
        self.stats = Counter()

    def receive(self, required, sizes):
        assert all(token in self.local or token in self.external for token in required)
        self.stats["external_read_bytes"] += sum(sizes[token][0] for token in required if token in self.external)

    def publish(self, clock, live, raw):
        assert raw <= self.capacity
        self.local.intersection_update(live)
        self.external.intersection_update(live)
        self.local.update(live.keys()-self.external)
        local_bytes = sum(live[token] for token in self.local)
        self.stats["required_external_peak"] = max(self.stats["required_external_peak"], sum(live.values())+raw-self.capacity)

        def rank(token):
            future_reads = self.future[token]
            next_read = future_reads[bisect_right(future_reads, clock)]
            return (next_read, live[token], token) if self.order == "next-read" else (live[token], next_read, token)

        while raw+local_bytes > self.capacity:
            victim = max(self.local, key=rank)
            self.local.remove(victim)
            self.external.add(victim)
            local_bytes -= live[victim]
            self.stats["external_write_bytes"] += live[victim]
            self.stats["spilled_frames"] += 1
        assert self.local.isdisjoint(self.external) and self.local | self.external == live.keys()
        self.stats["local_peak_packed_and_raw"] = max(self.stats["local_peak_packed_and_raw"], raw+local_bytes)
        self.stats["external_peak"] = max(self.stats["external_peak"], sum(live[token] for token in self.external))

    def result(self):
        assert not self.local and not self.external
        extent = self.stats["required_external_peak"]
        assert self.stats["external_read_bytes"] >= self.stats["external_write_bytes"] >= extent
        return self.stats | {"unavoidable_roundtrip_bytes": 2*extent}


def timeline(case, traced, bits, expanded_traffic, make_budget=PackedBudget):
    history = case["encoded_history_state"]
    assert history["native_feature_cache_cleared_after_decode"] is True
    selected = set(history["layers"])
    rows = [c for c in case["calls"] if c["layer"] in selected]
    ordered = list(traced.values())
    assert len(rows) == len(ordered)
    future = {}
    for clock, info in enumerate(ordered):
        for token in info["history"]:
            future.setdefault(token, []).append(clock)
    last_read = {token: visits[-1] for token, visits in future.items()}
    budgets = {(mib, rule): make_budget(mib*2**20, rule, future)
               for mib, rule in product((48, 64), ("next-read", "largest"))}

    stored = {}
    pruned = {}
    delayed = {}
    sizes = {}
    count = Counter()
    timeline_rows = []
    for clock, (row, info) in enumerate(zip(rows, ordered, strict=True)):
        layer = row["layer"]
        assert info["layer"] == "decoder."+layer and row["input_shape"] == info["shape"]
        assert row["output_shape"] == info["output"] and row["encoded_history_frames_read"] == len(info["history"])
        old_history = info["history"]
        expected_cache = None if not old_history else row["input_shape"][:2]+[len(old_history)]+row["input_shape"][3:]
        assert expected_cache == row["cache_shape"]
        assert all(token in stored and token in pruned and token in delayed for token in old_history)
        for budget in budgets.values():
            budget.receive(old_history, sizes)
        assert sum(stored[token] for token in old_history) == row["encoded_history_payload_bytes_read"]
        expected_remain = {token for token, state in sizes.items() if state[2] == layer}
        for token in expected_remain:
            stored.pop(token, None)
        new_size = frame_bytes(info["shape"], bits)
        source_size = frame_bytes(info["shape"], 9)
        assert row["encoded_current_payload_bytes"] == source_size*len(info["current"])
        for token in info["retained"]:
            stored[token] = new_size
        for token in info["current"]:
            sizes[token] = (new_size, source_size, layer)
            if token not in info["retained"]:
                continue
            count.update(full_publications=1, full_publication_bytes=new_size)
            if token in last_read:
                pruned[token] = new_size
                delayed[token] = source_size
                count.update(live_publications=1, live_publication_bytes=new_size)
        for token in old_history:
            packed, source, _ = sizes[token]
            if delayed[token] == source:
                assert packed < source
                delayed[token] = packed
                count.update(delayed_packings=1, delayed_publication_bytes=packed)
            if last_read[token] == clock:
                del pruned[token]
                del delayed[token]
        assert sum(stored.values()) == row["encoded_history_bytes_retained"]
        raw = row["unmodified_raw_cache_bytes_observed"]
        for budget in budgets.values():
            budget.publish(clock, pruned, raw)
        after = dict(full=sum(stored.values()), pruned=sum(pruned.values()), lazy=sum(delayed.values()))
        for mode, value in after.items():
            count[f"peak_{mode}_packed_and_raw"] = max(count[f"peak_{mode}_packed_and_raw"], value+raw)
        timeline_rows.append(dict(call=layer, packed_after=after, other_raw=raw))
    assert not pruned and not delayed and count["delayed_publication_bytes"] == count["live_publication_bytes"]
    assert sum(stored.values()) == history["retained_payload_bytes_before_context_release"]
    assert count["peak_full_packed_and_raw"] == history["max_observed_cache_bytes_after_encoded_call"]
    return dict(published=count, expanded_carrier_extent_sum=expanded_traffic, timeline=timeline_rows,
                backing={f"{mib}/{rule}": simulator.result() for (mib, rule), simulator in budgets.items()})


def controls():
    base = dict(storage=2, shape=[1, 2, 3, 4, 4], stride=[96, 48, 16, 4, 1], offset=0, dtype="bf16")
    tail = base | {"shape": [1, 2, 2, 4, 4], "offset": 16}
    assert frame_slice(base, (0, 1, 2), tail) == (1, 2)
    candidates = (tail | {"offset": 1}, tail | {"offset": 32}, tail | {"stride": [96, 48, 32, 4, 1]})
    for invalid in candidates:
        try:
            frame_slice(base, (0, 1, 2), invalid)
        except ValueError:
            continue
        raise AssertionError("a partial or stepped frame view was accepted")
    fixture = PackedBudget(11, "next-read", {(0, 0): [2], (1, 0): [1]})
    fixture.publish(0, {(0, 0): 6, (1, 0): 7}, 0)
    assert fixture.external == {(0, 0)}
    fixture.receive(((1, 0),), {(1, 0): (7, 9)})
    fixture.publish(1, {(0, 0): 6}, 0)
    fixture.receive(((0, 0),), {(0, 0): (6, 9)})
    fixture.publish(2, {}, 0)
    assert fixture.result()["external_read_bytes"] == fixture.result()["external_write_bytes"] == 6
    return len(candidates)+2


def experiment():
    trace, _ = load_report(GRAPH, TRACE)
    geometry, identity = load_report(GRAPH, GEOMETRY)
    assert trace["geometry_reference"]["sha256"] == identity
    calls = geometry["geometry"]["convolution_calls"]
    assert [(row["name"], row["input"]["shape"], row["output"][0]["shape"]) for row in trace["calls"]] == [
        (row["name"], row["input_shape"], row["output_shape"]) for row in calls]
    cardinalities, _ = audit(trace)
    records = {}
    ownership = expected = None
    for clip, bits in product(("bear", "vtest"), (4, 6)):
        native = read_case(clip, bits, True)
        expanded = read_case(clip, bits, False)
        extent = check_receivers(native, expanded, trace)
        layers = {"decoder."+x for x in native[1]["encoded_history_state"]["layers"]}
        if expected is None:
            expected, ownership = trace_frames(trace, layers)
        assert layers == {v["layer"] for v in expected.values()}
        records[f"{clip}/{bits}"] = timeline(native[1], expected, bits, extent)
    return dict(controls=controls(), global_source_cardinalities=cardinalities, ownership=ownership, records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(Path.cwd()/"results")
    result = experiment()
    payload = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"Verified cache publications on {len(result['records'])} matched native decodes.")


if __name__ == "__main__":
    main()
