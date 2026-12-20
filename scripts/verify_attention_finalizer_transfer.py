"""Hold the P/V finalizer fixed and audit every same-shape captured head."""

import argparse
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile

from attention_common_path_guard import PROTOCOL, error_bounds, observations, profile
from attention_packet_operands import e4_encode, matched
from attention_value_certificate import CAPTURE, PROTOCOL as CAPTURE_SPEC, array
from compare_attention_joint_decision import solve
from compare_attention_late_reader import INGRESS, PROFILES
from compare_attention_protected_path import ROOT, archive
from compare_attention_static_guards import audited_paths, preparation, static_search
from verify_attention_finalization import finish_row, row_packets


PARENT = ROOT / "reports/statistics/2026-12-20-attention-finalization/result.json"
DEADLINE = 36
RESERVE = 44
DIVISOR = 128
TICKS = 4
FROZEN_RECIPE = (9, 9)
DESIGN_HEAD = (512, 5, 4)
LAYOUTS = {"late_exact_unified", "late_exact_split_fast"}


def classify(packets, decision, full_scale, original_grouped, budget):
    if original_grouped > budget:
        return "fixed_recipe_not_certified"
    if full_scale > packets["budget"]:
        return "moment_certificate"
    if not decision["original"]:
        return "scale_envelope_or_compact_counters"
    if not decision["normalized_square"]:
        return "rounded_square_comparison"
    if not decision["fixed_payload_accepts"]:
        return "fixed_payload"
    return "accept"


def realized_error(path, p, v):
    """Measure just the replacement error with the same matched V as the bound."""
    terms = []
    for lo, hi, mode in path:
        if mode == "direct":
            part = p[lo:hi]
            terms.extend((q - original, value) for q, original, value in
                         zip(e4_encode(part), part, v[lo:hi], strict=True))
    return max(abs(sum(delta * values[j] for delta, values in terms)) for j in range(len(v[0])))


def numerical(case):
    paths = audited_paths(case)
    settings = json.loads(PROTOCOL.read_bytes())
    scale = settings["coefficient_scale"]
    resolution, call, head = case["head"]
    spec = json.loads(CAPTURE_SPEC.read_bytes())
    content = (CAPTURE / f"resolution-{resolution}.npz").read_bytes()
    assert sha256(content).hexdigest() == spec["captures"][str(resolution)]
    with ZipFile(BytesIO(content)) as data:
        raw_p, ep = array(data, f"call{call}-head{head}-p")
        raw_v, ev = array(data, f"call{call}-head{head}-v")
    p, v = matched(raw_p, raw_v, ep, ev)
    coarse, fine = profile(v, 128, scale, settings["group_width"])
    vmax = max(abs(x) for row in raw_v for x in row)
    records = []
    for row in range(len(p)):
        budget = sum(raw_p[row]) * vmax // DIVISOR
        broad, local = observations(p[row], coarse[2], fine[2], settings["group_width"])
        all_bounds = []
        moments = []
        for path in paths:
            coarse_bounds = error_bounds(path, broad, coarse, scale)
            fine_bounds = error_bounds(path, local, fine, scale)
            moments.append(coarse_bounds[1])
            all_bounds.append(min(*coarse_bounds, *fine_bounds))
        recipe = FROZEN_RECIPE[0]
        packets = row_packets({**case, "pair": (row, row)}, 0, row, recipe, p, coarse, ep, vmax)
        final = finish_row(packets)
        measured = realized_error(paths[recipe], p[row], v)
        assert measured <= all_bounds[recipe]
        records.append(dict(row=row, budget=budget, original_grouped=all_bounds[recipe], realized=measured,
                            finalizer_budget=packets["budget"], finalizer=final,
                            moment=moments[recipe],
                            label=classify(packets, final, moments[recipe], all_bounds[recipe], budget),
                            certified=[i for i, b in enumerate(all_bounds) if b <= budget]))
    return paths, records


def compare(paths, records, name, lead, cap, source):
    all_pairs = list(combinations(range(len(records)), 2))
    accepted, refused = [], []
    for left, right in all_pairs:
        pair = records[left], records[right]
        if all(row["label"] == "accept" for row in pair):
            accepted.append((left, right))
        else:
            refused.append((left, right))
    result = dict(name=name, accepted=accepted, refused=refused, protected=[])
    if not accepted:
        return result

    def admissible(pairs):
        return tuple(set.intersection(*(set(records[i]["certified"]) for i in {pair[pos] for pair in pairs}))
                     for pos in range(2))

    common = static_search(paths, admissible(all_pairs), TICKS, cap, lead, source)
    deadline = common["best"]["outcome"][0]
    result.update(deadline=deadline, best_static=common["best"])
    if not refused:
        return result
    fixed_refused = static_search(paths, admissible(refused), TICKS, cap - RESERVE, lead, source)
    if fixed_refused["best"]["outcome"][0] > deadline:
        return result
    fast = tuple(paths[i] for i in FROZEN_RECIPE)
    # Also offer the fastest fixed refusal menu at the protected budget.
    for row in (*common["ties"], *fixed_refused["ties"]):
        slow = tuple(paths[i] for i in row["ids"])
        panel = row["panel"]
        outcome = solve(fast, slow, TICKS, cap - RESERVE, ingress=INGRESS,
                        resident=panel, prepared=preparation(lead, panel), source=source,
                        fallback_deadline=deadline, observation_ready=DEADLINE)
        trace = outcome["protected"]
        if trace is not None and trace[0][0] < deadline:
            result["protected"].append(dict(accept=FROZEN_RECIPE, refuse=row["ids"], panel=panel, trace=trace))
    return result


def run():
    data = PARENT.read_bytes()
    original = json.loads(data)
    assert original["deadline"] == DEADLINE
    source = archive("attention-common-path-guard")["cases"]
    checked = {}
    for case in source:
        head = tuple(case["head"])
        if head[0] != 512 or case["k"] != DIVISOR or case["ticks"] != TICKS or head in checked:
            continue
        paths, records = numerical(case)
        outcomes = [compare(paths, records, *setting) for setting in PROFILES if setting[0] in LAYOUTS]
        checked[head] = dict(head=head, design=head == DESIGN_HEAD, rows=records, layouts=outcomes)
        print(head, [r["label"] for r in records], [(r["name"], r.get("deadline"), len(r["protected"])) for r in outcomes],
              flush=True)
    assert len(checked) == 6
    return dict(parent_sha256=sha256(data).hexdigest(), results=list(checked.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
