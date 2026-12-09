"""Recount archived plans and independently execute constructed lane witnesses."""

import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASELINE = HERE.parent / "2026-12-09-bounded-filter-catalogue"


def identity(data):
    return dict(bytes=len(data), sha256=sha256(data).hexdigest())


def arrays(data):
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = json.loads((HERE / "evidence.json").read_text())
    for name, expected in evidence["payloads"].items():
        assert identity((HERE / name).read_bytes()) == expected
    for name, key in (("row-plans.zip", "row_plan_members"), ("development-history.zip", "history_members")):
        with zipfile.ZipFile(HERE / name) as archive:
            assert len(archive.namelist()) == len(set(archive.namelist()))
            assert set(archive.namelist()) == set(evidence[key])
            for entry, expected in evidence[key].items():
                assert identity(archive.read(entry)) == expected
    pinned = evidence["pinned_helper_checkout"]
    for name, digest in pinned["scripts_sha256"].items():
        blob = subprocess.check_output(["git", "show", f"{pinned['commit']}:scripts/{name}"], cwd=ROOT)
        assert sha256(blob).hexdigest() == digest
    summaries = []
    with zipfile.ZipFile(HERE / "row-plans.zip") as plans, zipfile.ZipFile(BASELINE / "row-plans.zip") as original:
        for dataset in ("sana", "wan"):
            report = json.loads(gzip.decompress((HERE / f"results/{dataset}.json.gz").read_bytes()))
            totals = [{key: 0 for key in row if key not in ("width", "eligible")} for row in report["totals"]]
            for row in report["operators"]:
                before = arrays(original.read(f"{dataset}/public/operator{row['index']:03d}.npz"))["selected_with_four"]
                current = arrays(plans.read(f"{dataset}/operator{row['index']:03d}.npz"))
                assert before.shape == (row["rows"], row["chunks"])
                for i, observation in enumerate(row["observations"]):
                    width = observation["width"]
                    plan = current[f"cohort{width}"]
                    recount = {key: 0 for key in totals[i]}
                    for cohort, start in enumerate(range(0, row["rows"], width)):
                        stop = min(start + width, row["rows"])
                        prior, selected, choice, static_legal = plan[cohort]
                        np.testing.assert_array_equal(prior, before[start:stop].sum(axis=0))
                        adopted = choice >= 0
                        assert np.all(choice < len(report["groups"]))
                        assert np.all(prior[adopted] > 5 * (stop - start))
                        np.testing.assert_array_equal(selected, np.where(adopted, 5 * (stop - start), prior))
                        panels = row["panels"]
                        recount["cohorts"] += prior.size
                        recount["adopted"] += int(adopted.sum())
                        recount["baseline_products"] += int(prior.sum()) * panels
                        recount["selected_products"] += int(selected.sum()) * panels
                        recount["rebuilt_weight_code_bytes"] += int(adopted.sum()) * 5 * 256 * 128 * panels
                        recount["lane_mode_bytes"] += int(adopted.sum()) * 256
                        recount["fixed_global_unavailable_adoptions"] += int((adopted & (static_legal == 0)).sum())
                    for key in observation:
                        if key not in ("width", "eligible"):
                            assert recount[key] == observation[key]
                    recount["saved_products"] = recount["baseline_products"] - recount["selected_products"]
                    recount["saved_issue_and_return_bytes"] = recount["saved_products"] * 768
                    for key, value in recount.items():
                        totals[i][key] += value
            for total, recorded in zip(totals, report["totals"], strict=True):
                assert all(recorded[key] == value for key, value in total.items())
            summaries.append(dict(dataset=dataset, operators=len(report["operators"]), verified_totals=totals))
    algorithms = json.loads((BASELINE / "catalogue.json").read_text())["algorithms"]
    rng = np.random.default_rng(20261209)
    checked = 0
    with zipfile.ZipFile(HERE / "development-history.zip") as history:
        witnesses = json.loads(history.read("lane-composed-filters-20261209.json"))
        tensors = arrays(history.read("lane-composed-filters-20261209.npz"))
        for group in witnesses["groups"]:
            decoder = group["output_decoder"]
            for record in group.get("witnesses", []):
                name = f"group{group['group']}-k{record['k']}"
                source, modes = tensors[name + "-source"], tensors[name + "-modes"]
                k = record["k"]
                weights = rng.integers(-63, 64, (3, k, 128), dtype=np.int64)
                lhs = np.zeros((5, 2, k), dtype=np.int64)
                rhs = np.zeros((5, k, 128), dtype=np.int64)
                for lane, mode in enumerate(modes):
                    assert int(mode) in group["algorithms"]
                    terms = sorted(algorithms[int(mode)]["terms"], key=lambda term: tuple(term["output"]))
                    assert [term["output"] for term in terms] == decoder
                    for term_index, term in enumerate(terms):
                        lhs[term_index, :, lane] = np.asarray(term["source"]) @ source[:, :, lane]
                        rhs[term_index, lane] = np.asarray(term["weight"]) @ weights[:, lane]
                assert np.abs(lhs).max() <= 127 and np.abs(rhs).max() <= 126
                for algorithm in algorithms:
                    formed = np.einsum("ti,imk->tmk", np.asarray([term["source"] for term in algorithm["terms"]]), source)
                    assert np.abs(formed).max() > 127
                actual = np.zeros((2, 2, 128), dtype=np.float32)
                for term, scatter in enumerate(decoder):
                    product = lhs[term].astype(np.float32) @ rhs[term].astype(np.float32)
                    for output in range(2):
                        actual[output] += scatter[output] * product
                expected = np.stack([sum(source[output + tap].astype(np.int64) @ weights[tap]
                                         for tap in range(3)) for output in range(2)]).astype(np.float32)
                np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
                checked += actual.size
    result = dict(status="complete", row_plans=len(evidence["row_plan_members"]),
                  checked_constructed_fp32_words=checked, summaries=summaries,
                  unreplayed_fields=["Native eligible totals and admission masks require source replay; archived audit verifies chosen-cost accounting."],
                  evidence_sha256=sha256((HERE / "evidence.json").read_bytes()).hexdigest())
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
