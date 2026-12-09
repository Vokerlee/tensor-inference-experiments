"""Verify portable replay equality and public source identities without inputs."""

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


def identity(data):
    return dict(bytes=len(data), sha256=sha256(data).hexdigest())


def arrays(data):
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = json.loads((HERE / "replay-evidence.json").read_text())
    assert identity((HERE / "validated-replays.zip").read_bytes()) == evidence["archive"]
    checked, adoptions = 0, 0
    with zipfile.ZipFile(HERE / "validated-replays.zip") as archive, zipfile.ZipFile(HERE / "row-plans.zip") as historical:
        assert len(archive.namelist()) == len(set(archive.namelist()))
        assert set(archive.namelist()) == set(evidence["members"])
        for name, expected in evidence["members"].items():
            assert identity(archive.read(name)) == expected
        for dataset in ("sana", "wan"):
            old = json.loads(gzip.decompress((HERE / f"results/{dataset}.json.gz").read_bytes()))
            public = json.loads(archive.read(f"{dataset}/public/report.json"))
            development = json.loads(archive.read(f"{dataset}/development/report.json"))
            assert old["operators"] == public["operators"] == development["operators"]
            assert old["totals"] == public["totals"] == development["totals"]
            assert public["source_sha256"] == development["source_sha256"]
            sources = public["runtime_provenance"]
            assert sources["experiments"] == dict(commit=evidence["public_commit"], dirty=False)
            assert sources["source_sha256"] == development["runtime_provenance"]["source_sha256"]
            for name, digest in sources["source_sha256"].items():
                blob = subprocess.check_output(["git", "show", f"{evidence['public_commit']}:scripts/{name}"], cwd=ROOT)
                assert sha256(blob).hexdigest() == digest
            entry = "reports/statistics/2026-12-09-lane-composed-filters/replay.py"
            blob = subprocess.check_output(["git", "show", f"{evidence['public_commit']}:{entry}"], cwd=ROOT)
            assert sha256(blob).hexdigest() == public["source_sha256"]
            for row in public["operators"]:
                name = f"operator{row['index']:03d}.npz"
                original = arrays(historical.read(f"{dataset}/{name}"))
                current = arrays(archive.read(f"{dataset}/public/{name}"))
                earlier = arrays(archive.read(f"{dataset}/development/{name}"))
                for key in original:
                    np.testing.assert_array_equal(original[key], current[key])
                assert set(current) == set(earlier)
                for key in current:
                    np.testing.assert_array_equal(current[key], earlier[key])
                for width in (1, 4, 16, 64):
                    coordinates = current[f"cohort{width}_adoptions"]
                    modes = current[f"cohort{width}_lane_modes"]
                    assert coordinates.shape == (len(modes), 4) and modes.shape[1] == 256
                    for (start, stop, chunk, group), chosen in zip(coordinates, modes, strict=True):
                        assert 0 <= start < stop <= row["rows"] and stop - start <= width
                        assert 0 <= chunk < row["chunks"]
                        assert np.isin(chosen, public["groups"][group]["algorithms"]).all()
                        assert current[f"cohort{width}"][start // width, 2, chunk] == group
                        adoptions += 1
                checked += 1
        numerical = json.loads(archive.read("validation/lane-port-receiver-verification-20261209.json"))
        source = archive.read("validation/verify-lane-port-and-receivers-20261209.py")
        assert numerical["source_sha256"] == sha256(source).hexdigest()
        assert numerical["operators_reproduced"] == checked and numerical["adopted_receivers"] == adoptions
        assert sum(row["checked_words"] for row in numerical["observations"]) == numerical["checked_fp32_words"]
    result = dict(status="complete", operators=checked, adopted_mode_vectors=adoptions,
                  public_commit=evidence["public_commit"],
                  retained_random_receiver_words=numerical["checked_fp32_words"],
                  limits=["This audit checks replay/source equality and binds the retained numerical test; it does not rerun native receiving products without inputs."],
                  replay_evidence_sha256=sha256((HERE / "replay-evidence.json").read_bytes()).hexdigest())
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
