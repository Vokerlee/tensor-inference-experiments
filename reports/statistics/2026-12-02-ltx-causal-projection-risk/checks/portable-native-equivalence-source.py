"""Retry fixed native capture; retain the failed v1 output/source/log unchanged."""

from pathlib import Path
import hashlib, json, os, subprocess

ROOT = Path(__file__).resolve().parent
MAIN = ROOT.parents[1] / "code/tensor-inference-experiments"
FROZEN = ROOT / "frozen-ltx-portable-v1"
STATE = ROOT / "ltx-portable-native-validation-v2-20261202.json"
EXPECTED = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=FROZEN, text=True
).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert not STATE.exists()
    old = json.loads(
        (ROOT / "ltx-portable-native-validation-queue-20261202.json").read_text()
    )
    assert old["status"] == "failed" and old["prompt_containers_match_bytes"]
    engine = json.loads((ROOT / "ltx-engine-controls-queue-20261202.json").read_text())
    assert engine["status"] == "complete"
    assert not subprocess.check_output(["git", "status", "--porcelain"], cwd=FROZEN)
    prompt = MAIN / "results/ltx-portable-native-prompt-20261202"
    output = MAIN / "results/ltx-portable-native-projections-v2-20261202"
    assert not output.exists()
    state = {
        "status": "running",
        "source_commit": EXPECTED,
        "output": str(output.relative_to(MAIN)),
    }

    def save():
        temporary = STATE.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(STATE)

    save()
    try:
        command = [
            str(MAIN / ".venv/bin/python"),
            str(FROZEN / "scripts/capture_ltx_projection.py"),
            "--prompt",
            str(prompt),
            "--output",
            str(output),
        ]
        environment = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            OPENBLAS_NUM_THREADS="4",
            OMP_NUM_THREADS="4",
            MKL_NUM_THREADS="4",
        )
        log = ROOT / "ltx-portable-native-capture-v2-20261202.log"
        assert not log.exists()
        with log.open("xb") as stream:
            child = subprocess.Popen(
                command,
                cwd=FROZEN,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            state.update(pid=child.pid, log=log.name)
            save()
            print("START", child.pid, flush=True)
            code = child.wait()
        state["returncode"] = code
        save()
        report = json.loads((output / "report.json").read_text())
        assert code == 0 and report["status"] == "complete"
        prior = ROOT / "ltx-native-main-projections-20261202"
        original = json.loads((prior / "report.json").read_text())
        assert (
            original["settings"] == report["settings"]
            and original["weights"] == report["weights"]
            and original["checkpoint_files_sha256"] == report["checkpoint_files_sha256"]
        )
        assert report["native_repeat_matches_bytes"]
        files = []
        for field in ["calls", "capture_steps", "repeat_steps"]:
            assert original[field] == report[field]
            for row in original[field]:
                assert (
                    sha(prior / row["arrays"])
                    == row["arrays_sha256"]
                    == sha(output / row["arrays"])
                )
                files.append({"file": row["arrays"], "sha256": row["arrays_sha256"]})
        for filename, key in [
            ("final-latent.npz", "final_latent_sha256"),
            ("repeat-final-latent.npz", "repeat_final_latent_sha256"),
        ]:
            assert (
                sha(prior / filename)
                == original[key]
                == report[key]
                == sha(output / filename)
            )
            files.append({"file": filename, "sha256": original[key]})
        result = {
            "status": "complete",
            "script_sha256": sha(Path(__file__)),
            "original_capture_report_sha256": sha(prior / "report.json"),
            "portable_capture_report_sha256": sha(output / "report.json"),
            "all_containers_match_bytes": True,
            "files_checked": len(files),
            "files": files,
        }
        comparison = ROOT / "ltx-portable-native-capture-v2-regression-20261202.json"
        assert not comparison.exists()
        comparison.write_text(json.dumps(result, indent=2) + "\n")
        state.update(
            status="complete", all_containers_match_bytes=True, files_checked=len(files)
        )
        save()
        print("COMPLETE", len(files), "exact containers", flush=True)
    except Exception as error:
        state.update(
            status="failed",
            failure={"type": type(error).__name__, "message": str(error)},
        )
        save()
        raise


if __name__ == "__main__":
    main()
