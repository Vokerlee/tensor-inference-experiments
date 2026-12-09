"""Verify the complete capsule and replay both recorded source interfaces."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import zipfile


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    here = Path(__file__).resolve().parent
    manifest = json.loads((here / "manifest.json").read_text())
    raw = (here / manifest["archive"]).read_bytes()
    assert sha256(raw) == manifest["archive_sha256"]
    with zipfile.ZipFile(here / manifest["archive"]) as bundle:
        assert set(bundle.namelist()) == set(manifest["members"])
        for name, digest in manifest["members"].items():
            assert sha256(bundle.read(name)) == digest
        for version in ("initial", "prepared"):
            report = json.loads(bundle.read("data/" + version + "-report.json"))
            assert sha256(bundle.read("data/traces.npz")) == report["arrays_sha256"]
            for name, digest in report["source_sha256"].items():
                assert sha256(bundle.read(manifest["sources"][version][name])) == digest
        with tempfile.TemporaryDirectory(prefix="control-first-audit-") as temporary:
            folder = Path(temporary)
            (folder / "traces.npz").write_bytes(bundle.read("data/traces.npz"))
            module_path = folder / "independent_audit.py"
            module_path.write_bytes(bundle.read(manifest["audit_source"]))
            spec = importlib.util.spec_from_file_location("control_first_independent_audit", module_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            results = {}
            for version in ("initial", "prepared"):
                (folder / "report.json").write_bytes(bundle.read("data/" + version + "-report.json"))
                results[version] = module.audit(folder)
                assert results[version] == json.loads(bundle.read("data/" + version + "-audit.json"))
            inventory = json.loads(bundle.read("data/control-first-inventory-20261209.json"))
            assert inventory["versions_numerically_identical"] and inventory["arrays_byte_identical"]
    return dict(status="passed", archive_members=len(manifest["members"]), versions=results,
                unique_constructed_cases=8, distinct_network_checkpoints=0,
                task_quality_or_target_energy_verified=False)


if __name__ == "__main__":
    print(json.dumps(main()))
