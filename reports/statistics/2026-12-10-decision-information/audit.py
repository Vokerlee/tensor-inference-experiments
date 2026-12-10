"""Verify capsule hashes and independently replay all finite decisions."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

folder = Path(__file__).resolve().parent
manifest = json.loads((folder / 'manifest.json').read_text())
archive = folder / 'evidence.zip'
assert sha256(archive.read_bytes()).hexdigest() == manifest['capsule_sha256']
with zipfile.ZipFile(archive) as source, tempfile.TemporaryDirectory() as temporary:
    destination = Path(temporary)
    assert set(source.namelist()) == set(manifest['members'])
    for name, expected in manifest['members'].items():
        path = destination / name
        path.resolve().relative_to(destination.resolve())
        data = source.read(name)
        assert sha256(data).hexdigest() == expected
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    subprocess.run([sys.executable, str(destination / 'scripts/audit_decision_information.py'),
                    str(destination / manifest['result_directory'])], check=True)
