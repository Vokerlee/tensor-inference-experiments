"""Verify recorded numerical sources using only the Python standard library."""

import hashlib
import subprocess


def verify_source(report, root):
    if report["status"] != "complete" or report["experiments"]["dirty"]:
        raise ValueError("complete clean-source campaign required")
    commit = report["experiments"]["commit"]
    for name, sha in report["source_sha256"].items():
        source = subprocess.check_output(
            ["git", "show", f"{commit}:scripts/{name}"], cwd=root
        )
        if hashlib.sha256(source).hexdigest() != sha:
            raise ValueError("declared numerical source changed")
    return commit
