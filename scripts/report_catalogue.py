"""Index tracked reports and their explicit links without opening binary artifacts."""

import argparse
from collections import defaultdict
from pathlib import Path
import posixpath
import re
import subprocess
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/catalogue"
RECORD = re.compile(r"^reports/(?:statistics/)?(\d{4}-\d\d-\d\d[^/]*)")
LINK = re.compile(r"\]\(([^)#\s]+)")


def records():
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "reports"], cwd=ROOT, text=True
    )
    files = defaultdict(list)
    for name in names.split("\0"):
        match = RECORD.match(name)
        if match:
            files[match.group()].append(name)
        elif name.startswith("reports/statistics/"):
            raise SystemExit(f"Use a dated statistics archive for {name}")
    return files


def relations(files):
    tracked = {name for members in files.values() for name in members}
    directories = {str(parent) for name in tracked for parent in Path(name).parents}
    outgoing = defaultdict(set)
    incoming = defaultdict(set)
    guides = ["reports/comparisons.md", "reports/README.md", "reports/limitations-and-negative-results.md"]
    for source, members in [*files.items(), (None, guides)]:
        for path in members:
            if not path.endswith(".md"):
                continue
            for link in LINK.findall((ROOT / path).read_text(encoding="utf-8")):
                if ":" in link:
                    continue
                resolved = posixpath.normpath(posixpath.join(posixpath.dirname(path), unquote(link)))
                match = RECORD.match(resolved)
                if match and resolved not in tracked and resolved not in directories:
                    raise SystemExit(f"Broken record link in {path}: {link}")
                if source and match and match.group() != source:
                    target = match.group()
                    outgoing[source].add(target)
                    incoming[target].add(source)
    return outgoing, incoming


def relative(record):
    return "../" + record.removeprefix("reports/")


def entry(record, files):
    label = Path(record).name
    if record in files[record]:
        return f"[{label}]({relative(record)})"
    readme = record + "/README.md"
    if readme in files[record]:
        return f"[{label}]({relative(readme)})"
    return f"[{label}]({relative(record)}/) (files)"


def catalogue(files):
    outgoing, incoming = relations(files)
    days = defaultdict(list)
    for record in sorted(files):
        days[Path(record).name[:10]].append(record)
    index = [
        "# Report catalogue", "", "[Reading guide](../README.md)", "",
        "Each entry represents a dated file or directory under reports or statistics. "
        "An archive may contain several traces. The same study can have both "
        "a narrative report and a data archive. Counts refer to entries.", "",
        "Links in either direction come from relative Markdown links in the "
        "records, including links to artifacts. They show references only. "
        "A blank cell means no link was detected. A files label opens an "
        "archive without its own overview.", "",
        "| Date | Entries | With links to other entries |",
        "|---|---:|---:|",
    ]
    for day in sorted(days, reverse=True):
        group = days[day]
        count = sum(bool(outgoing[r]) for r in group)
        index.append(f"| [{day}]({day}.md) | {len(group)} | {count} |")
        page = [
            f"# Reports for {day}", "", "[All dates](README.md) · [Reading guide](../README.md)", "",
            "Links show citations and artifact references. Read the report for the role of each input.", "",
            "| Report or archive | Links to | Linked from |", "|---|---|---|",
        ]
        for record in group:
            title = entry(record, files)
            for name in files[record]:
                if name.endswith(".md") and name not in (record, record + "/README.md"):
                    title += f" · [{name[len(record) + 1:]}]({relative(name)})"
            cells = [title]
            for refs in (outgoing[record], incoming[record]):
                cells.append("<br>".join(entry(r, files) for r in sorted(refs)))
            page.append("| " + " | ".join(cells) + " |")
        yield day + ".md", "\n".join(page) + "\n"
    yield "README.md", "\n".join(index) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    from find_reports import check

    files = records()
    check(files)
    pages = dict(catalogue(files))
    stale = {p.name for p in OUT.glob("*.md")} - pages.keys()
    if stale:
        raise SystemExit(f"Review obsolete pages before removal: {sorted(stale)}")
    if not args.check:
        OUT.mkdir(exist_ok=True)
    for name, content in pages.items():
        path = OUT / name
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"Stale {name}. Run python3 scripts/report_catalogue.py")
        else:
            path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
