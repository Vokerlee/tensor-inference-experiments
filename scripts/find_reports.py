"""Find a small set of study entry points without opening any study or artifact."""
import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / 'reports/guide'
TOPICS = {
    'decision': 'Observation, information and timing of a decision',
    'precision': 'Quantization, formats and numerical precision',
    'receiver': 'Propagation through nonlinear operations and joins',
    'convolution': 'Convolution, im2col and Winograd',
    'matrix': 'Matrix execution, accumulation and reduction order',
    'memory': 'Storage, reuse and compression',
    'schedule': 'Scheduling, ports and data movement',
    'attention': 'Attention and token selection',
    'sparsity': 'Sparsity and skipping work',
    'workload': 'Model profiles, tasks and input data',
    'method': 'Baselines, controls and experimental methods',
}
BRANCHES = {
    'quality': ('decision', 'precision', 'receiver'),
    'resources': ('matrix', 'convolution', 'sparsity', 'schedule', 'memory'),
    'transfer': ('workload', 'attention', 'method'),
}
ROLES = ('foundation', 'application', 'case', 'artifact')
REASONS = ('reviewed', 'comparison', 'limits', 'title', 'files')
ROW = re.compile(r'^\| (P[1-4]) \| (\w+) \| \[([^\]]+)\]\(\.\./\.\./\.\./([^)]+)\) \| ([^|]+) \| (\w+) \|$')


@dataclass(frozen=True)
class Record:
    topic: str
    priority: str
    role: str
    name: str
    path: str
    summary: str
    basis: str

    @property
    def key(self):
        return 'reports/' + self.path.removesuffix('/README.md').rstrip('/')

    def matches(self, words):
        text = f'{self.name} {self.path} {self.summary} {self.topic}'.casefold()
        return all(word.casefold() in text for word in words)


def entries(folder=GUIDE, topics=TOPICS):
    for topic in topics:
        for page in sorted((folder / 'topics' / topic).glob('*.md')):
            count = 0
            priority = ''
            for line_no, line in enumerate(page.read_text(encoding='utf-8').splitlines(), 1):
                if not line.startswith('|') or line.startswith(('|---', '| Read ')):
                    continue
                match = ROW.fullmatch(line)
                if not match:
                    raise ValueError(f'Invalid index row at {page}:{line_no}')
                row = Record(topic, *match.groups())
                if not page.name.startswith(row.role + '-') or row.priority < priority:
                    raise ValueError(f'Check role and priority order in {page}:{line_no}')
                count += 1
                priority = row.priority
                yield row
            if not 1 <= count <= 30:
                raise ValueError(f'Expected 1–30 rows in {page}. Split by workload or mechanism.')


def validate(files, rows):
    seen = set()
    for row in rows:
        key = row.key
        if key in seen or key not in files:
            raise ValueError(f'Duplicate or unknown report: {key}')
        seen.add(key)
        expected = key if key in files[key] else key + '/README.md'
        if expected not in files[key]:
            expected = key + '/'
        if expected != 'reports/' + row.path or row.name != Path(key).name:
            raise ValueError(f'Wrong entry point or label: {row.path}')
        if row.role not in ROLES or row.basis not in REASONS or row.topic not in TOPICS:
            raise ValueError(f'Unknown classification: {key}')
        if (row.priority == 'P4') != (row.role == 'artifact'):
            raise ValueError(f'P4 is reserved for artifacts: {key}')
        if row.priority == 'P1' and row.basis != 'reviewed':
            raise ValueError(f'P1 needs editorial review: {key}')
        if not 8 <= len(row.summary.strip()) <= 200:
            raise ValueError(f'Use one brief description: {key}')
    missing = sorted(set(files) - seen)
    if missing:
        raise ValueError(f'Add {len(missing)} entries to reports/guide. First missing: {missing[:3]}')
    return len(seen)


def synthesis(topic):
    path = GUIDE / 'topics' / f'{topic}.md'
    text = path.read_text(encoding='utf-8').split('| Read |', 1)[0]
    lines = [line for line in text.splitlines() if line.startswith('**')]
    for line, label in zip(lines, ('Finding', 'Limit', 'Evidence'), strict=True):
        if not line.startswith(f'**{label}.** ') or len(line) > 500:
            raise ValueError(f'Check {label} in {path}')
    return lines


def check(files):
    tracked = set(subprocess.check_output(
        ['git', 'ls-files', '--', 'reports/guide'], cwd=ROOT, text=True
    ).splitlines())
    landing = (GUIDE / 'README.md').read_text(encoding='utf-8')
    tracked_reports = {path for members in files.values() for path in members}
    for branch, topics in BRANCHES.items():
        page = GUIDE / f'{branch}.md'
        if f']({branch}.md)' not in landing or str(page.relative_to(ROOT)) not in tracked:
            raise SystemExit(f'Unlinked branch: {branch}')
        text = page.read_text(encoding='utf-8')
        for topic in topics:
            path = GUIDE / 'topics' / f'{topic}.md'
            if f'](topics/{topic}.md)' not in text or synthesis(topic)[0].split('** ')[1] not in text:
                raise SystemExit(f'Reconcile {topic} finding in {page}')
            links = path.read_text(encoding='utf-8')
            pages = set((path.with_suffix('')).glob('*.md'))
            listed = {path.parent / s for s in re.findall(r'\]\((' + topic + r'/[^()]+\.md)\)', links)}
            if not pages or pages != listed or any(str(p.relative_to(ROOT)) not in tracked for p in pages | {path}):
                raise SystemExit(f'Check staged collection pages and their links in {path}')
    for topic in TOPICS:
        evidence = synthesis(topic)[-1]
        links = set(re.findall(r'\]\(\.\./\.\./([^)]+)\)', evidence))
        if len(links) < 2 or any('reports/' + link not in tracked_reports for link in links):
            raise SystemExit(f'Check the evidence links for {topic}')
    try:
        count = validate(files, entries())
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(f'Checked {count} dated records in {len(TOPICS)} topics')


def review_additions(base):
    """Existing entries can keep their imported classification until reviewed."""
    diff = subprocess.check_output(
        ['git', 'diff', '--unified=0', base, '--', 'reports/guide/topics'],
        cwd=ROOT, text=True,
    )
    previous = {line[1:].replace('](../../', '](../../../', 1)
                if '](../../../' not in line else line[1:]
                for line in diff.splitlines() if line.startswith('-| P')}
    for change in diff.splitlines():
        if change.startswith('+| P') and change[1:] not in previous:
            match = ROW.fullmatch(change[1:])
            if not match or match[6] != 'reviewed':
                raise SystemExit(f'Add a reviewed description to {change[1:100]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('words', nargs='*', help='All terms must occur in the path, topic or description')
    route = parser.add_mutually_exclusive_group()
    route.add_argument('--topic', choices=TOPICS)
    route.add_argument('--branch', choices=BRANCHES)
    parser.add_argument('--role', choices=ROLES)
    parser.add_argument('--priority', choices=('P1', 'P2', 'P3', 'P4'))
    parser.add_argument('--basis', choices=REASONS)
    parser.add_argument('--counts', action='store_true')
    parser.add_argument('--summary', action='store_true', help='Read one topic conclusion without its table')
    parser.add_argument('--review-since', metavar='COMMIT', help='Require reviewed additions since a base commit')
    parser.add_argument('--limit', type=int, default=5)
    parser.add_argument('--offset', type=int, default=0)
    args = parser.parse_args()
    if args.summary and args.branch:
        print((GUIDE / f'{args.branch}.md').read_text(encoding='utf-8').split('| Topic |')[0].strip())
        return
    if args.summary:
        if not args.topic:
            parser.error('--summary needs --topic')
        print(*synthesis(args.topic), sep='\n')
        return
    if args.review_since:
        if not re.fullmatch(r'[0-9a-f]{40}', args.review_since):
            parser.error('Use the full base commit ID')
        review_additions(args.review_since)
        return
    if not 1 <= args.limit <= 20 or args.offset < 0:
        parser.error('Use 1–20 results and a nonnegative offset')
    filters = ('topic', 'role', 'priority', 'basis')
    topics = (args.topic,) if args.topic else BRANCHES.get(args.branch, TOPICS)
    rows = [r for r in entries(topics=topics) if r.matches(args.words) and all(
        getattr(args, k) in (None, getattr(r, k)) for k in filters)]
    rows.sort(key=lambda r: r.name, reverse=True)
    rows.sort(key=lambda r: r.priority)
    if args.counts:
        counts = Counter((r.topic, r.priority) for r in rows)
        print('topic P1 P2 P3 P4')
        for topic in topics:
            print(topic, *(counts[topic, f'P{i}'] for i in range(1, 5)))
    else:
        for r in rows[args.offset:args.offset + args.limit]:
            print(f'{r.priority} {r.role} {r.topic} ({r.basis}) reports/{r.path}\n  {r.summary}')
    print(f'{len(rows)} catalogue entries. A report and its archive can describe the same experiment.')


if __name__ == '__main__':
    main()
