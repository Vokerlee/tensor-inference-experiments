import unittest
from dataclasses import replace

from scripts.find_reports import Record, validate


class ReportIndexTest(unittest.TestCase):
    def setUp(self):
        self.row = Record('memory', 'P1', 'case', '2026-01-01-a',
                          'statistics/2026-01-01-a/README.md', 'Tested fallback cost', 'reviewed')
        self.files = {self.row.key: ['reports/' + self.row.path]}

    def test_records_and_artifacts(self):
        data = Record('memory', 'P4', 'artifact', '2026-01-01-a.csv',
                      '2026-01-01-a.csv', 'Measurements for the same fixture', 'reviewed')
        self.files[data.key] = [data.key]
        self.assertEqual(validate(self.files, [self.row, data]), 2)
        self.assertTrue(self.row.matches(['FALLBACK', '01-01']))
        self.assertFalse(self.row.matches(['fallback', 'missing']))

    def test_reject_incomplete_or_misleading_index(self):
        for rows in ([], [self.row, self.row], [replace(self.row, basis='title')],
                     [replace(self.row, path=self.row.path.removesuffix('README.md'))],
                     [replace(self.row, role='artifact')]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                validate(self.files, rows)


class TreeTest(unittest.TestCase):
    def test_collection_size_and_role(self):
        import tempfile
        from pathlib import Path
        from scripts.find_reports import entries

        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            topic = folder / 'topics' / 'memory'
            topic.mkdir(parents=True)
            page = topic / 'case-test.md'
            line = '| P3 | case | [r](../../../r) | Test description | reviewed |\n'
            page.write_text(line * 30)
            self.assertEqual(len(list(entries(folder, ['memory']))), 30)
            for invalid in (line * 31, line.replace('case', 'application')):
                page.write_text(invalid)
                with self.assertRaises(ValueError):
                    list(entries(folder, ['memory']))
