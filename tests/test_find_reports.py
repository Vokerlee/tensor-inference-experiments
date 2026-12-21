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
