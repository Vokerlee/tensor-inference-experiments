"""Integration checks for causal access, wire sizes and output identity."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from activation_link import compile_stripe


def reference(row, offset):
    values = [(x + offset) // 17 for x in row]
    return bytes(a + 16 * b for a, b in zip(values[::2], values[1::2], strict=True))


class StripeTest(unittest.TestCase):
    def test_exact_programs_and_boundary_failures(self):
        for bits, p, s, budget in (
            (0, 0, 16, 1280),
            (1, 8, 8, 1152),
            (2, 12, 4, 1088),
            (3, 14, 2, 1056),
            (4, 15, 1, 1040),
            (5, 16, 0, 1024),
        ):
            with self.subTest(bits=bits):
                groups = compile_stripe(bits, p, s)
                self.assertEqual(sorted(r for g in groups for r in g.offsets), list(range(17)))
                with self.assertRaisesRegex(ValueError, "storage"):
                    compile_stripe(bits, p + 1, 16)
                if s:
                    with self.assertRaisesRegex(ValueError, "addresses"):
                        compile_stripe(bits, 0, s - 1)
                for start in (0, 128):
                    raw = [
                        bytes((start + 37 * i + j) % 256 for j in range(128))
                        for i in range(17)
                    ]
                    worst = max(self.check_group(group, raw, p, s) for group in groups)
                    self.assertEqual(worst, budget)

    def check_group(self, group, raw, p, s):
        self.assertTrue(all(mark is None for mark in group.marks[:p]))
        record = group.encode(iter(raw))
        self.assertEqual(len(record), 64)
        self.assertEqual(len({row[:16 - s] for row in group.addresses}), 1)
        payloads = []
        for offset in group.offsets:
            seen = []

            def read(i):
                self.assertIn(i, (len(seen), len(seen) + 1))
                self.assertNotIn(i, seen)
                seen.append(i)
                return raw[i]

            wire = list(group.remote_replies(offset, read))
            self.assertEqual(len(seen), 16)
            self.assertEqual(sum(len(x) == 80 for x in wire), len(group.offsets) - 1)
            decoded = list(group.decode(offset, record, iter(wire)))
            expected = [(i, reference(row, offset)) for i, row in enumerate(raw)]
            self.assertEqual(sorted(decoded), expected)
            self.assertEqual([i for i, _ in decoded[:-1]], seen)
            seen.clear()
            local = list(group.local_replies(offset, record, read))
            self.assertEqual(len(seen), 16)
            self.assertEqual(local, [data for _, data in decoded])
            self.assertEqual(sum(map(len, local)), 1088)
            payloads.append(sum(map(len, wire)))
        return max(payloads)

    def test_bad_reply(self):
        group = compile_stripe(0, 0, 16)[0]
        with self.assertRaisesRegex(ValueError, "field size"):
            list(group.decode(0, bytes(64), [bytes(64)] * 16))


if __name__ == "__main__":
    unittest.main()
