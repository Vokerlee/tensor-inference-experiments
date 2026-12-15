# Deferred FP8 phase tag verification

This experiment checks how much source information a decoder must retain when
it can select either adjacent FP8 code only after receiving a shared residual
window. The source cell, scale, budget, and decoder interface are fixed within
each case. The decoder sees the lower code, its tag, and the later window.
It owes a legal action only for a window admissible for the actual source.

The frozen protocol uses 16 BF16 phases in each of five regular E4 cells,
25 budgets, and two decoder modes. Window offsets are integers in units of
1/256. An independent auditor calculates both endpoint errors, checks every
legal phase/window query, and searches the conflict graph for a coloring that
uses fewer tags. In the full mode, an exact source must also remain unchanged
on an independently requested upper rounding pass.

| Check | Result |
| --- | ---: |
| Gap, budget, and mode cases | 250 |
| Admissible phase/window queries | 311,234 |
| Checked BF16 source words | 80 |
| Deliberate invalid-carrier controls rejected | 3 |

| Gap | Budget | Crossing tags | Full-mode tags |
| ---: | ---: | ---: | ---: |
| 16 | 16 | 9 | 9 |
| 64 | 160 | 2 | 2 |
| 256 | 160 | 3 | 4 |
| 256 | 240 | 16 | 16 |

The first implementation grouped fine-gap phases for a real-valued window
offset. The initial hosted run rejected it on minimality at gap and budget 16.
Opposite forced choices for two positive phases require a window offset strictly
between two boundaries. Consecutive integer boundaries leave no such offset.
The corrected compiler uses the integer grouping rule. The protocol and
independent auditor stayed byte-identical across the two runs.

The counts establish exact fixed-width tag requirements within the specified
interfaces. Applying them to a packed cache requires a layout, decoder, and
accounting for metadata and bank accesses. The experiment ran on hosted CPU
with synthetic native cells and measures no model quality, accelerator cycles,
or energy use.

The [verification record](index.json) binds the source and attachments to the
[successful run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49669996878)
and the [initial run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49669483228).
