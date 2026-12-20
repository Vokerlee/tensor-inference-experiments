# Prefetch useful work across a P/V route decision

The [certified static guard](../2026-12-20-attention-static-guards/README.md)
uses the two archived row pairs of the same head, with exact
late readers and a fixed 128 divisor. Its case-18 full-scan
decision is available at tick 130. The shared prefix consumes
the first BF16 stripe in both rows and then waits. With
different early packets, only the split layout's winning
archived pair shares panels later: [384,640), [640,896) and
[896,1029), all with the same direct representation.

Permit at most one explicit value-only transfer after input
start in addition to the original prefetch lead. It uses
the existing shared link for the original 128 ticks and
writes its one resident panel. Neither the old panel nor any
new queue remains allocated after the overwrite. Prefetch
needs the panel identity and weights, without reading the
probability words. Matrix issue and both exact receipt
obligations remain in the graph. Use the same on-demand
bypass and single resident slot as the parent. Render a
prefix step common only if both continuations can use that
exact physical panel. Count its full service if it extends
past the observation.

Forecast a protected split-layout opportunity: a common
later panel can occupy the idle link after the shared first
stripe and before the observer finishes, then avoid a
subsequent panel miss on both branches. A full fixed-route
search with the same added action may also gain. Require a
strict acceptance improvement while preserving the newly
optimized common static refusal deadline. In the unified
control the archived pair has no unused exact panel in
common after consuming its first stripe. The extended search
may find a different equally fast fallback recipe. If so,
report that alternative separately from the forecast for
the archived pair.

First replay each archived 130-tick guarded optimum without
the added action. Compare the archived route pair with and
without permitting the added action before disclosure at a
matched deadline. Include the same action for each statically
certified common recipe. Search all tied fastest common
fallbacks with the archived narrow case-18 recipe. When
there is no protected improvement, report that scoped
negative result. Other heads, accept recipes and physical
issue constraints are outside this comparison.

## Follow-up after the protected-deadline check

The common-only split layout fails the strengthened deadline.
Invert the finite search to find the earliest refusal among
schedules with strictly faster acceptance, then optimize
acceptance subject to that refusal. Keep the same accepting
recipe and certified static fallback menu. The explicit
transfer may occur only after the decision, before it with a
panel useful to both outcomes, or before it with a panel
useful to just one outcome. That last mode may discard the
loaded panel, but pays its complete cost and holds the same
resident capacity on both outcomes. This checks whether one
can protect the fallback by starting its route-specific
transfer speculatively without consuming all acceptance
margin. It does not change the required numerical evidence.
