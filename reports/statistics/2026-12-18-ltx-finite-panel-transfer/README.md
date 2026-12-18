# Transfer of gate-prioritized panel issue to LTX

Protocol set before replay. Take all three archived steps, self-attention
and FFN output projections, and blocks divisible by four. This selects
72 captured calls and 288 producer rows. Compare a common order per call
computed only from the first observed gate, an independent row-gate
order diagnostic, the archived order, and reverse order as a placebo.
Use the same N128 formats and two BF16 roundings as the SANA experiment.
The captured transformer adds the gate product to the skip at these
specific cuts. Native kernel fusion and the downstream network remain
outside the declared receiver. The first gate is an early value from
the timestep computation. Per-row reordering is not assumed to be possible
in a batch. Measure whether the common order still gives a gain and what
happens when skip ordering is or is not coordinated.

Prediction. A gate-based order may transfer if gate energy is sufficiently
skewed and predicts downstream reference energy. A weaker result than
SANA, including loss against reverse order, would identify a scope limit.
Do not tune the order based on the observed output. Use exact greedy
and the already verified finite residual allowance. Compare byte cost
and bounded service sensitivity separately.

Follow-up predeclared after reverse order nearly matched the planned gate
order. Move only the last panel or only the highest gate panel to the
front, preserving the rest. Measure how much finite reference energy
these panels release. Also price the simple orders on the same modeled
service profiles. This checks whether a one-panel priority, which
requires less address sequencing than full sorting, suffices on this
capture.
