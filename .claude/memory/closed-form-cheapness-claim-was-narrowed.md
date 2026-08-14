---
name: closed-form-cheapness-claim-was-narrowed
description: The negative control showed a non-conjugate grid belief costs about what an analytic predictive costs, so the paper's cost claim was narrowed to a scaling statement on 2026-08-06.
metadata:
  type: project
---

**Do not write that "the absence of a closed form is expensive."** The negative control
(`notes/negative-control-otto.md`, run 2026-08-06) refuted it. Infotaxis and entrotaxis on a
grid belief cost `1.4e-4` and `7.3e-5` seconds per candidate, against `7.1e-6` to `1.3e-4`
for the paper's analytic members — the same order — and three to four orders below nested
Monte Carlo's `8.7e-2` to `1.6` s.

**What the paper now claims instead**, in `sec:experiments_control` and in a third
qualification after Theorem 1 in `sec:cpv_cost`: the baseline in `eq:cost` is nested Monte
Carlo specifically, an enumerative belief is a **third position** costing `O(cells)`, and
what survives is that the separation Theorem 1 buys is *unconditional in the size of the
state space*. Measured grid scaling is linear, log-log slope 0.98 above 2000 cells, reaching
27x the dearest analytic member at 68921 cells.

Two sentences in `sec:experiments_cost` were correspondingly narrowed from "the price of not
having a closed form" to the price of estimating the marginal by nested sampling.

**Why:** this is the objection a reviewer reaches for first — infotaxis is a famous cheap
policy — and the draft's framing invited it. Conceding it up front is what makes Section 5
a control rather than a confirmation, which is the same "systematisation plus measurement,
never discovery" posture as [[cheapness-thesis-novelty-boundary]].

**How to apply:** when editing cost language anywhere in the paper, check it against this.
Related: [[paper-thesis-is-cheapness-not-criterion-choice]],
[[paper-vocabulary-is-active-sensing]].
