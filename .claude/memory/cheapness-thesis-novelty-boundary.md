---
name: cheapness-thesis-novelty-boundary
description: What is and is not novel in the "conjugacy makes acquisitions cheap" thesis — the plain version is textbook, so the paper must be pitched as systematisation plus measurement.
metadata:
  type: project
---

Literature audit of 2026-08-05 (full detail in `notes/novelty-audit-2026-08.md`).

**Not novel — do not claim:** "conjugacy gives a closed-form EIG" is stated outright in
Rainforth & Foster's *Modern Bayesian Experimental Design* (Statist. Sci. 2024, already
cited) and is the founding motivation of Raiffa & Schlaifer's 1961 preposterior analysis.
Also not novel: the coincidence result (Sebastiani & Wynn 2000; Loredo; Caselton & Zidek),
cost-normalised greedy (Krause & Guestrin), and the D-optimality coordinate hazard (the
reason the locally-optimal-design literature for GLMs exists).

**Closest competitor:** Overstall, "Properties of using Fisher information gain for
Bayesian design of experiments", JSPI 2022 (arXiv:2003.07315) — exponential-family design
objective collapses to a *reduced-dimension space*, same stated motivation. Differs in
using Fisher information gain rather than EIG, and not using conjugacy or the predictive.
**Most important missing citation.** Assessed from abstract only; read the full paper.

**Survives as novel:** conjugacy-preserving design map as an explicit checkable property of
the *design map* (not the model); the Diaconis-Ylvisaker (chi, nu) classification as a
tractability statement; the cost factorisation; and above all the **measured price of
non-membership**, which no source appears to report.

**Why:** the previous research direction died of exactly this failure mode
([[postmortem-maxent-eig-novelty-collapse]] — the mechanism was owned under four
vocabularies none of which used the searched-for phrase).

**How to apply:** pitch the paper as systematisation plus measurement, never as discovery.
The abstract must concede the known fact and state the delta. See
[[paper-thesis-is-cheapness-not-criterion-choice]].
