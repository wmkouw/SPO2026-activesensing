---
name: paper-thesis-is-cheapness-not-criterion-choice
description: The SPO paper's thesis is the chi/nu decomposition of the design map, not "when do criteria differ"; scope decisions on what stays in the main text.
metadata:
  type: project
---

**Thesis (settled 2026-08-06).** Not "conjugacy makes acquisitions cheap" — that is textbook
(see [[cheapness-thesis-novelty-boundary]]). The thesis is:

> A conjugacy-preserving design map decomposes into a **chi-component** (direction of the
> sufficient-statistic update) and a **nu-component** (size of the pseudo-count increment).
> A nu-design sets the learning rate of the predictive recursion, a chi-design sets its
> direction. The decomposition is checkable and exhaustive, and it is what makes every
> criterion a univariate function of one scalar, hence cheap.

The draft instead headlines "when does the choice of criterion matter" (the `A(u)`-constant
condition), which is Sebastiani & Wynn 2000 and stays only as a corollary.

**Verified results now in hand:** nu-coordinate covers beta-binomial, Dirichlet-multinomial,
gamma-shape, gamma-Poisson, replicate Gaussian; Proposition 1's degrees are **wrong** for the
replicate Gaussian (-1 and 0, not 1 and 2) and must be restated on the sufficient statistic
`T(y)`; splitting invariance is a corollary that the draft currently discovers twice
empirically; Poisson-GIG (Sichel) is a member the draft lacks.

**Scope decisions (2026-08-06), main text vs Discussion:**
- Mixtures of conjugate priors — out (quadrature). Discussion.
- Martingale posteriors — out of main text (as a model class they reintroduce Monte Carlo,
  because `A(u)` needs predictive resampling). Discussion. **But the DY algebra they would
  have framed stays in Section 3 under its own name** — the recursion, the martingale property
  under adaptive design, the concentration condition, splitting invariance.
- Neural processes / PFNs — Discussion. Do not write "not probabilistic"; they are
  probabilistic models, calibration is the real caveat.
- GPs / marginalisation dimension `D <= 1` — Discussion; promoting it needs a new novelty search.

**Why:** every simplification call depends on which property is the thesis.

**How to apply:** full staged plan in `notes/simplification-plan.md`; supporting derivations in
`notes/nu-coordinate-and-beyond-conjugacy.md` and `notes/martingale-posterior-reading.md`.
