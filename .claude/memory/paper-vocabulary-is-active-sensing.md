---
name: paper-vocabulary-is-active-sensing
description: The SPO paper is written for the active sensing community; "design map" and related optimal-experimental-design wording were retired on 2026-08-06.
metadata:
  type: project
---

The paper targets the **active sensing** community, not optimal experimental design. On
2026-08-06 `main.tex` was rewritten accordingly. Current vocabulary:

| Retired | Current |
| --- | --- |
| design map | sensing action |
| the design, a design variable ($u$) | the action |
| $\nu$-design / $\chi$-design | $\nu$-action / $\chi$-action |
| design space / grid / functional / leverage | action space / grid / functional / leverage |
| design-dependent, -free, -controlled | action-dependent, -free, -controlled |
| adaptive design | adaptive action selection |

Definition 2 was restructured with the vocabulary: an **action** $u$ is conjugacy-preserving
if the likelihood it induces has the DY form; the **action space** is conjugacy-preserving if
this holds at every $u$; the map from $u$ to the joint law of $(T_u(y), \kappa(u))$ is the
**increment law**. Previously a *family of likelihoods* was itself called the "design map",
which does not survive the translation — an action is a thing taken, not a family.

**Deliberately still "design"** (literature and domain names, not our vocabulary): *Bayesian
experimental design*, *Bayesian D-optimal design*, *Waveform design* (Table 1), waveform and
receiver design in the sensor-management paragraph, *MIMO pilot design* (Section 5.3), and the
Overstall paragraph in Section 3.3, which discusses his design vectors and design points in
classical terms.

**Why:** the community that should cite this paper says "action" and "data acquisition"; the
OED wording made the paper read as addressed to a different field.

**How to apply:** never reintroduce "design map" or "$\nu$-design" when editing. Note that
[[paper-thesis-is-cheapness-not-criterion-choice]] and
[[cheapness-thesis-novelty-boundary]] still describe the thesis in the retired wording —
read them as chi/nu components of the *sensing action*. Backup of the pre-rewrite draft is
`main.tex.predesign`.
