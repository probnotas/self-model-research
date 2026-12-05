# Rung 12 headline (simulation only)

**The humanoid safety ladder was not tested.** Its fallback policy failed the pre-registered gate three times
(0 of about 120 calibration episodes held for 10 s each time, against 62 to 100% for simply continuing to walk).
So H1 to H4 have no humanoid result.

**On Ant (exploratory), the ladder had 0 falls in 107 failing-change test episodes, against 7 of 107 without it**
(6.5 points fewer; 95% CI 2.8 to 11.2), with 4% false stops on controls. H1's 30-point bar was out of reach, since
Ant's no-ladder fall rate was itself 6.5%. H3 (as safe as stopping outright, but walks 4.0 m further) held. H2 and
H4 did not reach significance.

**Caveats:** the methods diverged numerically before the change, so they were not truly paired. Level 3 (safe
stop) could never fire, because of a ceiling on D0. And Ant's body changes barely cause falls. Treat the Ant
result as a hypothesis, not a finding.

Details: `REPORT.md`. Deviations: `DEVIATIONS.md`.
