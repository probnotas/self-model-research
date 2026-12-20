# Rung 18: terrain steps run after the stop rule (deviation, written before running)

SIMULATION ONLY (MuJoCo Playground G1, MJX). Not hardware.

The pre-registered stop rule fired: realistic-noise accuracy on flat ground was 74.5% (< 75%), so PREREG.md says
to stop after step 2. On 2026-12-20 the user asked to run the terrain tests anyway. PREREG.md is not edited.

What is run, unchanged from PREREG.md:
- Step 3: mild (2 cm) and moderate (4 cm) terrain, no sensor noise, same seeds (1800000+), same episodes per
  condition, same frozen Rung 17 run-2 classifier (the clean one, not the noisy refit), same policy (not retrained).
- Step 4: realistic noise on the mild-terrain rollouts, same frozen clean classifier. This only re-scores the
  step-3 rollouts.

How to read it: these results come after the stop rule, so they are a labelled follow-up, not a confirmatory
test. H2 and H3 are scored against their pre-registered bars and reported as they come. H1 stays failed.
