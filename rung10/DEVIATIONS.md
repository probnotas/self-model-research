# Rung 10 deviations from PREREG.md

Each entry: what, why, and when (before or after any result).

1. **Calibration windows after a fall are excluded.** (Implementation clarification, made before any full-scale run.)
   - **What:** `PREREG.md` says z-scores use "all windows in the 100 calibration episodes". Windows that start at or after a calibration episode's fall step are excluded from the calibration mean and SD, and from the late-window statistic.
   - **Why:** calibration is meant to describe nominal behaviour. A body lying on the ground isn't that, and including it would inflate the healthy spread and hide real changes. Found while smoke-testing on CPU with a tiny, untrained humanoid policy that fell in every episode. No full-scale result existed.
