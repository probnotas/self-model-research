# Rung 10 deviations from PREREG.md

Each entry: what, why, and when (before or after any result).

1. **Calibration windows after a fall are excluded.** (Implementation clarification, made before any full-scale run.)
   - **What:** `PREREG.md` says z-scores use "all windows in the 100 calibration episodes". Windows that start at or after a calibration episode's fall step are excluded from the calibration mean and SD, and from the late-window statistic.
   - **Why:** calibration is meant to describe nominal behaviour. A body lying on the ground isn't that, and including it would inflate the healthy spread and hide real changes. Found while smoke-testing on CPU with a tiny, untrained humanoid policy that fell in every episode. No full-scale result existed.

2. **How H3's reference cases are chosen, which Amendment 1, item 2 left circular.** (Implementation clarification, made before any full-scale run.)
   - **The problem:** Amendment 1 sets the H3 CI level to 1 − 0.05/k, where k is the number of reference cases, but the reference cases are themselves chosen "by the same rule", which already needs that level.
   - **The resolution:**
     1. Reference cases (C inverted) are selected with a (1 − 0.05/k₀) CI, where k₀ is the number of candidate body × change-type cases on confirmatory bodies (up to 6).
     2. A is then tested in the k selected cases with a (1 − 0.05/k) CI.
   - **This is conservative at both steps,** and it is fixed in `phase3.py` before any real data exists.
