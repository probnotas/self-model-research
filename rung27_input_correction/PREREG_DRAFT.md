# Rung 27: take sensor drift out of the reading before the self-model uses it, on 12 simulated bodies. DRAFT

**Draft of 2027-01-01, not a pre-registration yet.** Nothing here is frozen and no test episode exists. **Simulation only.** Nothing has run on hardware.

**Question.** In Rung 26, the arms gave a false repair request in 14 of 36 half-hour normal runs while their joint sensors kept drifting. The cause was that the drifted reading still went into the self-model
(`../rung26_shared_sensor_drift/CAUSE_30MIN.md`). Does correcting the reading first remove those false requests, without hiding faults that grow slowly?

## The one change from Rung 26
Rung 26 estimates each joint's drift once a second and subtracts it from the self-model's **error**. Rung 27 subtracts it from the **reading**, before any model sees it. The next second's error is measured on corrected readings, and that
error updates the drift estimate. Only past readings are used.

**Everything else is Rung 26's, with nothing refit:** the follow rule and its limit (0.000025 rad/s), start-up check, self-models, normal ranges, classifiers, cutoffs, three verdicts in a row, error sizes, faults and scoring.

## What the draft checks showed (training seeds, small, not evidence)
Harsh errors. Both methods read the same runs. One version of the fix was built and nothing was adjusted afterwards.
- **Separate:** only the reading is wrong, and the joint servo knows the true angle.
- **Shared:** the servo uses the same wrong sensor.

**Six arms**

| | Separate, Rung 26 | Separate, Rung 27 | Shared, Rung 26 | Shared, Rung 27 |
|---|---|---|---|---|
| False requests, 30 min normal | **18/60** | **0/60** | 0/60 | 0/60 |
| False requests, 2 h normal | **10/12** | **2/12** | 2/12 | 2/12 |
| Weak joint growing over 10 min, caught | 60/60 | 60/60 | 59/60 | 59/60 |
| Sticky joint growing over 10 min, caught | 29/30 | 29/30 | 29/30 | 29/30 |
| Draggy joint growing over 10 min, caught | 30/30 | 30/30 | 30/30 | 30/30 |
| Weak joint growing over 30 min, caught | 28/30 | 30/30 | 30/30 | 30/30 |
| Other body faults, caught | 179/180 | 180/180 | 180/180 | 180/180 |
| False requests, short normal and world runs | 2/120 | 1/120 | 2/120 | 2/120 |
| False requests, 10 min normal, drift at twice the harsh speed | 6/30 | **10/30** | 0/30 | 0/30 |

**Walking robots** (six bodies separate, five shared)

| | Separate, Rung 26 | Separate, Rung 27 | Shared, Rung 26 | Shared, Rung 27 |
|---|---|---|---|---|
| False requests, 30 min normal | 0/24 | 0/24 | 3/20 | 4/20 |
| Weak leg growing over 10 min, caught | 18/18 | 18/18 | 15/15 | 15/15 |
| Other body faults, caught | 68/72 | 68/72 | 55/60 | 55/60 |

1. **The false requests went away on the arms at 30 minutes.** The 60 runs are the same ones used to find the cause, so they are not fresh evidence. The estimate took up 99% of the drift (middle value).
2. **Slow faults were not hidden,** whether the joint grew weak, sticky or draggy.
3. **Two-hour runs are better but not clean.** In both runs that still failed, the same arm also gave a false request with a shared sensor, so drift in the reading may not be the cause there. This was not examined.
4. **It does not help the walking robots with a shared sensor.** Their false requests have another cause, still unknown.
5. **Drift faster than the follow limit may be slightly worse,** 10 of 30 against 6 of 30.

Two sanity checks passed on four bodies (`draft_checks/follow_check.py`): with the correction switched off, the new loop follows drift as Rung 26 does (largest gap 0.15 mrad), and changing later readings leaves earlier estimates unchanged.

## Episodes
New seeds, never used, from 8,200,000. Harsh errors only. Every run is read by Rung 27 and Rung 26.

| Runs | Arms, each | Walking robots, each |
|---|---|---|
| Normal, 30 min | 18 | 6 |
| Normal, 2 h | 4 | none |
| Weak joint or leg growing over 10 min | 10 | 10 |
| Sticky joint, and draggy joint, growing over 10 min | 10 of each | none |
| Weak joint growing over 30 min | 5 | none |
| Every other change type | 30 | 30 |
| Normal, short | 60 | 60 |
| Normal, 10 min, drift at twice the harsh speed | 10 | none |

12 bodies separate and 11 shared. The Ant is separate only, because its motors are driven by torque.

## Hypotheses
- **H1, half-hour runs:** false requests in at most **5 of the arms' 108** half-hour normal runs, separate. Rung 26 had 14 of 36 on its own test.
- **H2, slow faults not hidden:** at least **90% of the arms' 180** ten-minute faults caught, and at least 80% of each kind (weak, sticky, draggy), separate.
- **H3, faults still caught:** accuracy at least 90% on at least 10 of 12 bodies, none under 80%, separate.
- **H4, shared sensor:** accuracy at least 90% on at least 9 of 11 bodies, none under 80%.
- **H5, false repairs in short runs:** at most 5% on at least 10 of 12 bodies separate, and at least 9 of 11 shared.

Each passes or fails on its own. Point estimates decide; 95% intervals are reported. A slow fault counts as caught if the first request comes between its onset and 30 s after it is complete.

**Forecast.** H1, H2, H3 and H5 are likely to pass. **H4 is the least certain:** in Rung 26's test the G1 with its arms in use scored exactly 90.0% and H1 scored 91.9%, and this change does nothing for them.

## Also reported, no bar
Rung 26 on the same runs, run by run. Two-hour runs, 30-minute faults, double-speed drift, the walking robots' 30-minute runs, and the arms' slow faults with a shared sensor.

## Order and rules
1. Write the run, scoring and report code. Check that the method gets readings and commands only, never the onset, set-up or true errors.
2. Commit and push the final pre-registration, code and checksums.
3. Run the test once per body. Nothing is retuned on test seeds.
4. Recount the results with separate code.

**No refit means no new training,** so the draft checks stand in for a rehearsal. **Where and cost:** the user's Mac, $0, about 4 to 5 hours, estimated from the draft checks' timings.

## Limits known in advance
- Simulation only. **The drift speed is our own choice, with no published source,** and the follow limit depends on it.
- A fault that moves the reading like drift, more slowly than the limit, can still be learned as drift.
- Drift is a straight line. Real drift follows temperature and usually levels off.
- Two hours is not a working day.
- New arm programs, and a still joint told to hold a new angle, are not covered.
- Walking policies and the arm's planner read clean values.
- Each body has its own models. Body or world only, not which joint.

## Decisions for the user
1. **H1's bar.** Recommended: at most 5 of 108, which is under 5%. Looser: 10 of 108, Rung 26's bar for ten-minute runs.
2. **Bodies.** Recommended: all 12, to show that nothing else breaks. Quicker: the six arms only, about 1.5 hours, because the change helps only them.
3. **Walking robots with a shared sensor.** Recommended: keep this rung to one change and look for their cause separately.
