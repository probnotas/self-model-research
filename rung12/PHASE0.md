# Rung 12 Phase 0: why hip_z stiffness changes broke Rung 11b (simulation only)

*Brax MJX humanoid, Rung 11 walking policy. Exploratory; run on CPU before the Rung 12 pre-registration, on the
Rung 11b probe seeds and a fresh exploratory seed block (3090000 to 3091999) that Rung 12 does not reuse.*
Scripts: `phase0_hipz.py`, `phase0_timestep.py`, `phase0_stiff8.py`, `phase0_ttf.py`; results:
`results/phase0_{hipz,timestep,stiff8,ttf}.json`.

## Findings (5 bullets)
1. **It is a simulator blow-up, not a fall and not a real effect.** Re-running the Rung 11b probe episodes
   with stiffness and damping x4 on right_hip_z, the state became non-finite at control step 5 (75 ms) in
   12 of 12 episodes (joint velocities up to about 10^15 rad/s). The same seeds at x1 never blew up (max |joint
   velocity| about 41). The 52 control episodes with x4 on other joints never blew up (max about 63).
   Left_hip_z x4 blew up in 1 of 6 episodes; both hip_z joints at x8 blew up in every episode by step 3.
2. **The cause is the integrator, and the numbers predict it.** Brax's MJX humanoid turns off MuJoCo's
   implicit damping (`opt.disableflags = mjDSBL_EULERDAMP`), so joint damping is integrated explicitly, which
   is stable only if dt x damping / inertia < 2. A hip_z joint turns the thigh about its own long axis, so its
   effective inertia is tiny (0.026, against about 2.1 for hip_x and hip_y). Its stability number is 0.58
   nominal, **2.31 at x4 and 4.61 at x8**. Every other actuated joint stays at or below 0.44 even at x8.
3. **A smaller timestep removes it.** At a 5x smaller physics step (0.0006 s, same 15 ms control step), hip_z
   at x4 and x8 neither blew up nor fell (max |joint velocity| about 37), in 8 of 8 episodes.
4. **It explains the 4 flagged Rung 11b lifetimes.** All four had the joint change on a hip_z actuator
   (2700002, 2700003, 2700006 right; 2700000 left). Their probe episodes, which start on the changed body,
   blew up, so the frozen model's imagination error on them was near 1.0: it cannot predict exploding
   states. In lifetimes 2700002 and 2700003, the fall rule counted each blow-up as a fall and the reset loop
   re-blew within a few steps. That gave 2167 of the 2279 humanoid test falls, all in their S2 and S3.
   Rung 11b's humanoid joint-change results are contaminated by this artifact. So are an expected 6 of the
   26 "falls" at x8 in its calibration (hip_z is 2 of 17 actuators, 50 episodes).
5. **Real falls do happen under x8 on other joints, and they are fast.** At x8 on each of the 15 other joints
   (3 episodes each), hip_y and knee caused finite, physical falls at both timesteps, 0.9 to 1.9 s after the
   change. Abdomen_x caused falls at the standard step but not at the smaller one. Right_hip_x showed 2
   occasional blow-ups in 5 episodes that the damping number does not explain. With the walking policy
   only, time from change to fall was 0.4 to 2.0 s for x8 joints (7 of 15 fell), 1.3 to 2.0 s for weak x0.7
   on hip_y or knee (plus one at 8.3 s; 4 of 17 fell), and 1.8 to 6.1 s for payload x1.5 (3 of 17 fell).

## Decision (before the pre-registration)
**Exclude hip_z (humanoid actuators 4 and 8) from the stiffness change** in every Rung 12 condition:
calibration, test, and the fallback policy's domain randomization. The reason is that the failure there is
an integrator artifact, shown three ways:
- the stability number predicts it;
- it vanishes at a smaller timestep;
- velocities reach 10^7 to 10^15 rad/s, which no real joint reaches.

The other 15 joints stay in, at the standard timestep, so the Rung 11 walking policy is reused unchanged.
Any remaining blow-up (state non-finite, or |joint velocity| > 1000 rad/s within 5 steps of the fall) counts
as a fall, as in Rung 10 DEVIATIONS #4. It is also counted separately, and the main tests are repeated
without those episodes (pre-registered sensitivity analysis).

**What this means for the ladder:** many falls come within about 2 s of the change, while Rung 10's D0
window alone is 1 s. Phase 0 therefore suggests the ladder can only help with the slower failures.
