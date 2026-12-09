# Rung 13b: contact-gated probing with per-group normalization (simulation only)

Simulation only: Brax MJX on CPU, never hardware. Code: `probe13b.py`. Outputs: `results_13b/`, `figs_13b/`.

## Why

In Rung 13 the healthy probe response of a leg varied a lot (log-gain SD 0.4 to 0.6), partly because legs were
probed regardless of ground contact. A friction change then looked like a body change. Free limbs (humanoid
arms) were about 3x steadier. Rung 13b probes a leg only while its foot is in the air, and scales each joint
group by its own healthy spread.

## Pre-registration (fixed before any held-out run)

**Unchanged from Rung 13:**
- bodies, policies, body faults and their sizes
- the matched world events and strengths (`results/tune.json`, tuning seeds)
- onset t_c ~ U(4, 6) s and probe times t_c + 0.5, 2 and 5 s
- pairing by fork from one snapshot with the same noise
- amplitude 0.1 (5% of the action range), joint groups, and the lock-in model [sin, cos, 1, t]
- the reference construction (geometric-mean gain, mean unit direction)

**Change 1: contact gating of leg groups** (Ant: all 4 legs; humanoid: both legs).
- **Contact:** a foot is in contact when its MJX foot-floor contact slot has dist < 0. A swing is a run of
  control steps out of contact, with contact on both sides.
- **Leg probe frequency:** the median swing over all swings from t_c to the end of the main run in the 30
  healthy reference episodes. If one cycle at the Rung 13 frequency (Ant 2 Hz, humanoid 4 Hz) fits in it, that
  frequency is kept. Otherwise it is raised so that exactly one cycle fills the median swing.
- **Probe slot,** per probe time and leg: the first swing onset in [probe time, probe time + 1 s) whose swing in
  the main run lasts at least one cycle. If there is none, no probe is possible; these are counted.
- **Fork:** taken at that onset. The sinusoid starts at onset and stops for good when the probed foot touches
  down in the probe fork (cap 1 s).
- **Lock-in window:** the samples before the first touchdown in either fork. The probe is valid only if:
  - the window is at least one cycle,
  - the main run is upright at the snapshot,
  - and neither fork falls while the probe is on.
- **Humanoid arms:** as in Rung 13 step 2: 4 Hz, a 1 s probe from the probe time, lock-in on the first
  35 samples (0.525 s).

**Change 2: per-group normalization and score.**
- From the reference seeds (all probe times pooled), each group gets the SD of its log gain ratio and the SD of
  its phase difference.
- z_gain = log gain ratio / SD and z_phase = phase difference / SD. Group magnitude = |z_gain| + |z_phase|.
- **Per probe time:** the mean of the two largest valid group magnitudes. With one valid group, that group's
  magnitude is used; with none, the probe time is missing.
- **Episode score:** the mean over the valid 2 s and 5 s probe times. Episodes with neither are excluded from the
  AUROC and counted.

**Decision (same bar as Rung 13).** Each body must have:
- body (3 faults pooled) vs world (3 events pooled) AUROC >= 0.80, with bootstrap 95% CI lower bound > 0.60
  (10,000 stratified resamples),
- and probe-caused falls <= 5 percentage points (2 s fork, probe forks minus their paired no-probe forks).

GO = both bodies pass; PARTIAL = Ant only; NO-GO = neither.

**Stop rule (written before running):** if 13b is NO-GO on both bodies, the simulation track for attribution
ends. The next attribution test is on hardware with motor current sensing.

**Seeds:** reference 13100000+ (the Rung 13 reference episodes); held-out 13400000+ (never used before);
Ant adds 500000.

**Reported:**
- per-pair AUROC tables,
- each condition vs healthy and the 0.5 s probe alone,
- the healthy spread before vs after gating,
- probes possible and valid per episode,
- episodes fallen before each probe time,
- probe-caused falls.

Choices I made where the brief left a gap:
- the contact threshold (dist < 0),
- the 1 s search window for a swing onset after each probe time,
- swings counted from t_c on,
- "z-magnitude" defined as |z_gain| + |z_phase|, matching Rung 13's sum,
- one valid group allowed per probe time.

## Reference-seed results that fix the frequency (phase `diag`, before any held-out run)

| | swings | median swing | IQR | swings >= 1 cycle | leg probe frequency | cycle |
|---|---|---|---|---|---|---|
| Ant | 1297 | 8 samples = 0.40 s | 0.10 to 0.55 s | 54% | **2.5 Hz** (raised from 2 Hz: a 2 Hz cycle is 10 samples) | 8 samples = 0.40 s |
| humanoid | 1536 | 21 samples = 0.315 s | 0.015 to 0.33 s | 65% | **4 Hz** (kept) | 17 samples = 0.255 s |

Many swings are 1 to 2 samples long: brief losses of contact that the rule counts as swings.

**Leg probe slots on the reference seeds:**

| | slots | possible | valid | median window |
|---|---|---|---|---|
| Ant | 360 | 225 | 136 | 0.50 s |
| humanoid | 180 | 180 | 175 | 0.315 s |

The 360 Ant slots are 30 episodes x 3 probe times x 4 legs; the 180 humanoid slots are 30 x 3 x 2 legs. A
possible probe is invalid when a fork touched down before one full cycle, the main run had fallen, or a fork
fell.

**Healthy spread, before gating (Rung 13 step 2 reference, shortened window) vs after gating (13b reference).**
The 13b reference episodes are the same seeds, but the snapshots and fork noise differ.

| body | group | SD log gain, before / after | phase SD (rad), before / after | coherence, before / after | probes, before / after |
|---|---|---|---|---|---|
| Ant | leg A | 0.42 / 0.47 | 0.40 / 0.63 | 0.80 / 0.67 | 75 / 27 |
| Ant | leg B | 0.40 / 0.51 | 0.78 / 0.76 | 0.64 / 0.69 | 75 / 41 |
| Ant | leg C | 0.63 / 0.36 | 0.79 / 0.76 | 0.60 / 0.61 | 75 / 38 |
| Ant | leg D | 0.55 / 0.45 | 0.81 / 0.82 | 0.63 / 0.68 | 75 / 30 |
| humanoid | right leg | 0.39 / 0.35 | 0.78 / 0.47 | 0.59 / 0.82 | 90 / 87 |
| humanoid | left leg | 0.31 / 0.23 | 0.73 / 0.29 | 0.64 / 0.94 | 90 / 88 |
| humanoid | right arm (not gated) | 0.18 / 0.22 | 0.30 / 0.24 | 0.87 / 0.88 | 90 / 90 |
| humanoid | left arm (not gated) | 0.12 / 0.14 | 0.17 / 0.15 | 0.93 / 0.93 | 90 / 90 |

**What gating does to the healthy spread:**
- **Humanoid legs:** steadier. Phase SD fell from 0.73 to 0.78 rad to 0.29 to 0.47 rad, and the direction is much
  more consistent. The gain spread fell a little.
- **Ant legs:** no clear improvement. The gain SD went up on two legs and down on two, and the phase SD barely
  moved. A quick check on the reference seeds (not saved as an output) found the Ant feet in contact only
  about 9% of the time, with a median stance of a single 0.05 s sample. So most of its Rung 13 probes were
  already in the air.

## Results (held-out seeds 13400000+; simulation only)

### Decision: NO-GO on both bodies. The stop rule applies: the simulation track for attribution ends.

| | body vs world AUROC (95% CI) | n body / world | probe-caused falls | passes |
|---|---|---|---|---|
| Ant | 0.496 (0.402 to 0.589) | 74 / 77 | +0.13 pp (0.58% vs 0.45%, 1552 pairs) | no |
| humanoid | 0.479 (0.393 to 0.566) | 86 / 90 | -0.08 pp (0.61% vs 0.69%, 2470 pairs) | no |

Both are at chance. The probes are safe. For comparison, Rung 13 step 2 (ungated, max score) had Ant 0.678 and
humanoid 0.493.

### AUROC per pair (2 s and 5 s probes; 95% bootstrap CI)

| Ant | push | force | friction |
|---|---|---|---|
| payload x8 | 0.363 (0.210 to 0.529) | 0.326 (0.173 to 0.491) | 0.383 (0.225 to 0.554) |
| dead motor | 0.616 (0.457 to 0.769) | 0.565 (0.397 to 0.723) | 0.602 (0.437 to 0.753) |
| damping x64 | 0.530 (0.375 to 0.682) | 0.497 (0.342 to 0.652) | 0.519 (0.364 to 0.674) |

| humanoid | push | force | friction |
|---|---|---|---|
| payload x1.25 | 0.382 (0.242 to 0.527) | 0.429 (0.288 to 0.577) | 0.362 (0.226 to 0.504) |
| weak x0.85 | 0.411 (0.263 to 0.559) | 0.473 (0.323 to 0.624) | 0.397 (0.254 to 0.547) |
| stiffness x4 | 0.640 (0.486 to 0.781) | 0.667 (0.518 to 0.803) | 0.615 (0.464 to 0.759) |

**Each condition vs healthy:**

| | payload | weak | joint | push | force | friction |
|---|---|---|---|---|---|---|
| Ant | 0.408 | 0.649 | 0.571 | 0.538 | 0.586 | 0.529 |
| humanoid | 0.490 | 0.592 | 0.777 | 0.657 | 0.594 | 0.676 |

On the humanoid, the push and the friction drop move the score more than the payload or the weak motor do. Only
stiffness x4 stands out.

**0.5 s probe alone (secondary):** Ant 0.561 (0.464 to 0.658), humanoid 0.450 (0.368 to 0.537).

### Probes possible and valid per episode (held-out)

| | leg slots per episode | possible, median (min) | valid, median (min) | leg swings after onset, median | median leg window |
|---|---|---|---|---|---|
| Ant healthy | 12 | 8.5 (2) | 5 (0) | 40 | 0.50 s |
| Ant payload | 12 | 7 (0) | 2 (0) | 67 | 0.45 s |
| Ant weak | 12 | 8 (2) | 4 (0) | 55.5 | 0.55 s |
| Ant joint | 12 | 9 (3) | 5 (1) | 45 | 0.50 s |
| Ant push | 12 | 8.5 (0) | 6 (0) | 40 | 0.50 s |
| Ant force | 12 | 9 (0) | 6 (0) | 42 | 0.50 s |
| Ant friction | 12 | 7 (1) | 2 (0) | 62.5 | 0.45 s |
| humanoid, all conditions except joint | 6 | 6 (6) | 6 (4 to 5) | 50 to 59 | 0.30 to 0.315 s |
| humanoid joint | 6 | 6 (1) | 6 (0) | 53 | 0.315 s |

**Ant: the gating rule removes the most probes in the payload and friction conditions.** Their feet make more,
shorter swings (67 and 62.5 per episode), so fewer swings last a full cycle. Those two conditions have a median
of 2 valid leg probes per episode and a median of 0.5 to 1 valid groups per 2 s / 5 s probe time. Episodes
excluded for having no valid 2 s or 5 s probe:
- Ant: payload 9, weak 6, force 5, friction 5, push 3, healthy 2, joint 1.
- Humanoid: joint 4, all others 0.

### Episodes fallen before each probe (0.5 s / 2 s / 5 s after onset)

| | healthy | payload | weak | joint | push | force | friction |
|---|---|---|---|---|---|---|---|
| Ant | 2/2/2 | 3/3/3 | 2/4/5 | 0/0/0 | 3/3/3 | 5/5/6 | 2/2/2 |
| humanoid | 0/0/0 | 0/0/0 | 0/0/0 | 3/4/5 | 0/0/0 | 0/0/0 | 0/0/0 |

### Other numbers
- **Probe-induced torso displacement** (median, within the lock-in window):
  - Ant: 0.05 to 0.14 m. In Rung 13 it was 0.27 to 0.52 m over the full 1 s; gating and the shorter window keep
    the disturbance small.
  - Humanoid: about 0.01 m.
- **Humanoid probe clipping:** 14 to 17%. Ant: under 0.2%.

### Confounds and limits
- **Ant contact is sparse and flickery.** With stance usually a single 0.05 s sample, "swing" covers most of
  the gait, so gating changes little about when the Ant is probed. It does change which probes survive, and it
  removes more probes from some conditions than others: payload and friction lose the most.
- **Many 1 to 2 sample swings.** They pull the median swing down, which raised the Ant frequency to 2.5 Hz. A
  debounced contact rule would give a longer median, but it was not pre-registered.
- **Two changes at once.** Gating and the new score (top-2 mean of per-group z instead of max of raw values)
  changed together, so their separate effects cannot be told apart. Ant fell from 0.678 (Rung 13 step 2) to
  0.496, and new held-out seeds changed too.
- **Matched displacement, not energy.** The world events were matched in Rung 13 by torso displacement in 1 s.
- **Single policy per body; simulation only.** This is the same as Rung 13.

## Plain-words summary (simulation only)
Probing legs only while the foot is in the air made the humanoid's healthy leg responses steadier, but the
robots still cannot tell their own body faults from outside events. Both scores are at chance (Ant 0.50,
humanoid 0.48) and the bar was 0.80.
Under the stop rule written before the run, the simulation track for attribution ends. The next test belongs on
hardware with motor current sensing.
