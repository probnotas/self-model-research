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
