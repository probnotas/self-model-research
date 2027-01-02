# Part 3 pilot: learning the changed body without forgetting, on the G1 and Franka. Pre-registration

Final, 2027-01-01, committed before any test episode was generated. **Simulation only.** Nothing here has run on hardware.

**Question.** After the robot has confirmed a fault in its own body, can it update its self-model to the changed body without forgetting the rest, without repeat alarms, and without ever updating because of an outside event?

**Robots and pipeline.** Unitree G1 and Franka Panda with the frozen Stage 3 pipeline (`rung25_drift_delay`): start-up check, detector, classifier, cutoff, normal ranges. No file of parts 1 and 2 is changed. Moderate sensor errors for every hypothesis.

## The update
1. **Trigger.** Only a repair request starts an update. The request is logged and the repair flag stays raised for the rest of the episode, whatever the update does.
2. **Data.** Wait 60 s, then record 180 s of normal operation, then 10 s to train. The robot is blind to new events during these 250 s. Afterwards the checks start again on new readings only.
3. **What is updated.** The networks that describe the robot's own body: the forward self-model, and on the G1 also its two per-leg inverse models, which the detector uses.
4. **Calibration.** The last quarter of the window is not trained on. It sets one small linear term per joint in the forward model (constant, effort, speed, direction).
5. **Later requests** in the same episode start a new update from the current networks.

| Method | |
|---|---|
| A | No update. The same waiting times, for comparison |
| B | Fine-tune on post-fault data only: 2,000 steps of 512 samples, Adam, learning rate 0.001 falling to 0 |
| **C (primary)** | **The same, with half of every batch from stored healthy data** (40 healthy training runs, 40,000 samples) |
| D | The networks stay frozen. A small add-on (16 hidden units) learns the difference from post-fault data: 1,000 steps, learning rate 0.003, weight decay 0.001 |

B, C and D all get the calibration. The same settings are used for both robots.

### Three things to know about this design
- **Why the calibration exists.** The frozen detector expects each joint's error to carry a small steady pattern, measured with the factory model on the healthy robot. An updated model does not have that pattern, so the detector raised the alarm again even when the error was back to normal.
  The calibration puts half of the pattern back (0.5). **In effect this re-zeroes what the detector sees for that joint,** although no detector file changes. Without it, 10 of 11 Franka training episodes gave a repeat alarm; with it, 6 of 11.
  Putting all of it back raises the error itself, so recovery and repeat alarms pull against each other.
- **The window is longer than the 60 s in the request.** With 60 s and no wait, slow faults were still growing while the robot learned.
- **Nothing here makes the robot move better.** Neither controller uses the self-model. Task performance is reported, but the update cannot change it.

## How the method was chosen (training seeds, not evidence)
Rule, set in the request: best recovery among methods whose forgetting is at most 5%. Fresh training episodes, all four methods on the same data.

| | G1: recovered | G1: forgetting | G1: repeat alarm | Franka: recovered | Franka: forgetting | Franka: repeat alarm |
|---|---|---|---|---|---|---|
| A | 0/12 | 0% | 12/12 | 0/18 | 0% | 18/18 |
| B | 6/12 | 120% | 0/12 | 12/18 | 223% | 7/18 |
| **C** | **6/12** | **1.4%** | 0/12 | **11/18** | **2.6%** | 13/18 |
| D | 4/12 | 86% | 0/12 | 12/18 | 63% | 7/18 |

**C is the only method within the forgetting limit on either robot.** Settings were swept on 11 Franka and 8 G1 training episodes (`logs/sweep_*.log`): waiting time, window, steps, learning rate, replay share (25, 50, 75%) and calibration strength (0 to 1).
No world-only or healthy training run led to an update (0 of 12).

## Episodes
New test seeds, from 9,000,000. Training seeds 8,400,000 to 8,499,999. The schedule is fixed in advance and does not react to the method.

| Kind | G1 | Franka | |
|---|---|---|---|
| Single fault | 120 | 180 | 30 per type: weak, damped (and sticky on Franka), each sudden or over 120 s. Starts at 90 to 150 s. **A new event follows 480 s later,** in turn a world event or a body fault on another joint or leg |
| Two faults | 30 | 30 | 20 minutes. Fault B on another joint or leg, 510 s after fault A |
| World only | 32 | 30 | G1: slippery patch, slippery floor, steady push, slippery strip for one foot. Franka: outside force, obstacle. 180 s each |
| Healthy | 30 | 30 | 10 minutes each, 5 hours per robot |

Secondary check: 40 and 60 more runs of the single-fault kind without added sensor errors, primary method only (the same seeds as the first 40 and 60).

## Hypotheses (moderate sensor errors, method C). Each is judged on each robot; it passes only if both robots pass
- **H1, recovery:** in at least 90% of confirmed single-fault episodes, the updated forward model's error **on the faulty joint or leg** is at most 1.25 times its healthy error. Healthy error: the same episode before the fault, factory model. Measured from the first update
  to the next event, on data not used for training. The same number over all joints is reported next to it; it is easier, because healthy joints dilute it.
- **H2, no forgetting:** (a) on 6 new healthy runs, the error on joints the fault did not touch rises by at most 5% on average; **and** (b) at least 90% of the new events after the first update are judged right.
- **H3, no repeat alarms:** a new repair request between the first update and the next event in at most 5% of episodes.
- **H4, two faults:** in at least 85% of episodes, fault B gets a repair request in time **and** fault A is not flagged again before it.
- **H5, gating:** an update in at most 2% of world-only and healthy episodes together.

**Scoring rules.** A request counts as in time by Stage 3's deadline: 80 s after a sudden fault, 160 s after a slow one. If the robot is still waiting, recording or training because of an earlier request when a new event starts, that event counts as wrong. An episode whose
robot falls within 20 s of a new event without a request is not counted for that event, because three checks cannot finish; the number of these is reported. Point estimates decide. 95% intervals are from 10,000 bootstrap resamples of episodes.

## Forecast
**G1:** H2, H3, H4 and H5 likely pass. **H1 will probably fail,** because after a weak leg the error stayed at 1.2 to 1.9 times normal in training. H4 and the new body faults will have few counted runs, because a G1 with two faulty legs often falls within seconds.
**Franka: H1, H2b, H3 and H4 will probably fail.** Draggy base joints and sticky shoulder joints stayed 2 to 7 times above normal at every setting tried, and the frozen detector keeps flagging them. H2a and H5 likely pass.
The test is run anyway: the request's only stop rule was about forgetting, and these limits are worth measuring.

## Order and rules
1. `results/frozen_md5.txt` lists the code, Stage 3 models and classifiers, and stored healthy data. `test_lane.sh` refuses to run if any of them changed.
2. This file is committed and pushed first. Then G1, then Franka, on the user's Mac. Time cap 12 hours from the start of the work.
3. Nothing is retuned on test seeds. Each finished episode is saved. If the Mac stops (it is on battery), only unfinished episodes are run again, from the same seeds.
4. `report3.py` gives the verdicts and was written before the test.

## Limits known in advance
- Simulation only, two robots, one pilot. Only faults confirmed by the pipeline are learned.
- **If an outside event happens during the 180 s of recording, the robot would learn it as part of its body.** Not tested.
- The repair flag says "body", not which joint. In two-fault episodes, a request before fault B counts as fault A flagged again.
- Stored healthy data comes from simulation of the same robot, doing the same task.
