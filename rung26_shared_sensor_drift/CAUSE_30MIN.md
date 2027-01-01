# Why the arms still gave false repair requests in 30-minute runs

**Simulation only. Exploratory, after the Rung 26 test, with no bar set in advance.** Training seeds never used before; no test run was used. Models, normal ranges, classifiers and cutoffs are Rung 26's, unchanged.

**Answer: Rung 26 corrects the self-model's error, but not the reading that goes into the self-model.** The self-model forecasts each joint from its current reading. Following subtracts the average error from the forecast's result, but the
drifted reading still goes in. As the drift grows, the self-model works on inputs further and further from what it was trained on, and its errors start to change with the arm's movement. Subtracting a steady average cannot remove that.
The classifier then sees growing errors that look like a fault.

## The test
Six arms, 10 normal runs of 30 minutes each, harsh errors, separate set-up. Each of the 60 runs was simulated once and read in different ways.

| What drifts | False repair requests | Typical joint error (spread over 10 s, after following), last 5 minutes |
|---|---|---|
| Everything, as in the test | **18 of 60** | 5.8 mrad |
| Nothing (offset, delay and jitter kept) | **0 of 60** | 2.8 mrad |
| Only the reading being forecast | **0 of 60** | 2.8 mrad |
| Only the readings the self-model forecasts from | **21 of 60** | 5.8 mrad |
| Everything, but the drift stops after 15 minutes | **10 of 60** | 3.8 mrad |

In the first two minutes the spread is 2.8 mrad in every row.

- **The input path alone reproduces the problem.** The output path alone causes none of it.
- **Following is not too slow.** With only the output drifting, it took up 95% of the drift (middle value) and no run gave a false request.
- **Size matters, not only speed.** When the drift stopped after 15 minutes, 10 runs still gave a false request after that point. So a higher follow limit would not fix this.

## Which joints
The same 60 runs, with the drift given to only some of the joints:

| Joints that drift | False repair requests |
|---|---|
| All | 18 of 60 |
| Only joints that never move in the arm's program | 14 of 60 |
| Only the joints that move | 9 of 60 |

Both kinds matter. On UR5e all 6 false requests came back with only the still joints drifting, and none with only the moving joints. A still joint normally stays within about 6 mrad of its command, so a drift of up to 30 mrad is far outside what
the self-model has seen. On other arms the split is mixed, and the counts are small.

**This fits the shared set-up,** where the arms had 1 false request in 36 runs in the test. There the servo moves the arm until the wrong reading matches the command, so the reading stays close to what the self-model expects.

## What follows from it
**Likely fix, not tested:** subtract the followed drift from the joint reading before it goes into the self-model, as the start-up check already does with the offset. "Nothing drifts" shows the best case: 0 of 60.
**The risk:** a slow fault would then also be removed from the input, which could hide it. That has to be tested with slow faults, and needs its own pre-registration.

## Limits
- 60 training runs, 10 per arm. Franka gave no false request in any version here, though it gave 1 of 6 in the test.
- Arms with the separate set-up only. **The walking robots' false requests with a shared sensor (9 of 30 in the test) were not examined** and may have another cause, since there the robot really stands and walks differently.
- The start-up check was done once per run, on the full readings, and shared by all versions.
- The version with everything drifting gave output identical to the real method on all 6 arms checked.

Code: `cause_checks/cause30.py`, `cause_checks/cause30_read.py`. Numbers: `results/cause30.json`, `results/cause30_split.json`, `logs/`
