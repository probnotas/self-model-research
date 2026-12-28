"""Builds RESULTS.md from the saved numbers."""
import json, os
J=lambda n: json.load(open(f'results/{n}.json')); Z=J('summary_test'); S=Z['bodies']; X={b:J(f'extra_{b}') for b in S if os.path.exists(f'results/extra_{b}.json')}; W=J('drift_when')
N=dict(g1="Unitree G1",g1_carry="G1, arms in use",h1="Unitree H1",go1="Unitree Go1",anymal="ANYmal C",ant="Brax Ant",panda="Franka Panda",wx250s="WidowX 250",so100="SO-ARM100",iiwa14="Kuka iiwa 14",sawyer="Rethink Sawyer",ur5e="UR5e")
L=list(N)[:6]; A=list(N)[6:]; LV=('grounded','moderate','harsh'); p=lambda x:f"{100*x:.1f}%"; f=lambda v:f"{int(v[0]):,}/{int(v[1]):,}"
ac=lambda b,q:f"**{p(S[b][q]['accuracy'])}** ({100*S[b][q]['ci'][0]:.1f} to {100*S[b][q]['ci'][1]:.1f})"
main="".join(f"| {N[b]} | {p(S[b]['grounded']['accuracy'])} | {ac(b,'moderate')} | {f(S[b]['moderate']['false'])} | {ac(b,'harsh')} | {f(S[b]['harsh']['false'])} | {S[b]['moderate']['world_right'][1]} of {120 if b in L else 60} |\n" for b in N)
old="".join(f"| {N[b]} | {p(S[b]['moderate']['stage2_method']['accuracy'])} | {p(S[b]['moderate']['accuracy'])} | {f(S[b]['moderate']['stage2_method']['false'])} | {p(S[b]['harsh']['stage2_method']['accuracy'])} | {p(S[b]['harsh']['accuracy'])} | {f(S[b]['harsh']['stage2_method']['false'])} |\n" for b in N)
tot=lambda q,k,D=lambda x:x:[sum(D(S[b][q])[k][i] for b in N) for i in (0,1)]
lng="".join(f"| {N[b]} | {S[b]['grounded']['long_false']} | {S[b]['moderate']['long_false']} | {S[b]['harsh']['long_false']} |\n" for b in A)
fs="".join(f"| {N[b]} | "+" | ".join(f(S[b][q]['faulty_at_start'][:2]) for q in LV)+" |\n" for b in N)
su="".join(f"| {N[b]} | {S[b]['moderate']['startup']['offset_before_mrad']:.1f} to {S[b]['moderate']['startup']['offset_left_mrad']:.1f} | {S[b]['harsh']['startup']['offset_before_mrad']:.1f} to {S[b]['harsh']['startup']['offset_left_mrad']:.1f} | {S[b]['harsh']['startup']['delay_error_ms']:.1f} ({S[b]['harsh']['startup']['delay_error_p95_ms']:.1f}) |\n" for b in N)
def tab(bs,cs,hd,q):
    c=lambda v:f"{v['repair']}/{v['counted']}"+(f" (+{v['early']})" if v['early'] else "")
    return f"\n| Body | {' | '.join(hd)} |\n|{'---|'*(len(hd)+1)}\n"+"".join(f"| {N[b]} | "+" | ".join(c(S[b][q]['per'][k]) for k in cs)+" |\n" for b in bs)
lc=["weak","damp","weak_s","damp_s","patch","floor","push","onefoot","healthy","long"]; lh=["Weak","Damped","Slow weak","Slow damped","Patch","Floor","Push","One foot","Normal","Long normal"]
cc=["weak","damp","stick","weak_s","damp_s","stick_s","force","obstacle","load","healthy","long"]; ch=["Weak","Damped","Friction","Slow weak","Slow damped","Slow friction","Push","Firm obstacle","Load*","Normal","Long normal"]
tabs="".join(f"\n**{t}, {q}**\n"+tab(b,c,h,q) for t,b,c,h in (("Legged",L,lc,lh),("Arms",A,cc,ch)) for q in LV)
vn=dict(none="None",offset="Joint offset",drift="Joint drift",imu_offsets="IMU offsets",delay="Delay",imu_delay="Extra IMU delay",jitter="Jitter",all="All together",all_servo="All together, servo also believes the offset")
def ex(v,bs,k,i=None):
    bs=[b for b in bs if b in X and v in X[b]]
    return None if not bs else sum(X[b][v][k] if i is None else X[b][v][k][i] for b in bs)
def cell(v,bs): return "not used" if ex(v,bs,'body',0) is None else f"{ex(v,bs,'body',0)}/{ex(v,bs,'body',1)}, {ex(v,bs,'false',0)}/{ex(v,bs,'false',1)}, {ex(v,bs,'long_false')}/{6*len([b for b in bs if b in X and v in X[b]])}"
xt="".join(f"| {vn[v]} | {cell(v,L)} | {cell(v,A)} |\n" for v in vn)
V=Z['verdict']; fm,fh=tot('moderate','false'),tot('harsh','false'); om,oh=(tot(q,'false',lambda x:x['stage2_method']) for q in ('moderate','harsh')); lh_=V['H4']; n90=lambda q:sum(S[b][q]['stage2_method']['accuracy']>=.9 for b in N)
fsn=[sum(S[b]['moderate']['faulty_at_start'][i] for b in N) for i in (0,1)]; ok=lambda h:"**PASS**" if V[h]['passed'] else "**FAIL**"
t=f"""# Rung 25 (Stage 3): sensor offset, drift and delay, on 12 simulated robot bodies. Results

> **For investors.** In simulation, 12 different robots kept checking themselves while their sensors read slightly wrong, wandered and arrived late, as real sensors do. In its first 20 seconds each robot
> measured its own sensor errors and corrected for them. At the moderate error level, accuracy was {p(V['H1']['lowest'])} to 100% on every robot, with {fm[0]} wrong repair requests in {fm[1]:,} cases. Without that
> start-up check, the previous method fell below 90% on {12-n90('moderate')} of the 12. **One limit:** when an arm's joint sensors kept drifting fast, the arms often asked for a repair they did not need within ten
> minutes. **A second limit is more serious:** these tests assume each robot's motor controller still knows the true joint angle. In a small extra check where the controller believed the wrong angle too, all six arms and
> the G1 with arms in use failed. The error sizes are assumptions, not measurements of these robots. Nothing here has run on hardware.

**Simulation only.** Pre-registered in `PREREG.md`, commit 2074bd3, pushed before any test episode. The method was never given the onset time or the true sensor errors.

## Verdict: all five pass
| Hypothesis | Result | Needed | |
|---|---|---|---|
| **H1** moderate accuracy at least 90%, none under 80% | {V['H1']['bodies']} of 12 bodies; lowest {p(V['H1']['lowest'])} | 10 of 12 | {ok('H1')} |
| **H2** moderate false repairs at most 5% | {V['H2']['bodies']} of 12 bodies; highest {p(V['H2']['highest'])} | 10 of 12 | {ok('H2')} |
| **H3** harsh accuracy at least 80% | {V['H3']['bodies']} of 12 bodies; lowest {p(V['H3']['lowest'])} | 9 of 12 | {ok('H3')} |
| **H4** long normal operation, moderate | {lh_['false']} false repair in {lh_['hours']:.1f} hours | at most {lh_['limit']} | {ok('H4')} |
| **H5** no added errors, accuracy at least 90%, none under 80% | {V['H5']['bodies']} of 12 bodies; lowest {p(V['H5']['lowest'])} | 10 of 12 | {ok('H5')} |

**These bars do not cover the main weakness: long runs at the harsh level.** There the arms raised {lh_['harsh_false']} false repairs in 108 ten-minute runs (next section but one).
**They also assume the servo is not fooled by the joint offset.** When it is, at the harsh level, the arms fail (see "Which error does the damage").
H4's limit is 2 and not 3 because one Ant run ended in a fall.

| Body | No added errors | Moderate accuracy (95% CI) | Moderate false repairs | Harsh accuracy (95% CI) | Harsh false repairs | World events counted |
|---|---|---|---|---|---|---|
{main}
Accuracy is the average of (body faults that got a repair request in time) and (world events that did not). All levels read the same episodes, so they are not independent.
A 100 to 100 interval only means there were no errors to resample: with 0 errors in 120 the true rate could still be about 3%.

## What the start-up check is worth
The frozen Stage 2 method, on the same episodes and readings:

| Body | Moderate, Stage 2 method | **Moderate, Stage 3** | Stage 2 method's false repairs | Harsh, Stage 2 method | **Harsh, Stage 3** | Stage 2 method's false repairs |
|---|---|---|---|---|---|---|
{old}
False repairs over all bodies: {om[0]} of {om[1]:,} against {fm[0]} of {fm[1]:,} at moderate, {oh[0]} of {oh[1]:,} against {fh[0]} of {fh[1]:,} at harsh. So Stage 2's result does not carry over to sensors with these errors without the check.
Part of the gain may come from refitting the classifier and normal ranges on episodes with these errors; the test does not separate the two. On G1 with arms in use, the check made no difference at moderate.

## The weakness: fast joint drift on arms
False repairs in 18 normal runs of 10 minutes per arm (legged bodies: none at any level in the test):

| Arm | No added errors | Moderate | Harsh |
|---|---|---|---|
{lng}
At harsh, each joint drifts by up to 0.01 rad over the 10 minutes. The check measures errors once and never again, so a growing drift eventually looks like a fault.
The first of these requests came at {min(min(v) for v in W['asks'].values() if v):.0f} s, and half had come by {sorted(x for v in W['asks'].values() for x in v)[lh_['harsh_false']//2]:.0f} s. The drift size is our own choice, with no published source, and drift here never stops.
At the moderate level (0.002 rad over 10 minutes) this did not appear. **Hours of drift were not tested, at any level.**

## Which error does the damage (training seeds, after the test, no bar)
One harsh error at a time, five runs per change type, ten normal and six long runs on each body. Each cell: body faults caught, false repairs on world and normal runs, false repairs in long runs.

| Error | Legged | Arms |
|---|---|---|
{xt}
XNOTE

## A fault already there at start-up (no bar)
20 runs per body with a weak joint or leg from the first step. Caught means a request within 120 s.

| Body | No added errors | Moderate | Harsh |
|---|---|---|---|
{fs}
At moderate, {fsn[0]} of {fsn[1]} counted runs were caught. I had forecast the opposite in the draft. The self-model comes from a healthy robot, so most weak joints still look wrong after the start-up correction. **WidowX is the exception** (7 of 20).
On G1 with arms in use, 17 of 20 runs ended too early to count. Milder faults present at start-up were not tested.

## How well the robots measured their own sensors
Middle value over runs. Offsets are the typical size per joint in thousandths of a radian, before and after the check. The truth was used only for this table.

| Body | Joint offset, moderate | Joint offset, harsh | Delay error, harsh, ms (95% of runs within) |
|---|---|---|---|
{su}
## By change type (repair requests / counted runs)
For body faults high is good. For everything else low is good. "(+1)" means a request before the change, which is wrong for every type.
{tabs}
*Load is a heavier object in the gripper. It has no right answer here and does not count in the accuracy.

- **G1 with arms in use** still has thin evidence: only 36 of 120 world events counted, because it usually fell, and it caught 11 of 30 sudden weak legs. None of this depends on sensor errors.
- **H1** missed 11 of 30 sudden damped legs at moderate.
- **Weakest arms:** slow weakness on WidowX (19 of 30 at moderate, 12 of 30 at harsh) and friction on Kuka iiwa (21 of 30 sudden, 22 of 30 slow at moderate).

## Checks
- Checksums of all 62 frozen files matched before and after the test. The test ran once per body and nothing was retuned.
- A recount written separately from the scoring code (`recount.py`) gave the same counts on all 12 bodies and all three levels.
- The signal checks passed on all 12 bodies before the test: readings only, no onset, label or true error.
- Results, classifiers and normal ranges are backed up, with checksums in `results/backup_md5.txt`.
- Ran on the user's Mac. Cost: $0.

## Limits
- Simulation only. Error sizes come from training ranges in papers, one chip flyer and, for drift, our own choice.
- **The robot has to be healthy, or clearly faulty, at start-up.** The check has no factory record to compare with.
- Delay stays constant within a run, apart from jitter, and all joints share it. No dropped readings.
- **The robots' controllers and servos read clean signals.** A real one may believe the same wrong sensor. With the servo fooled by the harsh joint offset, all six arms and G1 with arms in use failed.
- Drift is a straight line and long runs are 10 minutes.
- Each body has its own models. Body or world only, not which joint.

## Next
**Fix two things in simulation before a real robot arm:** the case where the servo believes the wrong joint reading, and slow drift during long runs. The second must not teach the robot to ignore a slowly growing fault;
re-measuring at rest or against a stored factory record are two options. Both need their own pre-registration. After that, a real arm would replace this stage's assumed offset, drift and delay with measured ones.
"""
note=open('xnote.txt').read().strip() if os.path.exists('xnote.txt') else 'XNOTE'
open('RESULTS.md','w').write(t.replace('XNOTE',note)); print(xt); print(len(X),'extra bodies')
