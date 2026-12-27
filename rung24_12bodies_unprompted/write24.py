"""Builds RESULTS.md from the saved numbers."""
import json
S=json.load(open('results/summary_test.json'))['bodies']; O=json.load(open('../rung23_12bodies/results/summary_test.json'))['bodies']
N=dict(g1="Unitree G1",g1_carry="G1, arms in use",h1="Unitree H1",go1="Unitree Go1",anymal="ANYmal C",ant="Brax Ant",panda="Franka Panda",wx250s="WidowX 250",so100="SO-ARM100",iiwa14="Kuka iiwa 14",sawyer="Rethink Sawyer",ur5e="UR5e")
L=list(N)[:6]; A=list(N)[6:]; p=lambda x:f"{100*x:.1f}%"; f=lambda v:f"{int(v[0])}/{int(v[1])}"
main="".join(f"| {N[b]} | **{p(S[b]['grounded']['accuracy'])}** ({100*S[b]['grounded']['ci'][0]:.1f} to {100*S[b]['grounded']['ci'][1]:.1f}) | {f(S[b]['grounded']['false'])} | **{p(S[b]['stress']['accuracy'])}** ({100*S[b]['stress']['ci'][0]:.1f} to {100*S[b]['stress']['ci'][1]:.1f}) | {f(S[b]['stress']['false'])} | {int(S[b]['grounded']['world_right'][1])} of {120 if b in L else 60} |\n" for b in N)
comp="".join(f"| {N[b]} | {p(O[b]['grounded']['accuracy'])} | {p(S[b]['grounded']['accuracy'])} | {p(O[b]['stress']['accuracy'])} | {p(S[b]['stress']['accuracy'])} | {p(S[b]['grounded']['stage1_classifier'])} / {p(S[b]['stress']['stage1_classifier'])} | {p(S[b]['grounded']['naive'])} / {p(S[b]['stress']['naive'])} |\n" for b in N)
def tab(bs,cs,hd,pr):
    c=lambda v:f"{v['repair']}/{v['counted']}"+(f" (+{v['early']})" if v['early'] else "")
    return f"\n| Body | {' | '.join(hd)} |\n|{'---|'*(len(hd)+1)}\n"+"".join(f"| {N[b]} | "+" | ".join(c(S[b][pr]['per'][k]) for k in cs)+" |\n" for b in bs)
lc=["weak","damp","weak_s","damp_s","weak8","patch","floor","push","onefoot","healthy","long"]; lh=["Weak","Damped","Slow weak","Slow damped","Milder weak*","Patch","Floor","Push","One foot","Normal","Long normal"]
ac=["weak","damp","stick","weak_s","damp_s","stick_s","weak8","force","obstacle","obst2","load","healthy","long"]; ah=["Weak","Damped","Friction","Slow weak","Slow damped","Slow friction","Milder weak*","Force","Obstacle","2x firmer*","Load","Normal","Long normal"]
tabs="".join(f"\n**{t}, {q} noise**\n"+tab(b,c,h,q) for t,b,c,h in (("Legged",L,lc,lh),("Arms",A,ac,ah)) for q in ("grounded","stress"))
m=lambda b,c:"-" if c not in S[b]['grounded']['per'] else " / ".join("none" if S[b][q]['per'][c]['median_s'] is None else f"{S[b][q]['per'][c]['median_s']:.0f}" for q in ("grounded","stress"))
tm="".join(f"| {N[b]} | "+" | ".join(m(b,c) for c in ("weak","damp","stick","weak_s","damp_s","stick_s"))+" |\n" for b in N)
nt="".join(f"| {N[b]} | {f(S[b]['grounded']['noticed']['world'])} | {f(S[b]['grounded']['noticed']['normal'])} | {f(S[b]['stress']['noticed']['world'])} | {f(S[b]['stress']['noticed']['normal'])} |\n" for b in N)
mean=lambda bs,q,D=S:p(sum(D[b][q]['accuracy'] for b in bs)/6)
sm=lambda bs,q,c,D=S:[sum(D[b][q]['per'][c][k] for b in bs if c in D[b][q]['per']) for k in ('repair','early','counted')]
print('weak8',[sm(x,q,'weak8') for q in('grounded','stress') for x in(L,A)],'obst2',[sm(A,q,'obst2') for q in('grounded','stress')],'load',[sm(A,q,'load') for q in('grounded','stress')],'obst',[sm(A,q,'obstacle') for q in('grounded','stress')])
print('noticed world',[sum(S[b][q]['noticed']['world'][0] for b in N) for q in('grounded','stress')],'normal',[[sum(S[b][q]['noticed']['normal'][i] for b in N) for i in (0,1)] for q in('grounded','stress')])
t=f"""# Rung 24 (Stage 2): notice the change, then body or world, on 12 simulated robot bodies. Results

> **For investors.** In simulation, 12 different robots kept checking themselves while they worked: three humanoid set-ups, two robot dogs, a research "ant" and six robot arms. Nobody
> told them when anything went wrong. When a joint or leg was faulty, the method asked for a repair; when the trouble came from outside (a slippery floor, a push, a firm
> obstacle), it stayed quiet. With realistic sensor noise (the "grounded" profile) accuracy was 92.9% to 100% on every robot, and it wrongly asked for a repair in 6 of 1,634
> cases (0.4%). In 35.7 hours of long normal operation it raised no false repair. With much heavier noise (the "stress" profile) accuracy was 85.6% to 100%, with 4 false repairs in those
> hours. It used only signals a real robot has. Each robot had its own trained copy. Nothing here has run on hardware.

**Simulation only.** Pre-registered in `PREREG.md`, commit fda850a, pushed before any test episode. The method was never given the onset time.

## Verdict: all five pass
| Hypothesis | Result | Needed | |
|---|---|---|---|
| **H1** grounded accuracy at least 90%, none under 80% | 12 of 12 bodies; lowest 92.9% | 10 of 12 | **PASS** |
| **H2** grounded false repairs at most 5% | 12 of 12 bodies; highest 1.7% | 10 of 12 | **PASS** |
| **H3** stress accuracy at least 80% | 12 of 12 bodies; lowest 85.6% | 9 of 12 | **PASS** |
| **H4** long normal operation, grounded | 0 false repairs in 35.7 hours | at most 2 | **PASS** |
| **H5** firm obstacle called body, grounded | 2 of 150; at most 1 of 30 on any arm | at most 15 of 150, 20% per arm | **PASS** |

H4's limit is 2 and not 3 because two Ant runs ended in a fall, leaving under 36 hours. One of H5's two came before the obstacle appeared, so it was a false repair but not a mistake about contact.

| Body | Grounded accuracy (95% CI) | Grounded false repairs | Stress accuracy (95% CI) | Stress false repairs | World events counted |
|---|---|---|---|---|---|
{main}
Accuracy is the average of (body faults that got a repair request in time) and (world events that did not). Both noise levels read the same episodes, so they are not independent.
A 100 to 100 interval only means there were no errors to resample: with 0 errors in 120 the true rate could still be about 3%.

Over all bodies, grounded: 1,736 of 1,791 body faults got a repair request, as did 4 of 920 world events and 2 of 714 normal runs.
Stress: 1,645 of 1,791, then 17 of 920 and 12 of 714. Some of those false repairs came before the world event even started: 1 of the 4 grounded and 7 of the 17 stress.

## Against Stage 1
| Body | Stage 1, grounded | **Stage 2, grounded** | Stage 1, stress | **Stage 2, stress** | Stage 1 classifier on these episodes (grounded / stress) | "Anything unusual = body" (grounded / stress) |
|---|---|---|---|---|---|---|
{comp}
- **Not being told the onset cost almost nothing here.** The stages used different episodes, firmer obstacles and a stricter rule for falls, so this is a comparison of results and not a paired test.
- **Refitting mattered most on Franka.** The Stage 1 classifier scored 80.3% on these episodes; the refit one 99.7%. In cross-validation on training episodes, retraining with firm obstacles did nearly
  all of that by itself (98.8%, against 99.2% with the three new contact features). On the legged robots refitting changed little.
- **On Kuka iiwa the refit classifier was slightly worse** under grounded noise (94.4% against 95.6%) and better under stress (85.6% against 76.4%).
- Mean accuracy: legged {mean(L,'grounded')} grounded and {mean(L,'stress')} stress; arms {mean(A,'grounded')} and {mean(A,'stress')}. As in Stage 1, arms suffer more from heavy noise.

## Honest read
1. **Firm contact on Franka is fixed, for contact like this.** 0 of 30 firm obstacles were called body, and 0 of 20 that were twice as firm as anything in training. In every case it is a ball on a spring touched for a few percent of
   the time, frictionless. A jammed gripper, a wall or a person leaning on the arm would be different.
2. **G1 with arms in use passes on thin evidence.** Only 38 of its 120 world events counted, because the other 82 ended in a fall before three checks: 28 of the 38 are pushes and none is the slippery floor. It caught
   only 13 of 30 sudden weak legs, and all 17 misses are falls. By Stage 1's rule its accuracy is the same, 92.9%.
3. **Falls hide faults.** 25 of the 55 grounded misses are robots that fell before a request (17 on G1 with arms in use, 8 on H1). Overall 152 of 720 legged world events were left out for falling too soon, and
   8 because the Ant fell before anything changed.
4. **Kuka iiwa is the weakest arm.** It caught 19 of 30 slow friction faults grounded and 11 of 30 under stress. Its obstacle never became noticeable enough at any stiffness, so H5 says nothing about it.
5. **Heavy noise brings false repairs on arms.** 27 of 720 at stress, against 5 of 720 grounded, plus 4 in the long normal runs (2 on UR5e, 1 each on SO-ARM100 and Kuka iiwa).
6. **36 hours is not a working life.** Zero in 35.7 hours still allows about one false repair every 12 hours.
7. **Staying quiet is not always judging.** Table below: under grounded noise 765 of 920 counted world events were noticed at all.

## Did it notice the world?
Episodes where the fingerprint left its normal range three checks in a row, out of those counted. This only measures noticing and did not feed the decision.

| Body | World, grounded | Normal runs, grounded | World, stress | Normal runs, stress |
|---|---|---|---|---|
{nt}
Of the 765 noticed under grounded noise, 3 were called body.

## Per change type: repair requests
Requests out of episodes counted. "(+1)" is one more request that came *before* the change, which is a false repair and, for a fault, also a miss. * marks types never used in training, with no bar.
{tabs}
**Never-trained types.** Milder faults (0.8x instead of 0.7x): legged 118 of 118 at both noise levels; arms 115 of 120 grounded and 90 of 120 stress. An obstacle twice as firm: called body in 2 of 120 grounded and 3 of 120 stress. **Load** (heavier carried object, not scored): 3 of 180 grounded and 8 of 180 stress.

## Time from the change to the repair request
Median seconds, grounded / stress, counting misses as never. "none" means fewer than half were caught in time.

| Body | Weak | Damped | Friction | Slow weak | Slow damped | Slow friction |
|---|---|---|---|---|---|---|
{tm}
Sudden faults are faster than Stage 1's 20 s because checks no longer start at the onset: a window that is already under way can catch the fault.

## Checks
- **Hidden onset.** The method's function takes only sensor readings, the noise seed and the noise level to simulate. On all 12 bodies its features were bit-identical when called that way, and 10 of 10 forbidden reads were refused.
- **Frozen files.** All 34 code and model checksums matched before and after the test.
- **Recount.** `extra24.py` recomputed accuracy and false repairs from the raw scores with separate code. All 24 results matched.

## Limits
- Simulation only, one simulator, clean single faults of kinds seen in training, one change per episode.
- Sensor noise is independent from step to step. **Real sensors drift, and that matters more for a method that runs all day.** This was not tested.
- The robot is assumed healthy for its first 10 s.
- Each body has its own models and classifier. This is not transfer to a new robot.
- The controllers read clean simulator state; only the attribution method saw noise.
- Body or world only, not which leg or joint.

## Deviations
None from `PREREG.md`. Partial test results were read while the test was running; nothing was changed. `extra24.py` was written after the test.

## Cost and files
Run on a Mac, CPU only: about an hour of training and rehearsal and 70 minutes of test. No pod, $0.
`core24.py` (episodes and the always-on method) | `run24.py` (steps) | `score24.py`, `report24.py` (scoring, before the test) | `extra24.py` (after) | `draft_checks/` | `results/` | `logs/`.
Classifiers and per-episode scores are backed up with checksums in `brax_ant/g1_models_backup/rung24/`.
"""
open('RESULTS.md','w').write(t)
