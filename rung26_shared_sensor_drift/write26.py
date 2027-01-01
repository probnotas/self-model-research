"""Builds RESULTS.md from the saved numbers. SIMULATION ONLY."""
import json
Z = json.load(open("results/summary_test.json")); S = Z["bodies"]; V = Z["verdict"]; W = Z["without_following"]
N = dict(g1="Unitree G1", g1_carry="G1, arms in use", h1="Unitree H1", go1="Unitree Go1", anymal="ANYmal C", ant="Brax Ant", panda="Franka Panda", wx250s="WidowX 250", so100="SO-ARM100", iiwa14="Kuka iiwa 14", sawyer="Rethink Sawyer", ur5e="UR5e")
LEG, ARM = list(N)[:6], list(N)[6:]; pc = lambda x: f"{100 * x:.1f}%"; fr = lambda v: f"{int(v[0]):,}/{int(v[1]):,}"
acc = lambda b, v, p: (lambda x: f"**{pc(x['accuracy'])}** ({100 * x['ci'][0]:.1f} to {100 * x['ci'][1]:.1f})")(S[b][v][p]) if p in S[b][v] else "not used"
g = lambda b, v, p, k: S[b][v][p][k] if p in S[b][v] else None


def wilson(k, n, z=1.96):
    q = k / n; d = 1 + z * z / n; c = q + z * z / 2 / n; h = z * (q * (1 - q) / n + z * z / 4 / n / n) ** .5; return f"{100 * max(0, (c - h) / d):.1f}% to {100 * min(1, (c + h) / d):.1f}%"


def tot(B, v, p, c):
    """[events, runs] over bodies."""
    a = n = 0
    for b in B:
        if p not in S[b][v]: continue
        x = S[b][v][p]
        if c == "long": a += x["long_false"]; n += x["per"]["long"]["counted"]
        elif c in ("body", "false", "world_right"): a += x[c][0]; n += x[c][1]
        else:
            if c not in x["special"]: return None
            y = x["special"][c]; a += y.get("caught", y.get("false")); n += y.get("counted", y["n"])
    return [a, n]


T = lambda B, v, p, c: (lambda x: "not run" if x is None else fr(x))(tot(B, v, p, c)); ok = lambda x: "**PASS**" if x["passed"] else "**FAIL**"
o = []; w = o.append
w(f"""# Rung 26 (Stage 4): follow slow sensor drift without missing slow faults, on 12 simulated bodies. Results

> **In short.** In Rung 25, joint sensors that kept drifting fast made robot arms ask for repairs they did not need. Rung 26 keeps correcting for that drift while the robot works. On new test runs, the arms gave a false repair request in
> {V['H1']['false']} of {V['H1']['runs']} ten-minute normal runs, against {tot(ARM, 'old', 'sep_harsh', 'long')[0]} with Rung 25's method on the same runs. They still caught {V['H3']['caught']} of {V['H3']['runs']} faults that took ten minutes to grow, against {tot(ARM, 'old', 'sep_harsh', 'creep')[0]}. The method also held up when the
> joint servo used the same wrong sensor. **It is not solved for longer runs:** over 30 minutes the arms still gave a false request in {T(ARM, 'track', 'sep_harsh', 'long30').replace('/', ' of ')} normal runs. The drift speed is our assumption, not a measurement. Nothing here has run on hardware.

**Simulation only.** Pre-registered in `PREREG.md`, commit b5d0081, pushed before any test episode. The method was never given the onset time, the true sensor errors, the error level or the set-up.

Two sensor set-ups. **Separate:** only the reading is wrong, and the servo knows the true angle. **Shared:** the servo uses the same wrong sensor, offset and drift included. The Ant has the separate set-up only.

## Verdict: all five pass
All at the harsh level, the largest sensor errors.

| Hypothesis | Result | Needed | |
|---|---|---|---|
| **H1** arms, false repairs in 10-minute normal runs, separate | {V['H1']['false']} of {V['H1']['runs']} (95% CI {wilson(V['H1']['false'], V['H1']['runs'])}) | at most 10 | {ok(V['H1'])} |
| **H2** accuracy at least 90%, none under 80%, separate | {V['H2']['bodies']} of {V['H2']['of']} bodies; lowest {pc(V['H2']['lowest'])} | 10 of 12 | {ok(V['H2'])} |
| **H3** arms, 10-minute weak joint caught, separate | {V['H3']['caught']} of {V['H3']['runs']} (95% CI {wilson(V['H3']['caught'], V['H3']['runs'])}) | at least 96 | {ok(V['H3'])} |
| **H4** accuracy at least 90%, none under 80%, shared | {V['H4']['bodies']} of {V['H4']['of']} bodies; lowest {pc(V['H4']['lowest'])} | 9 of 11 | {ok(V['H4'])} |
| **H5** false repairs at most 5% | separate {V['H5']['separate']} of 12, highest {pc(V['H5']['highest_separate'])}; shared {V['H5']['shared']} of 11, highest {pc(V['H5']['highest_shared'])} | 10 of 12 and 9 of 11 | {ok(V['H5'])} |

The intervals treat runs as independent, although each arm has its own models.
**H4 passes with no room on one body:** G1 with arms in use scored exactly {pc(S['g1_carry']['track']['sh_harsh']['accuracy'])} with a shared sensor. One more miss would have put it under 90%. The hypothesis would still have passed (10 of 11).
**These bars do not cover the main weakness, runs longer than 10 minutes** (section after next).

| Body | Separate, harsh (95% CI) | False repairs | Shared, harsh (95% CI) | False repairs | World events counted, separate |
|---|---|---|---|---|---|""")
for b in N: w(f"| {N[b]} | {acc(b, 'track', 'sep_harsh')} | {fr(g(b, 'track', 'sep_harsh', 'false'))} | {acc(b, 'track', 'sh_harsh')} | {fr(g(b, 'track', 'sh_harsh', 'false')) if b != 'ant' else 'not used'} | {g(b, 'track', 'sep_harsh', 'world_right')[1]} of {120 if b in LEG else 60} |")
w(f"""
Accuracy is the average of (body faults that got a repair request in time) and (world events that did not). It is not AUROC. A 100 to 100 interval only means there were no errors to resample.

## What following the drift is worth
Same episodes, harsh level. "Following off" is Rung 26 with only the following switched off, so the difference between the first two columns comes from following alone.

| Arms, separate | Rung 26 | Following off | Rung 25 method |
|---|---|---|---|""")
rows = [("False repairs, 10-minute normal runs", "long"), ("Weak joint growing over 10 minutes, caught", "creep"), ("Body faults caught, core runs", "body"), ("False repairs, world and normal runs", "false"), ("False repairs, 30-minute normal runs", "long30"), ("Weak joint growing over 30 minutes, caught", "creep30"), ("False repairs, double-speed drift, 10 minutes", "fast")]
tab = lambda B, p: [w(f"| {t} | **{T(B, 'track', p, c)}** | {T(B, 'fixed', p, c)} | {T(B, 'old', p, c)} |") for t, c in rows]
tab(ARM, "sep_harsh"); w("\n| Arms, shared | Rung 26 | Following off | Rung 25 method |\n|---|---|---|---|"); tab(ARM, "sh_harsh")
w("\n| Walking robots, separate (6 bodies) | Rung 26 | Following off | Rung 25 method |\n|---|---|---|---|"); tab(LEG, "sep_harsh"); w("\n| Walking robots, shared (5 bodies) | Rung 26 | Following off | Rung 25 method |\n|---|---|---|---|"); tab(LEG, "sh_harsh")
w(f"""
- **Following matters where the reading alone drifts, and mostly on arms.** With it off, H1 fails ({W['H1']['false']} of {W['H1']['runs']}) and H3 fails ({W['H3']['caught']} of {W['H3']['runs']}). H2, H4 and H5 pass without it.
- **With a shared sensor, following makes little difference.** On walking robots it was slightly worse in long runs, on small counts: {T(LEG, 'track', 'sh_harsh', 'long30').replace('/', ' of ')} false in 30-minute runs with it and {T(LEG, 'fixed', 'sh_harsh', 'long30').replace('/', ' of ')} without. ANYmal C went from {S['anymal']['fixed']['sh_harsh']['special']['long30']['false']} of 6 to {S['anymal']['track']['sh_harsh']['special']['long30']['false']} of 6.
- Rung 25's method had 73 of 108 on its own test and {tot(ARM, 'old', 'sep_harsh', 'long')[0]} of 108 on these new episodes.

## The weakness: runs longer than 10 minutes, and faster drift
No bar was set for these. False repairs with Rung 26, harsh level. 6 runs of 30 minutes and 10 double-speed runs per body.

| Body | 30 minutes, separate | 30 minutes, shared | Double-speed drift, separate | Double-speed drift, shared |
|---|---|---|---|---|""")
sp = lambda b, p, c: f"{S[b]['track'][p]['special'][c]['false']}/{S[b]['track'][p]['special'][c]['n']}" if p in S[b]["track"] else "not used"
for b in N: w(f"| {N[b]} | {sp(b, 'sep_harsh', 'long30')} | {sp(b, 'sh_harsh', 'long30')} | {sp(b, 'sep_harsh', 'fast')} | {sp(b, 'sh_harsh', 'fast')} |")
R = json.load(open("results/false_repair_times.json")); tm = sorted(t for b in ARM for c, _, t in R[f"{b}/track/sep_harsh"] if c == "long30")
w(f"""
- **On every arm, at least one 30-minute normal run ended in a false request** (separate set-up). Of the {len(tm)} requests, {sum(t <= 600 for t in tm)} came in the first 10 minutes; the earliest was at {tm[0]} s and the middle one at about {round((tm[len(tm) // 2 - 1] + tm[len(tm) // 2]) / 2)} s. The drift in these runs is slower than the follow limit, so the limit alone does not explain them. **Cause, found after the test on training seeds:** the drifted reading still goes into the self-model uncorrected (`CAUSE_30MIN.md`).
- **So the H1 result holds for 10 minutes, not for a working shift.** Following cuts the 30-minute problem in half. It does not remove it.
- **Read the 30-minute faults with care.** On arms, {T(ARM, 'track', 'sep_harsh', 'creep30').replace('/', ' of ')} were caught (separate), but normal runs of that length also gave false requests, so some of these catches may be luck.
- **Unitree H1 with a shared sensor** gave false requests in {sp('h1', 'sh_harsh', 'long30').replace('/', ' of ')} 30-minute runs and {sp('h1', 'sh_harsh', 'fast').replace('/', ' of ')} double-speed runs.
- Drift at double speed can be faster than the follow limit, so false requests there were expected.

## Slow faults, per body
A weak joint or leg that fades to 0.7x over 10 minutes (20 runs), harsh level. "Middle time" is from the onset to the request, over the caught runs.

| Body | Separate, caught | Middle time | Shared, caught | Middle time |
|---|---|---|---|---|""")
cr = lambda b, p: (lambda x: f"{x['caught']}/{x['n']} | {x['median_s']:.0f} s")(S[b]["track"][p]["special"]["creep"]) if p in S[b]["track"] else "not used | "
for b in N: w(f"| {N[b]} | {cr(b, 'sep_harsh')} | {cr(b, 'sh_harsh')} |")
w(f"""
The weakest arm was WidowX 250. On the Ant, both missed runs were falls in the first two seconds, before the fault began. G1 with arms in use fell in {S['g1_carry']['track']['sep_harsh']['special']['creep']['fell']} of 20 of these runs (separate), each time after the request.

## Smaller sensor errors
| Body | Separate, moderate | Shared, moderate | No added errors |
|---|---|---|---|""")
for b in N: w(f"| {N[b]} | {acc(b, 'track', 'sep_moderate')} | {acc(b, 'track', 'sh_moderate')} | {acc(b, 'track', 'sep_grounded')} |")
B12 = LEG + ARM
w(f"""
False repairs, all bodies: {T(B12, 'track', 'sep_moderate', 'false')} separate, {T(B12, 'track', 'sh_moderate', 'false')} shared, {T(B12, 'track', 'sep_grounded', 'false')} with no added errors. In 10-minute normal runs: {T(B12, 'track', 'sep_moderate', 'long')}, {T(B12, 'track', 'sh_moderate', 'long')} and {T(B12, 'track', 'sep_grounded', 'long')}.

## A fault already there at start-up (no bar)
Weak joint or leg from the first step, harsh, caught within 120 s: {T(LEG, 'track', 'sep_harsh', 'weak0')} on walking robots and {T(ARM, 'track', 'sep_harsh', 'weak0')} on arms (separate); {T(LEG, 'track', 'sh_harsh', 'weak0')} and {T(ARM, 'track', 'sh_harsh', 'weak0')} (shared).
Many walking runs ended too early to count: on G1 with arms in use only {S['g1_carry']['track']['sep_harsh']['special']['weak0']['counted']} of 20 counted (separate), and on H1 only {S['h1']['track']['sh_harsh']['special']['weak0']['counted']} of 20 (shared).

## By change type, harsh (repair requests / counted runs)
For body faults high is good. For everything else low is good. "(+1)" means a request before the change, which is wrong for every type.
""")
CL = dict(weak="Weak", damp="Damped", weak_s="Slow weak", damp_s="Slow damped", patch="Patch", floor="Floor", push="Push", onefoot="One foot", healthy="Normal"); CA = dict(weak="Weak", damp="Damped", stick="Friction", weak_s="Slow weak", damp_s="Slow damped", stick_s="Slow friction", force="Push", obstacle="Firm obstacle", load="Load*", healthy="Normal")
for t, B, C in (("Walking robots", LEG, CL), ("Arms", ARM, CA)):
    for p, q in (("sep_harsh", "separate"), ("sh_harsh", "shared")):
        w(f"**{t}, {q}**\n\n| Body | " + " | ".join(C.values()) + " |\n|" + "---|" * (len(C) + 1))
        for b in B:
            if p in S[b]["track"]: w(f"| {N[b]} | " + " | ".join((lambda x: f"{x['repair']}/{x['counted']}" + (f" (+{x['early']})" if x["early"] else ""))(S[b]["track"][p]["per"][c]) for c in C) + " |")
        w("")
P = lambda b, p, c: (lambda x: f"{x['repair']} of {x['counted']}")(S[b]["track"][p]["per"][c])
w(f"""*Load is a heavier object in the gripper. It has no right answer here and does not count in the accuracy.

- **G1 with arms in use** still has thin evidence. It caught {P('g1_carry', 'sep_harsh', 'weak')} sudden weak legs (separate) and {P('g1_carry', 'sh_harsh', 'weak')} (shared), and only {S['g1_carry']['track']['sep_harsh']['world_right'][1]} of 120 world events counted, because it usually fell. No floor event counted at all.
- **Unitree H1** caught {P('h1', 'sep_harsh', 'damp')} sudden damped legs (separate) and {P('h1', 'sh_harsh', 'damp')} (shared). It scored {pc(S['h1']['track']['sh_harsh']['accuracy'])} with a shared sensor. The rehearsal's 84.1% had made this the most likely failure.
- **Kuka iiwa 14** missed 6 of 30 slow friction faults in both set-ups.

## Checks
- Checksums of all 105 frozen files matched before and after the test. The test ran once per body and nothing was retuned.
- `recount.py`, written separately from the scoring code, gave the same counts for all 12 bodies, all methods and all levels (139 sets), including the long runs and slow faults. It also confirmed that no verdict was read after a fall.
- Signal checks passed on all 12 bodies before the test: readings and commands only, with no onset, label or true error.
- Classifiers, normal ranges and test scores are backed up, with checksums in `results/backup_md5.txt`.
- Ran on the user's Mac. Cost: $0.

## Limits
- Simulation only. **The drift speed is our own choice, with no published source,** and the follow limit was set from it. Only one follow limit was tried.
- The method cannot tell drift from a joint fault that moves the error more slowly than the limit.
- Drift is a straight line. Real drift follows temperature and usually levels off.
- The longest runs were 30 minutes, with 6 normal runs per body.
- In the shared set-up only the joint servo uses the wrong sensor. Walking policies and the arms' planner still read clean values, and delay and jitter reach only the method.
- The robot must be healthy, or clearly faulty, at start-up. A new arm program is not covered.
- Each body has its own models. Body or world only, not which joint.

## Next
Two open points: correct the drift in the reading before it reaches the self-model, without hiding slow faults (see `CAUSE_30MIN.md`), and measure the drift of a real joint sensor, because every drift result here rests on an assumed speed. Any change to the method needs its own pre-registration.""")
open("RESULTS.md", "w").write("\n".join(o) + "\n")
