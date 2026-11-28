# Rung 10: briefing for a Claude session on the user's computer

You drive a RunPod GPU pod over SSH with `./pod.sh` (read its header). This folder is the source of truth: edit here, `./pod.sh push`, never edit on the pod.

**Read `PREREG.md` first.** It was committed before any code ran ("rung10 prereg"). **Never edit it.** Any deviation goes in `DEVIATIONS.md` with a reason, and needs the PI's approval if it changes a hypothesis, threshold, seed set, signal definition or window.

## Workflow
```bash
cp pod.env.example pod.env      # fill in from RunPod -> Connect -> "SSH over exposed TCP"
./pod.sh check && ./pod.sh push && ./pod.sh setup && ./pod.sh run      # run_all.sh = phases 1, 2, 3
./pod.sh status                  # every 10 to 15 min
./pod.sh fetch                   # results/*.json, results/run.log, figs/*.png
```
- **`setup` must end with `devices: [CudaDevice(id=0)]`.**
- **After Phase 1,** read each body's `results/<body>/phase1_log.json`, field `adequacy`. If a policy keeps fewer than 90% of the 100 calibration episodes upright, log that in `DEVIATIONS.md` (the pre-registration says the run continues anyway).
- **Phase 1 has a GPU budget of about 1 hour for both PPO runs** (ant 20M steps, humanoid 30M). `results/gpu_time.log` records the wall time per phase.
- **Stop and ask the PI if total GPU time passes 15 hours.**
- **Large files stay on the pod:** `.npz` rollouts and `.pkl` models are not committed (`.gitignore`). The JSON results, logs and `figs/` are committed.

## After each phase, tell the PI
- **3 lines:** what ran, the headline numbers, and any failure.
- **The key plot:** `figs/phase2_auroc.png` after Phase 2, `figs/phase3_auroc.png` after Phase 3.
- **The verdict printed by the script:** H1 after Phase 2; H2 and H3 after Phase 3.

## Rules
- Honest reporting: nulls are results.
- No seed, threshold, window or plot choices after seeing data.
- No em dashes in any write-up.
- Phase 4 (RoboJEPA) only after Phases 1 to 3. Check code and checkpoint support for a simulable embodiment, and download nothing large without asking.
- Deliverables after Phase 3: `REPORT.md` (Report #10 format), `figs/`, and `ARTEM.md` (4 to 5 sentences for the AMI researcher; lead with which signal caught which change, one number, one plot).
