cd ~/Downloads/self-model-research/rung27_input_correction; . ./env.sh; A="panda wx250s so100 iiwa14 sawyer ur5e"; PY=../.venv/bin/python
FAULT=stick WORKERS=2 $PY draft_checks/draft27.py arms_slow_stick creep=20:25 $A > logs/draft_arms_slow_stick.log 2>&1 &
FAULT=damp WORKERS=2 $PY draft_checks/draft27.py arms_slow_damp creep=25:30 $A > logs/draft_arms_slow_damp.log 2>&1 &
wait
HOURS=2 WORKERS=3 $PY draft_checks/draft27.py arms_2h long30=20:22 $A > logs/draft_arms_2h.log 2>&1
grep -h "DONE\|Error" logs/draft_arms_slow_*.log logs/draft_arms_2h.log
$PY draft_checks/read27.py arms_slow_stick arms_slow_damp arms_2h 2>&1 | grep -v warp
