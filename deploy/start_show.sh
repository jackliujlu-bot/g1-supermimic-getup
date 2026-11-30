#!/bin/bash
# v10 show (keypad mode): starts DAMPED. Keyboard: python3 keypad.py  -> 1/2/3 dance, 4 get up, 5 backflip, space = damping.
# The backflip (key 5) is enabled only if policies/flip.onnx and motions/backflip_002_A304_x.npz are present.
# Remote: UP/RIGHT/DOWN = dance 1/2/3, LEFT or START/A = get up, R2 or L2+B = damping. Stop: bash stop_getup.sh
cd ~/supermimic_getup_v10_20261126
if [ -f run.pid ] && kill -0 $(cat run.pid) 2>/dev/null; then echo "already running (pid $(cat run.pid))"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S); echo $TS > current_run; : > cmds.txt
FLIP=""; [ -f policies/flip.onnx ] && [ -f motions/backflip_002_A304_x.npz ] && FLIP="--flip policies/flip.onnx motions/backflip_002_A304_x.npz"
export PYTHONPATH=/home/unitree/supermimic_dance_20261103_f8f60d7/python_deps
setsid nohup bash -c "tail -f cmds.txt | exec python3 -u run_g1.py --backend real --iface eth0 --unified policies/tracker.onnx policies/settle_prone.onnx motions/lafan_prone.npz policies/settle_supine.onnx motions/lafan_supine.npz --dance motions/dance_hiphop_box_step_R_loop_003__A321.npz motions/dance_freedom_wheels_001__A466.npz motions/victory_dance_macarena_change_direction_R_001__A321.npz --getup-timeout 45 --keypad $FLIP --diag --log live_$TS.npz" > live_$TS.log 2>&1 < /dev/null &
sleep 2
pgrep -n -f "^python3 -u run_g1.py" > run.pid
echo "started pid $(cat run.pid), log live_$TS.log"
