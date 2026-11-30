#!/bin/bash
# One command for the get-up + 3-dance show (keypad mode).
#   from your PC:  ssh -t unitree@<robot-ip> '~/supermimic_getup_v10_20261126/show.sh'
# 1. starts the controller (it starts DAMPED; takes over only if the robot is lying, or Unitree's 'ai'
#    service accepts damping), 2. opens the keyboard: 1/2/3 dance, 4 get up, 5 backflip, space = damping,
#    q = close keyboard.
# Closing the keyboard leaves the controller running (the remote still works). To stop everything:
#   ~/supermimic_getup_v10_20261126/stop_getup.sh      (a standing robot goes limp: damp it / hold it first)
cd ~/supermimic_getup_v10_20261126 || exit 1
if [ -f run.pid ] && kill -0 "$(cat run.pid)" 2>/dev/null; then
  echo "controller already running (pid $(cat run.pid))"
else
  bash start_show.sh || exit 1
  L=live_$(cat current_run).log
  echo "taking over the robot (up to ~60 s) ..."
  for i in $(seq 90); do
    grep -qE "DAMPING\. press" "$L" && break
    if ! kill -0 "$(cat run.pid)" 2>/dev/null; then
      echo "controller exited during takeover:"; grep -v ClientStub "$L" | tail -8; exit 1
    fi
    sleep 1
  done
  grep -v "ClientStub\|take sample\|native damp request" "$L" | tail -4
fi
echo
echo "READY (damped). Robot lying: press 4 to get up. Standing still: 1/2/3 = dance, 5 = backflip (if installed). space = DAMPING."
python3 keypad.py
echo "controller still running. stop: ~/supermimic_getup_v10_20261126/stop_getup.sh"
