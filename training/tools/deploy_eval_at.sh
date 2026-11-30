#!/bin/bash
# Wait for RUN's snapshot >= AT (or the run's end: AT=final), export it, run the deploy-style flip acceptance.
# usage: deploy_eval_at.sh RUN AT GPU [TRIALS=3]
W=/path/to/workspace; cd $W; RUN=$1; AT=$2; G=$3; N=${4:-3}
if [ "$AT" = final ]; then
  while kill -0 $(cat logs/$RUN.pid) 2>/dev/null; do sleep 120; done; sleep 60
  R=$(head -1 snapshots/$RUN/RUN_DIR | cut -d" " -f3); S=snapshots/$RUN/final; mkdir -p $S
  cp supermimic/$R/actor.pt supermimic/$R/world_model.pt supermimic/$R/critic.pt $S/
else
  while true; do
    S=$(ls -d snapshots/$RUN/*_log* 2>/dev/null | awk -F_log -v a=$AT '$2>=a' | head -1); [ -n "$S" ] && break; sleep 300
  done; sleep 60
fi
O=exports/flipeval/${RUN}_$(basename $S)_deploy; mkdir -p $O
CUDA_VISIBLE_DEVICES=$G supermimic/.venv/bin/python tools/export_tracker.py $S data/lafan_getups/lafan_prone.npz $O/tracker.onnx > $O/export.log 2>&1 || \
CUDA_VISIBLE_DEVICES=$G supermimic/.venv/bin/python tools/export_tracker.py $S data/lafan_getups/lafan_prone.npz $O/tracker.onnx > $O/export.log 2>&1 || { echo export failed; exit 1; }
echo "snapshot $S"
bash tools/flip_deploy_eval.sh $O/tracker.onnx $O $N | tail -4
