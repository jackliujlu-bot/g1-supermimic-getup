#!/bin/bash
# Wait for the first snapshot of RUN with log iteration >= AT, export it, run the backflip acceptance.
# usage: eval_snapshot_at.sh RUN AT GPU [TRIALS=2]
W=/path/to/workspace; cd $W; RUN=$1; AT=$2; G=$3; N=${4:-2}
while true; do
  S=$(ls -d snapshots/$RUN/*_log* 2>/dev/null | awk -F_log -v a=$AT '$2>=a' | head -1)
  [ -n "$S" ] && break
  kill -0 $(cat logs/$RUN.pid) 2>/dev/null || { S=$(ls -d snapshots/$RUN/*_log* | awk -F_log '{print $2, $0}' | sort -n | tail -1 | cut -d" " -f2); break; }
  sleep 300
done
sleep 60
O=exports/flipeval/${RUN}_$(basename $S); mkdir -p $O
CUDA_VISIBLE_DEVICES=$G supermimic/.venv/bin/python tools/export_tracker.py $S data/lafan_getups/lafan_prone.npz $O/tracker.onnx > $O/export.log 2>&1 || { echo "export failed"; tail -3 $O/export.log; exit 1; }
echo "snapshot $S"
bash tools/flip_eval.sh $O/tracker.onnx $O $N 5000 | tail -5
