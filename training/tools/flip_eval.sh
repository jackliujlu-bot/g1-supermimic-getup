#!/bin/bash
# Backflip acceptance on 4 floors: 11 distinct backflips (no mirrors) x TRIALS x 4 floors, held-out seeds.
# usage: flip_eval.sh TRACKER.onnx OUT_DIR [TRIALS=3] [SEED_BASE=5000]
W=/path/to/workspace; T=$(readlink -f $1); mkdir -p $2; O=$(readlink -f $2); N=${3:-3}; SB=${4:-5000}
PY=$W/supermimic/.venv/bin/python; cd $W/deploy; export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
C=$(ls $W/data/flips_final/flip_360_*.npz | grep -v "_M.npz")
for f in hard:"" soft:"--soft 1.0" rough:"--terrain 0.015" roughsoft:"--terrain 0.015 --soft 0.6"; do
  n=${f%%:*}; a=${f#*:}
  for c in $C; do
    $PY flip_eval.py $T $c --trials $N --seed-base $SB $a $FLIP_EVAL_ARGS > $O/${n}_$(basename $c .npz).txt 2>&1 &
  done
done
wait
for n in hard soft rough roughsoft; do
  echo "$n $(cat $O/${n}_*.txt | grep -c ': FLIP') / $(cat $O/${n}_*.txt | grep -cE 'seed [0-9]+:')  (fell after rotating: $(cat $O/${n}_*.txt | grep -c ': fell'), no rotation: $(cat $O/${n}_*.txt | grep -c ': no-rot'))"
done | tee $O/summary.txt
cat $O/*_*.txt | grep -E "seed [0-9]+:" | awk '{for(i=1;i<=NF;i++){if($i=="tq")t=$(i+1); if($i=="sat")s=$(i+1); if($i=="qd")q=$(i+1); if($i=="impact")m=$(i+1)}; print t, s, q, m}' | sed 's/bw//' | \
  awk '{t+=$1; s+=$2; q+=$3; m+=$4; if($1>T)T=$1; if($3>Q)Q=$3; if($4>M)M=$4; n++} END {printf "hw mean: torque %.2f sat %.3f qd %.2f impact %.1fbw | max: torque %.2f qd %.2f impact %.1fbw\n", t/n, s/n, q/n, m/n, T, Q, M}' | tee -a $O/summary.txt
