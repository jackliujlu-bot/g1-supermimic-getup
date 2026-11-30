#!/bin/bash
# Deploy-style backflip acceptance on 4 floors: 11 distinct transition clips x TRIALS, held-out seeds.
# usage: flip_deploy_eval.sh FLIP.onnx OUT_DIR [TRIALS=2] [V10.onnx]
W=/path/to/workspace; F=$(readlink -f $1); mkdir -p $2; O=$(readlink -f $2); N=${3:-2}
V=$(readlink -f ${4:-$W/exports/release_v10/tracker.onnx})
PY=$W/supermimic/.venv/bin/python; cd $W/deploy; export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
C=$(ls $W/data/flipx_final/flip_360_*_x.npz | grep -v "_M_x.npz")
for f in hard:"" soft:"--soft 1.0" rough:"--terrain 0.015" roughsoft:"--terrain 0.015 --soft 0.6"; do
  n=${f%%:*}; a=${f#*:}
  for c in $C; do $PY flip_deploy_eval.py $V $F $c --trials $N --seed-base 5000 $a > $O/${n}_$(basename $c .npz).txt 2>&1 & done
done
wait
for n in hard soft rough roughsoft; do
  echo "$n $(cat $O/${n}_*.txt | grep -c ': FLIP') / $(cat $O/${n}_*.txt | grep -cE 'seed [0-9]+:')  (fell after rotating: $(cat $O/${n}_*.txt | grep -c ': fell'), no rotation: $(cat $O/${n}_*.txt | grep -c ': no-rot'))"
done | tee $O/summary.txt
