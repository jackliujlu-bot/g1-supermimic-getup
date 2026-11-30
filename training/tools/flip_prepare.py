"""Make the BONES-SEED backflips feasible for the G1 motors, then they go through fix_and_pack.py.

Human backflips tuck the knees at 1.1-1.3x the G1 knee motor's no-load speed. For each clip, smooth the
joint trajectories with the smallest Gaussian (sigma in frames) that brings every joint's peak speed below
FRAC x its no-load speed; root position/orientation are untouched (the somersault itself is unchanged).
Skips 'hero_landing' clips (land on a knee) and anything that is not a full back somersault.

Usage: python flip_prepare.py STATS_CSV CLIPS_DIR JOINT_PARAMS_JSON OUT_DIR [--frac 0.9]
Writes OUT_DIR/clips/<date>/<name>.npz and OUT_DIR/keep.csv (column rel) for fix_and_pack.py.
"""
import argparse
import csv
import json
import os

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

ap = argparse.ArgumentParser()
ap.add_argument("stats"); ap.add_argument("clips"); ap.add_argument("params"); ap.add_argument("out")
ap.add_argument("--frac", type=float, default=0.9)
a = ap.parse_args()
vlim = np.array(json.load(open(a.params))["vel_limit"])
rows = [r for r in csv.DictReader(open(a.stats)) if "/flip_360" in r["rel"] and "hero_landing" not in r["rel"]]
keep = []
for r in rows:
  src = os.path.join(a.clips, r["rel"].rsplit(".", 1)[0] + ".npz")
  z = dict(np.load(src))
  wb = R.from_quat(z["root_quat_w"][:, [1, 2, 3, 0]]).inv().apply(z["root_ang_vel_w"])
  pitch = np.degrees(wb[:, 1].sum() / 50)
  if pitch > -330:
    print("skip (not a full back somersault)", r["rel"]); continue
  q0 = z["joint_pos"].astype(np.float64)
  sigma, q = 0.0, q0
  while True:
    qd = np.gradient(q, 1 / 50.0, axis=0)
    ratio = (np.abs(qd).max(0) / vlim).max()
    if ratio <= a.frac or sigma > 6:
      break
    sigma += 0.25
    q = gaussian_filter1d(q0, sigma, axis=0, mode="nearest")
  z["joint_pos"] = q.astype(np.float32)
  z["joint_vel"] = qd.astype(np.float32)
  dst = os.path.join(a.out, "clips", r["rel"].rsplit(".", 1)[0] + ".npz")
  os.makedirs(os.path.dirname(dst), exist_ok=True)
  np.savez(dst, **z)
  dev = np.abs(q - q0).max()
  print(f"{r['rel']:58s} sigma {sigma:4.2f} frames  peak qd/vlim {ratio:.2f}  max pose change {np.degrees(dev):4.1f} deg")
  keep.append(r["rel"])
with open(os.path.join(a.out, "keep.csv"), "w", newline="") as f:
  w = csv.writer(f); w.writerow(["rel"]); [w.writerow([k]) for k in keep]
print(f"{len(keep)} clips -> {a.out}")
