"""Audit backflip clips (BONES-SEED flip_360*) before training: is the reference physically feasible for the G1?

Per clip: duration, airtime (all collision geoms above the floor), total pelvis pitch rotation (deg; -360 = one
back somersault), peak joint speed as a fraction of each motor's no-load speed, worst joint, floor penetration.
Writes a keep list (csv with column `rel`) for fix_and_pack.py.

Usage: python flip_audit.py STATS_CSV CLIPS_DIR JOINT_PARAMS_JSON OUT_KEEP_CSV
"""
import csv
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

stats, clips, params, out = sys.argv[1:5]
P = json.load(open(params))
vlim = np.array(P["vel_limit"])
rows = [r for r in csv.DictReader(open(stats)) if "/flip_360" in r["rel"]]
keep = []
for r in rows:
  z = np.load(os.path.join(clips, r["rel"].rsplit(".", 1)[0] + ".npz"))
  q, w, jv = z["root_quat_w"], z["root_ang_vel_w"], z["joint_vel"]
  wb = R.from_quat(q[:, [1, 2, 3, 0]]).inv().apply(w)
  pitch = np.degrees(wb[:, 1].sum() / 50)
  ratio = np.abs(jv).max(0) / vlim
  j = int(ratio.argmax())
  ok = pitch < -330 and ratio.max() < 1.0 and float(r["pen"]) > -0.05
  name = r["rel"].split("/")[-1].rsplit(".", 1)[0]
  print(f"{'KEEP' if ok else 'skip'} {name:44s} {float(r['dur_s']):4.1f}s air {float(r['support_s']):.2f}s pitch {pitch:6.0f} "
        f"qd/vlim {ratio.max():.2f} ({P['joint_names'][j] if 'joint_names' in P else j}) pen {float(r['pen']):+.3f}")
  if ok:
    keep.append(r["rel"])
with open(out, "w", newline="") as f:
  w_ = csv.writer(f); w_.writerow(["rel"]); [w_.writerow([k]) for k in keep]
print(f"keep {len(keep)} / {len(rows)} -> {out}")
