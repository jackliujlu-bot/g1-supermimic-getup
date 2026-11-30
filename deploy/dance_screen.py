"""Screen dance clips for a real-robot show: reference stats + one sim2sim run each (deploy stack, no push).
usage: python dance_screen.py OUT.jsonl TRACKER SETTLE_P CLIP_P SETTLE_S CLIP_S --clips a.npz b.npz ...
Per clip: duration, root travel (max distance from the start, m), max reference torso tilt (deg),
peak reference joint speed (rad/s), and from sim2sim: fell?, max torque ratio, torque-saturated fraction,
max joint speed ratio (of the motor's no-load speed)."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim2sim as S
from g1_stack import projected_gravity

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("u", nargs=5)
ap.add_argument("--clips", nargs="+", required=True)
ap.add_argument("--seed", type=int, default=7000)
a = ap.parse_args()
S.HUMAN_TILT = 180.0
for c in a.clips:
  z = np.load(c)
  pos, quat, jv = z["root_pos_w"], z["root_quat_w"], z["joint_vel"]
  tilt = max(np.degrees(np.arccos(np.clip(-projected_gravity(q)[2], -1, 1))) for q in quat)
  ref = dict(clip=os.path.basename(c)[:-4], dur_s=round(len(pos) / 50, 1),
             travel_m=round(float(np.linalg.norm(pos[:, :2] - pos[0, :2], axis=1).max()), 2),
             max_tilt_deg=round(float(tilt), 1), peak_ref_qd=round(float(np.abs(jv).max()), 1))
  S.STAND_POSES[:] = [S.DEFAULT_Q]
  S.UNIFIED = {"tracker": a.u[0], "routines": [(a.u[1], a.u[2]), (a.u[3], a.u[4])], "dance_clip": None}
  r = S.run_dance(None, c, a.seed, push=False)
  keep = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
          if k in ("ok", "fell", "max_torque_ratio", "sat_frac", "max_qd_ratio", "peak_ground_force_bw")}
  with open(a.out, "a") as f:
    f.write(json.dumps({**ref, **keep}) + "\n")
  print(ref["clip"], keep, flush=True)
