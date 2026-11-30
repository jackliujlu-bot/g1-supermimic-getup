"""Backflip acceptance test in sim2sim (CPU MuJoCo, deploy TrackerPolicy, sensor noise + 20 ms latency).

Starts standing in the clip's first frame, follows [1 s blend -> clip], then holds the last frame 2 s.
Per trial:
  rot    true pelvis pitch rotation over the clip (deg, from the simulator; a back somersault is ~ -360)
  FLIP   = rotated past -300 deg AND upright (>0.95, pelvis > 0.65 m) for the whole last 1 s
  hw     max torque ratio, torque-saturated fraction, max joint speed / no-load speed, peak ground force (x body weight)

Usage: python flip_eval.py TRACKER.onnx CLIP.npz [CLIP ...] [--trials 4] [--soft U] [--terrain H] [--seed-base 0]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim2sim as S  # noqa: E402
from g1_stack import projected_gravity  # noqa: E402
from test_ref_getup import lift_out_of_floor  # noqa: E402
from unified import RefTimeline, TrackerPolicy, load_clip  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("tracker")
ap.add_argument("clips", nargs="+")
ap.add_argument("--trials", type=int, default=4)
ap.add_argument("--soft", type=float, default=None)
ap.add_argument("--terrain", type=float, default=None)
ap.add_argument("--seed-base", type=int, default=0)
ap.add_argument("--exact-start", action="store_true", help="start exactly in the clip's first frame (as in training): no settle, no blend")
ap.add_argument("--nolat", action="store_true", help="no 20 ms action latency")
ap.add_argument("--clean", action="store_true", help="no sensor noise / latency / randomization")
a = ap.parse_args()
S.SOFT, S.TERRAIN = a.soft, a.terrain
S.LATENCY = not a.nolat
tot = ok = 0
for c in a.clips:
  clip = load_clip(c)
  for t in range(a.trials):
    seed = a.seed_base + t
    rng = np.random.default_rng(seed)
    S.TERRAIN_SEED = seed
    sim = S.Sim(rng, randomize=not a.clean)
    if a.exact_start:
      z = np.load(c)
      qp = np.zeros(36)
      qp[:3] = z["root_pos_w"][0]; qp[3:7] = z["root_quat_w"][0]; qp[7:] = z["joint_pos"][0]
      qp[:2] += rng.uniform(-1, 1, 2)
      sim.set_state(qp)
      lift_out_of_floor(sim)
      sim.d.qvel[6:] = z["joint_vel"][0]
      s = sim.state()
      tl = RefTimeline()
      tl.reset_clip(clip)
      tp = TrackerPolicy(a.tracker)
      tp.start(s, tl)
    qp = np.zeros(36)
    qp[3:7] = clip["quat"][0]
    qp[7:] = clip["q"][0] + rng.uniform(-0.02, 0.02, 29)
    qp[:2] = rng.uniform(-1, 1, 2)
    if not a.exact_start:
      sim.set_state(qp)
      lift_out_of_floor(sim)  # same start as clip_track_test: lowest geom just above the floor, then settle
      sim.settle_passive(1.0, kp=20, kd=2, target=qp[7:].copy())
      s = sim.state()
      tl = RefTimeline()
      tl.reset_pose(s.q.astype(float), s.quat.astype(float), "blend")
      tl.append_blend(clip["q"][0], clip["quat"][0], 1.0)
      tl.append_clip(clip)
      tp = TrackerPolicy(a.tracker)
      tp.start(s, tl)
    n = len(tl.q) + 100
    pitch, up_tail, prev = 0.0, [], None
    for k in range(n):
      s = sim.state()
      sim.apply(tp.act(s, tl))
      tl.advance()
      pitch += np.degrees(sim.d.qvel[4]) * 0.02  # free joint: qvel[3:6] is the body-frame angular velocity
      if k >= n - 50:
        up_tail.append(-projected_gravity(s.quat)[2] > 0.95 and sim.pelvis_z > 0.65)
    hw = sim.hw_metrics()
    flip = pitch < -300 and all(up_tail)
    ok += flip
    tot += 1
    print(f"{os.path.basename(c)[:40]:40s} seed {seed}: {'FLIP' if flip else ('fell' if pitch < -300 else 'no-rot')} "
          f"rot {pitch:6.0f}  tq {hw['max_torque_ratio']:.2f} sat {hw['sat_frac']:.3f} qd {hw['max_qd_ratio']:.2f} "
          f"impact {hw['peak_ground_force_bw']:.1f}bw", flush=True)
print(f"FLIPS soft={a.soft} terrain={a.terrain}: {ok}/{tot}")
