"""One-step physics comparison: for every recorded training-env step, put sim2sim (CPU MuJoCo) in the exact
pre-step state, apply the same action for one 20 ms policy step (no latency / noise, same PD + DC motor), and
compare the resulting root linear / angular velocity with the training env's. Errors per phase show where the
two simulators disagree (stance, push-off, flight, landing). No drift accumulates.
usage: python step_compare.py REC.npz"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim2sim as S
from g1_stack import DEFAULT_Q, ACTION_SCALE
r = np.load(sys.argv[1])
S.LATENCY = False
sim = S.Sim(np.random.default_rng(0), randomize=False)
o = r["origin"]
rows = []
for k in range(len(r["act"])):
  qp = r["qpos_pre"][k].copy(); qp[:3] -= o
  sim.d.qpos[:] = qp; sim.d.qvel[:] = r["qvel_pre"][k]; sim.pending = None
  S.mujoco.mj_forward(sim.m, sim.d)
  ncon = sim.d.ncon
  sim.apply(DEFAULT_Q + ACTION_SCALE * r["act"][k])
  dv = sim.d.qvel[:6] - r["qvel"][k][:6]
  dj = np.abs(sim.d.qvel[6:] - r["qvel"][k][6:]).max()
  rows.append((k, r["qpos_pre"][k][2] - o[2], ncon, np.linalg.norm(dv[:3]), np.linalg.norm(dv[3:6]), dj,
               np.linalg.norm(r["qvel"][k][:3] - r["qvel_pre"][k][:3])))
d = np.array(rows)
print(" step  pelvis_z ncon |dv_lin| |dv_ang| max|dqd_joint|  (train |dv_lin| this step)")
for row in d[::12]:
  print(f"{int(row[0]):5d}  {row[1]:6.3f}  {int(row[2]):3d}  {row[3]:7.3f}  {row[4]:7.3f}  {row[5]:8.3f}   ({row[6]:.3f})")
air = d[:, 2] == 0
print(f"mean |dv_lin| stance {d[~air, 3].mean():.3f}  flight {d[air, 3].mean() if air.any() else float('nan'):.3f} m/s;"
      f"  mean |dv_ang| stance {d[~air, 4].mean():.3f}  flight {d[air, 4].mean() if air.any() else float('nan'):.3f} rad/s")
