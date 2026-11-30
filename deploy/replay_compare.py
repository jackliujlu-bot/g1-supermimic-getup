"""Open-loop physics replay: start sim2sim (CPU MuJoCo) from the training env's recorded initial state and apply
the recorded actions (as PD targets, same gains / DC motor model, no latency, no noise). Compare pelvis height
and accumulated pitch with the training env's own trajectory.
usage: python replay_compare.py REC.npz [--nomotor]"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim2sim as S
from g1_stack import DEFAULT_Q, ACTION_SCALE
r = np.load(sys.argv[1])
S.LATENCY = False
sim = S.Sim(np.random.default_rng(0), randomize=False)
q0 = r["qpos0"].copy(); q0[:3] -= r["origin"]
sim.d.qpos[:] = q0; sim.d.qvel[:] = r["qvel0"]
S.mujoco.mj_forward(sim.m, sim.d)
ref = r["qpos"].copy(); ref[:, :3] -= r["origin"]
p_cpu = p_tr = 0.0
print(" step   z_train  z_cpu   pitch_train  pitch_cpu")
for k, a in enumerate(r["act"]):
  sim.apply(DEFAULT_Q + ACTION_SCALE * a)
  qt = ref[k]
  if k % 15 == 0:
    def pitch(q):
      w, x, y, z = q[3:7]
      return np.degrees(np.arctan2(2 * (w * y - z * x), 1 - 2 * (y * y + x * x)))
    print(f"{k:5d}  {qt[2]:6.3f}  {sim.d.qpos[2]:6.3f}   {pitch(qt):8.1f}   {pitch(sim.d.qpos):8.1f}")
