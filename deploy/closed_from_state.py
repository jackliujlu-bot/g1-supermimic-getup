"""Closed-loop in sim2sim from the training env's exact initial state (no settle, no blend): does the flip work
when started exactly like in training? usage: python closed_from_state.py REC.npz TRACKER.onnx CLIP.npz [--noise]"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim2sim as S
from unified import RefTimeline, TrackerPolicy, load_clip
r = np.load(sys.argv[1]); noise = "--noise" in sys.argv
S.LATENCY = noise
for seed in range(3):
  sim = S.Sim(np.random.default_rng(seed), randomize=noise)
  q0 = r["qpos0"].copy(); q0[:3] -= r["origin"]
  sim.d.qpos[:] = q0; sim.d.qvel[:] = r["qvel0"]; S.mujoco.mj_forward(sim.m, sim.d)
  clip = load_clip(sys.argv[3]); tl = RefTimeline(); tl.reset_clip(clip)
  tp = TrackerPolicy(sys.argv[2]); tp.start(sim.state(), tl)
  pitch, zmax = 0.0, 0.0
  for k in range(len(clip["q"]) + 50):
    sim.apply(tp.act(sim.state(), tl)); tl.advance()
    pitch += np.degrees(sim.d.qvel[4]) * 0.02; zmax = max(zmax, sim.d.qpos[2])
  print(f"seed {seed} noise={noise}: rotation {pitch:6.0f} deg  max pelvis z {zmax:.2f}  final z {sim.d.qpos[2]:.2f}")
