"""Deploy-vs-training parity along a whole clip (e.g. a backflip, which goes upside down).

Plays CLIP in the training env (robust task, 1 env, no noise, no delay) with the training-side actor
(the same deploy-path actor eval_tracker.py uses). At every step it also feeds the SAME robot state to the
deploy stack (deploy/unified.py TrackerPolicy + RefTimeline built from the clip npz, aligned at frame 0) and
compares the raw actions. Prints the diff over time together with the reference pelvis pitch, so a mismatch
that only appears when the body is inverted shows up.

Usage (from supermimic/): python ../tools/flip_parity.py RUN_DIR TRACKER.onnx CLIP.npz
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mjlab.tasks  # noqa: F401,E402
import numpy as np  # noqa: E402
import robust_task  # noqa: F401,E402
import torch  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

import supermimic.tasks  # noqa: F401,E402
from supermimic.runners.exporter import _SingleEncoderOnnx  # noqa: E402
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model  # noqa: E402

run_dir, onnx_path, clip_path = sys.argv[1:4]
save_path = sys.argv[4] if len(sys.argv) > 4 else ""
DEPLOY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "deploy")
sys.path.insert(0, DEPLOY)
from g1_stack import RobotState  # noqa: E402
from unified import RefTimeline, TrackerPolicy, load_clip  # noqa: E402

dev = "cuda:0"
cfg = load_env_cfg("SuperMimic-GenCoord-G1-Robust", play=True)
cfg.scene.num_envs = 1
cfg.commands["motion"].motion_file = [clip_path]
cfg.commands["motion"].sampling_mode = "start"
cfg.observations["actor"].enable_corruption = False
cfg.terminations = {k: v for k, v in cfg.terminations.items() if k == "time_out"}
env = ManagerBasedRlEnv(cfg=cfg, device=dev)


class _W:  # minimal wrapper so build_world_model sees the vec-env interface
  def __init__(self, e):
    self.unwrapped = e
    self.num_actions = e.action_manager.total_action_dim
    self.device = e.device

  def __getattr__(self, k):
    return getattr(self.unwrapped, k)


from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
venv = RslRlVecEnvWrapper(env)
rcfg = SuperMimicRunnerCfg(actor_obs="proprio", history_length=10)
wm = build_world_model(rcfg, venv, dev)
actor = build_actor(rcfg, wm, dev)
actor.load_state_dict(torch.load(os.path.join(run_dir, "actor.pt"), map_location=dev))
actor.eval()
tw = wm.representation.proprio_term_widths(wm.num_actions)
pi = _SingleEncoderOnnx(actor, "motion", tw).to(dev).eval()
om = env.observation_manager
goal_terms = om.active_terms["goal"]
gw = [om.group_obs_term_dim["goal"][i][0] for i in range(len(goal_terms))]
keep = torch.cat([torch.full((w,), n != "motion_anchor_pos_b", dtype=torch.bool) for n, w in zip(goal_terms, gw)]).to(dev)
robot = env.scene["robot"]
clip = load_clip(clip_path)
venv.reset()
tl = RefTimeline()
tl.reset_clip(clip)
tp = TrackerPolicy(onnx_path)
H = 10
hist = None


def state():
  return RobotState(quat=robot.data.root_link_quat_w[0].cpu().numpy().astype(np.float64),
                    gyro=robot.data.root_link_ang_vel_b[0].cpu().numpy().astype(np.float64),
                    q=robot.data.joint_pos[0].cpu().numpy().astype(np.float64),
                    qd=robot.data.joint_vel[0].cpu().numpy().astype(np.float64))


tp.start(state(), tl)
rows = []
rec = {"qpos0": env.sim.data.qpos[0].cpu().numpy().copy(), "qvel0": env.sim.data.qvel[0].cpu().numpy().copy(),
       "act": [], "z": [], "qpos": [], "qvel": [], "qpos_pre": [], "qvel_pre": []}
for k in range(len(clip["q"]) - 1):
  o = om.compute_group("actor")
  hist = o[:, None].repeat(1, H, 1) if hist is None else torch.cat([hist[:, 1:], o[:, None]], dim=1)
  parts, i0 = [], 0
  for w in tw:
    parts.append(hist[:, :, i0:i0 + w].reshape(1, -1))
    i0 += w
  g = om.compute_group("goal")[:, keep]
  with torch.no_grad():
    a_train = pi(torch.cat(parts + [g], dim=-1))[0].cpu().numpy()
  tp.act(state(), tl)
  a_dep = tp.last_action.copy()
  tl.advance()
  q = clip["quat"][k]
  pitch = np.degrees(np.arcsin(np.clip(2 * (q[0] * q[2] - q[3] * q[1]), -1, 1)))
  up = 1 - 2 * (q[1] ** 2 + q[2] ** 2)  # body z . world z
  rows.append((k, float(np.abs(a_train - a_dep).max()), pitch, up))
  rec["act"].append(a_train.copy())
  rec["qpos_pre"].append(env.sim.data.qpos[0].cpu().numpy().copy()); rec["qvel_pre"].append(env.sim.data.qvel[0].cpu().numpy().copy())
  venv.step(torch.as_tensor(a_train[None], device=dev))
  rec["qpos"].append(env.sim.data.qpos[0].cpu().numpy().copy()); rec["qvel"].append(env.sim.data.qvel[0].cpu().numpy().copy())
d = np.array(rows)
if save_path:
  np.savez(save_path, qpos0=rec["qpos0"], qvel0=rec["qvel0"], act=np.array(rec["act"]), qpos=np.array(rec["qpos"]), qvel=np.array(rec["qvel"]),
           qpos_pre=np.array(rec["qpos_pre"]), qvel_pre=np.array(rec["qvel_pre"]),
           origin=env.scene.env_origins[0].cpu().numpy())
print(f"steps {len(d)}  max |action diff| {d[:, 1].max():.3e}  median {np.median(d[:, 1]):.2e}")
for k, diff, p, up in d[:: max(1, len(d) // 25)]:
  print(f"  frame {int(k):4d}  diff {diff:.3e}  ref body-up {up:+.2f}")
bad = d[d[:, 1] > 1e-3]
if len(bad):
  print(f"first frame with diff > 1e-3: {int(bad[0, 0])} (ref body-up {bad[0, 3]:+.2f}); frames over: {len(bad)}")
