"""Grid video of the deployed backflip on several floors: v10 stands -> flip policy plays the transition clip
-> back to v10 standing. Real time, 25 fps, side view.
usage: MUJOCO_GL=egl python render_flip.py OUT.mp4 V10.onnx FLIP.onnx CLIPX.npz --cells LABEL:FLOOR:SEED ..."""
import argparse, os, sys
import mujoco, numpy as np, imageio
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim2sim as S
from test_ref_getup import lift_out_of_floor
from unified import RefTimeline, TrackerPolicy, load_clip

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("v10"); ap.add_argument("flip"); ap.add_argument("clip")
ap.add_argument("--cells", nargs="+", required=True)
ap.add_argument("--cols", type=int, default=2)
a = ap.parse_args()
FL = {"hard": (None, None), "soft": (1.0, None), "rough": (None, 0.015), "roughsoft": (0.6, 0.015)}
H, W = 400, 480
font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 22)
HERE = os.path.dirname(os.path.abspath(__file__))
st = load_clip(os.path.join(HERE, "motions", "lafan_prone.npz"))
clip = load_clip(a.clip)
cells = []
for cdesc in a.cells:
  label, floor, seed = cdesc.split(":"); seed = int(seed)
  S.SOFT, S.TERRAIN = FL[floor]; S.TERRAIN_SEED = seed
  sim = S.Sim(np.random.default_rng(seed))
  qp = np.zeros(36); qp[2] = 0.8; qp[3:7] = st["quat"][-1]; qp[7:] = st["q"][-1]
  sim.set_state(qp); lift_out_of_floor(sim)
  tl = RefTimeline(); tl.reset_pose(st["q"][-1].astype(float), st["quat"][-1].astype(float), "stand")
  v10 = TrackerPolicy(a.v10); v10.start(sim.state(), tl)
  fr, stage = [], []
  for k in range(75):
    sim.apply(v10.act(sim.state(), tl)); tl.advance(); fr.append(sim.d.qpos.copy()); stage.append("站立")
  tl.truncate(); tl.append_clip(clip, label="flip")
  fp = TrackerPolicy(a.flip); fp.start(sim.state(), tl, last_action=v10.last_action)
  while not tl.at_end:
    sim.apply(fp.act(sim.state(), tl)); tl.advance(); fr.append(sim.d.qpos.copy()); stage.append("后空翻（按 5）")
  v10.start(sim.state(), tl, last_action=fp.last_action)
  for k in range(100):
    sim.apply(v10.act(sim.state(), tl)); tl.advance(); fr.append(sim.d.qpos.copy()); stage.append("站立")
  fr, stage = fr[::2], stage[::2]
  m, _, _ = S.build_model(); d = mujoco.MjData(m); r = mujoco.Renderer(m, H, W)
  cam = mujoco.MjvCamera(); cam.distance, cam.elevation, cam.azimuth = 3.6, -8, 90
  imgs = []
  for i, q in enumerate(fr):
    d.qpos[:] = q; mujoco.mj_forward(m, d)
    cam.lookat[:] = [q[0], q[1], 0.7]; r.update_scene(d, cam)
    im = Image.fromarray(r.render()); dr = ImageDraw.Draw(im)
    dr.text((8, 6), label, fill=(255, 255, 0), font=font)
    dr.text((8, H - 32), f"{stage[i]}  {i / 25:4.1f} s", fill=(255, 255, 255), font=font)
    imgs.append(np.array(im))
  cells.append(imgs); print(label, len(imgs), flush=True)
n = max(len(c) for c in cells); blank = np.zeros_like(cells[0][0])
with imageio.get_writer(a.out, fps=25, quality=7) as w:
  for k in range(n):
    tiles = [c[min(k, len(c) - 1)] for c in cells] + [blank] * (-len(cells) % a.cols)
    w.append_data(np.concatenate([np.concatenate(tiles[j:j + a.cols], 1) for j in range(0, len(tiles), a.cols)], 0))
