"""Plot the backflip specialist runs (flip1, flip2_flat, flip3) from parse_train_log.py CSVs.

Usage: python plot_flip_curves.py CSV_DIR OUT.png
x axis = log rounds (1 round = 10 PPO iterations). flip3 starts from flip1 @ log2313, so it is drawn on its own
x axis (not chained). The dashed line marks the released snapshot flip3 @ log1632.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

d, out = sys.argv[1:3]
runs = {"flip1 (from v10, flips only)": "flip1.csv", "flip2_flat (from v10, flat floor)": "flip2_flat.csv",
        "flip3 (from flip1@2313, +transitions)": "flip3.csv"}
keys = [("Mean reward", "mean reward"), ("Metrics/motion/error_joint_pos", "joint pos error (rad)"),
        ("Metrics/motion/error_anchor_rot", "pelvis orientation error (rad)"),
        ("Episode_Termination/anchor_ori", "falls per episode (anchor_ori term.)"),
        ("Mean episode length", "mean episode length (steps)")]
fig, ax = plt.subplots(len(keys), 1, figsize=(9, 2.4 * len(keys)), sharex=True)
for label, f in runs.items():
  df = pd.read_csv(os.path.join(d, f))
  sm = df.rolling(25, min_periods=1).mean()
  for a, (k, t) in zip(ax, keys):
    if k in df:
      a.plot(df["iter"] / 10 if df["iter"].max() > 5000 else df.index, sm[k], label=label, lw=1.2)
      a.set_ylabel(t, fontsize=8)
for a in ax:
  a.axvline(1632, ls="--", c="k", lw=0.8)
  a.grid(alpha=0.3)
ax[0].legend(fontsize=8)
ax[-1].set_xlabel("log round (1 round = 10 PPO iterations); dashed = released flip3 @ 1632")
fig.tight_layout()
fig.savefig(out, dpi=110)
print("wrote", out)
