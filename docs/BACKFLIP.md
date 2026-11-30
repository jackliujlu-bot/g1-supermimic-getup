# 后空翻：从数据到部署的完整复现（2026-11-26）

在 v10（起身 + 跳舞）之上，给 G1 加一个**后空翻专项策略**：
站稳时按 `5` → 后空翻 → 自动回到站姿。四种地面都要能翻。

* **结果：** 仿真（CPU MuJoCo，sim2sim，与部署相同的流程）中，选定动作 `flip_360_002__A304` 在四种地面上各跑 20 次（留出随机种子），**共 80/80 成功**。
* **真机：** 还没有测过。上真机前请务必读完第 7 节。

演示视频：[results/videos/backflip_v1.mp4](../results/videos/backflip_v1.mp4)。四个画面分别是硬地、软垫、不平地砖、不平+软，流程为 v10 站立 → 后空翻策略 → v10 站立。

---

## 0. 关键决定（先看这里）

| 问题 | 选择 | 原因 |
|---|---|---|
| 在 v10 上续训，还是单独训一个策略？ | **单独策略，从 v10 热启动** | <ul><li>v10 已在真机上验证过起身和跳舞，不想冒任何回退的风险。</li><li>部署时只在按下 `5` 时切到后空翻策略，翻完马上切回 v10。</li><li>行业里常见的做法也是"专项技能 + 主策略切换"。</li></ul> |
| 训练数据 | BONES-SEED 的 `flip_360_*`：11 段原始动作 + 11 段镜像，共 22 段 | 去掉了 `hero_landing`（单膝跪地落地）这类动作 |
| 人类动作超过电机能力怎么办？ | 对关节轨迹做**最小程度的高斯平滑**，把峰值关节速度压到空载转速的 0.9 倍以内 | <ul><li>根节点轨迹（翻转本身）不动。</li><li>人收膝的速度比 G1 膝关节电机快 10–30%。</li></ul> |
| 训练时怎么起跳？ | 每段动作前后**拼上部署时真实播放的过渡段**：站姿 1 s → 余弦过渡 1.5 s → 后空翻 → 过渡 1.5 s → 站姿 2 s | 没有这一步，仿真成功率只有约 15%（见第 5 节坑 3） |
| 选哪个 checkpoint？ | `flip3` 的第 1632 轮（`log1632`） | 越往后训练，软垫上的成绩越差（见第 4 节） |
| 选哪个动作？ | `flip_360_002__A304` | 四种地面全部 20/20，落地力和关节速度都最小 |

---

## 1. 数据准备

以下命令都在训练服务器的工作区 `W=/path/to/workspace` 下执行，`PY=supermimic/.venv/bin/python`。
前提：已经按 [TRAINING.md](TRAINING.md) 第 1 步生成了 `data/bones50/`（所有 BONES 片段转成的 50 Hz npz，以及 `stats.csv`）。

### 1.1 为什么原来的数据里没有后空翻

`filter_bones.py` 会过滤掉"关节速度 > 35 rad/s"或"脚离地太久"的片段，后空翻全部被删掉了。
`flip_audit.py` 用 G1 每个电机的空载转速逐段检查，结果 22 段后空翻里只有 2 段在电机能力以内：

```bash
$PY tools/flip_audit.py data/bones50/stats.csv data/bones50/clips deploy/g1_joint_params.json data/flips_keep.csv
# 每段输出：时长、腾空时间、骨盆累计俯仰角（-360° = 一个后空翻）、峰值关节速度 / 空载转速、最差的关节、穿地深度
```

### 1.2 把动作压到电机能力以内

```bash
$PY tools/flip_prepare.py data/bones50/stats.csv data/bones50/clips deploy/g1_joint_params.json data/flips_smooth --frac 0.9
#  -> data/flips_smooth/clips/<日期>/flip_360_*.npz（含 _M 镜像），data/flips_smooth/keep.csv（22 段）
```

每段动作用能满足"峰值关节速度 ≤ 0.9 × 空载转速"的**最小** σ 做高斯平滑：

* σ 在 0.75–2 帧之间，最大姿态变化 5–28°；
* 根节点的位置和朝向完全不动；
* 名字里带 `hero_landing` 的片段跳过。

### 1.3 修正穿地并打包，再拆回单段（评测用）

```bash
$PY -I tools/fix_and_pack.py --clips data/flips_smooth/clips --list data/flips_smooth/keep.csv --out data/pack_flips --workers 8
```

再把 `pack_flips` 拆回单段，得到 `data/flips_final/*.npz`，供评测使用。原始命令如下（逐段切出 `motion_ends` 区间）：

```python
import json, numpy as np, os
d = "data/pack_flips"; o = "data/flips_final"; os.makedirs(o, exist_ok=True)
e = np.load(d + "/motion_ends.npy"); n = json.load(open(d + "/motion_names.json")); jn = json.load(open(d + "/joint_names.json"))
F = ("joint_pos", "joint_vel", "root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w")
A = {f: np.load(f"{d}/{f}.npy") for f in F}
for i, name in enumerate(n):
  s = 0 if i == 0 else e[i - 1]; t = e[i]
  np.savez(f"{o}/{name}.npz", fps=np.array(50.0), joint_names=np.array(jn), **{f: A[f][s:t] for f in F})
```

### 1.4 站立片段（防止忘掉怎么站）

取 `lafan_prone.npz` 的最后一帧，做成 4 s 的静止站立片段：

```python
import numpy as np
z = dict(np.load("deploy/motions/lafan_prone.npz")); n = 200
for k in ("root_pos_w", "root_quat_w", "joint_pos"): z[k] = np.repeat(z[k][-1:], n, 0)
for k in ("root_lin_vel_w", "root_ang_vel_w", "joint_vel"): z[k] = np.zeros_like(np.repeat(z[k][-1:], n, 0))
np.savez("data/stand_lafan_prone_4s.npz", **z)
```

### 1.5 加上部署时的过渡段（最终用的数据）

```bash
$PY tools/flip_transitions.py data/flips_final deploy/motions/lafan_prone.npz data/flipx      # 默认 --blend 1.5 --hold-in 1.0 --hold-out 2.0
$PY -I tools/fix_and_pack.py --clips data/flipx/clips --list data/flipx/keep.csv --out data/pack_flipx --workers 8
$PY -I tools/pack_finetune.py --base data/pack_flipx --out data/pack_flipxft --clip data/stand_lafan_prone_4s.npz:10
#  pack_flipxft = 22 段过渡后空翻 + 10 份站立片段，共 32 段 / 313 s
```

`data/flipx_final/*_x.npz` 是 `pack_flipx` 拆回的单段，拆法同 1.3：

* 部署时播放的就是其中的 `flip_360_002__A304_x.npz`（14.3 s）；
* 发布时改名为 `backflip_002_A304_x.npz`。

---

## 2. 训练

都用 `tools/train_v3b.sh`，它和 `train_v3.sh` 相同，只多了两个环境变量：`PACK`（用哪个动作包）和 `NENVS`（并行环境数）。

* **任务：** `SuperMimic-GenCoord-G1-Robust`。
* **随机化：** 四种地面随机、0–20 ms 控制延迟（`G1R_DELAY=4`）、站立防抖（`G1R_STILL=-0.05`）、DC 电机模型。
* **规模：** 2048 个环境；显存是和别人共用的，所以没有开到 4096。
* **轮数：** `MAX_ITERS=30000` 次 PPO 迭代 = 日志里的 3000 轮，单卡约 1.5 h。

```bash
S=$PWD/snapshots/v10/final      # v10 最终权重（actor.pt / world_model.pt / critic.pt）

# flip1：只用后空翻（不带过渡段）+ 站立片段，从 v10 热启动
$PY -I tools/pack_finetune.py --base data/pack_flips --out data/pack_flipft --clip data/stand_lafan_prone_4s.npz:20   # 42 段
PACK=pack_flipft NENVS=2048 G1R_DELAY=4 G1R_STILL=-0.05 \
  bash tools/train_v3b.sh flip1 2 30000 --init $S --init-critic $S/critic.pt

# flip2_flat：对照实验，只用平整硬地（排查"是不是地形太难"）——结果否定了这个猜测，第 1489 轮时停掉
PACK=pack_flipft NENVS=2048 G1R_TERRAIN=0 G1R_HARD_PROB=1.0 G1R_DELAY=4 G1R_STILL=-0.05 \
  bash tools/train_v3b.sh flip2_flat 3 30000 --init $S --init-critic $S/critic.pt

# flip3（最终版）：数据换成带过渡段的 pack_flipxft，从 flip1 的第 2313 轮接着训
F1=$PWD/snapshots/flip1/1126_1943_log2313
PACK=pack_flipxft NENVS=2048 G1R_DELAY=4 G1R_STILL=-0.05 \
  bash tools/train_v3b.sh flip3 3 30000 --init $F1 --init-critic $F1/critic.pt
```

训练曲线见 [results/training_curves/flip_curves.png](../results/training_curves/flip_curves.png)，逐轮数据在 `flip1.csv`、`flip2_flat.csv`、`flip3.csv`（由 `tools/parse_train_log.py` 生成，用 `tools/plot_flip_curves.py` 画图）。

![flip curves](../results/training_curves/flip_curves.png)

**注意：** 训练曲线看起来都很好（摔倒几乎为 0），但这**不代表部署能成功**。flip1 曲线早就收敛了，部署式评测却只有约 15%。真正能说明问题的只有第 3 节的评测。

### 导出 ONNX

```bash
CUDA_VISIBLE_DEVICES=0 $PY tools/export_tracker.py snapshots/flip3/1126_2049_log1632 data/lafan_getups/lafan_prone.npz flip.onnx
```

* 导出**必须用 GPU**：`CUDA_VISIBLE_DEVICES=""` 时会报错。
* 第二个参数只用来确定输入形状。参考动作在运行时作为输入，所以导出的 ONNX 能播放任意片段。

---

## 3. 评测（全部在 CPU MuJoCo 上，与部署完全同一套代码）

`deploy/sim2sim.py` 的仿真设置：

* 20 ms 动作延迟；
* 传感器噪声；
* PD 增益 ±10%、摩擦随机；
* DC 电机的转矩-转速曲线；
* 每个试次的地形都重新生成。

四种地面：硬地 `""`、软垫 `--soft 1.0`、不平地砖 `--terrain 0.015`、不平+软 `--terrain 0.015 --soft 0.6`。
留出随机种子从 `5000`（或 `7000`）开始，训练时从未用过。

### 3.1 部署式评测（最终标准）——`flip_deploy_eval.py`

```bash
bash tools/flip_deploy_eval.sh FLIP.onnx OUT_DIR 3            # 11 段过渡动作 × 3 次 × 4 种地面
# 单段：python deploy/flip_deploy_eval.py V10.onnx FLIP.onnx data/flipx_final/flip_360_002__A304_x.npz --trials 4 --seed-base 7000 --soft 1.0
```

测试流程：

1. v10 站立 2 s；
2. 切换到后空翻策略，播放过渡片段（和 `unified.py` 的 `request_flip` 一样：截断时间线后接上后空翻片段）；
3. 切回 v10，站立 2 s。

**成功的判定：**

* 骨盆累计俯仰角 < −300°；
* 最后 1 s 内一直直立：躯干竖直度 > 0.95，并且骨盆高度 > 0.65 m。

每次试验还会输出以下硬件指标：

| 指标 | 含义 |
|---|---|
| `land40ms` | 落地峰值地面力，按 40 ms 平均，单位是体重倍数 |
| `qd_max` | 最大关节速度 / 空载转速 |
| `overspeed_steps` | 超过空载转速的步数比例 |
| `sat` | 力矩饱和比例 |

### 3.2 其他评测（排查用）

| 脚本 | 作用 |
|---|---|
| `tools/flip_eval.sh` + `deploy/flip_eval.py` | 第一版评测：被动蹲姿 → 1 s 过渡 → 后空翻（**不是**部署流程，后来发现它是成功率低的主要原因）。`--exact-start` 从片段第一帧精确起步（同训练）；`--nolat`、`--clean` 关闭延迟或噪声 |
| `tools/flip_eval_mjlab.py` | mjlab（GPU）里批量评测，成功额外要求转满一圈 |
| `tools/flip_parity.py` | 训练环境和部署代码喂**同一个状态**，逐步比较两边的动作输出（找到了"参考动作晚一帧"的 bug） |
| `deploy/replay_compare.py` | 把训练环境录下的动作开环回放到 CPU MuJoCo |
| `deploy/step_compare.py` | 逐步对比两个仿真器的单步物理结果 |
| `tools/eval_snapshot_at.sh` / `tools/deploy_eval_at.sh` | 等训练跑到某一轮，自动导出并评测 |

### 3.3 结果

原始输出都在 [results/eval_flip](../results/eval_flip)，每个目录的 `summary.txt` 是汇总。

**部署式评测**（11 段动作 × 3 次，留出种子 5000+，每格满分 33）：

| checkpoint | 硬地 | 软垫 | 不平 | 不平+软 |
|---|---|---|---|---|
| flip1 最终版 | 31 | 31 | 27 | 20 |
| flip3 @ log817 | 33 | 30 | 33 | 30 |
| **flip3 @ log1632（发布）** | **33** | **33** | **33** | **32** |
| flip3 @ log2422 | 33 | 25 | 32 | 27 |
| flip3 最终版（log3000） | 33 | 32 | 32 | 27 |

**第一版评测**（被动起步，非部署流程，11 段 × 2 次，满分 22）：

* 这种起步方式下，v10、flip1、flip2_flat 在任何地面都只有 0–8/22。
* 用 `--exact-start` 精确起步时，flip1 能拿到 22/22/21/22。
* 由此判断问题出在**起跳前的过渡段**，而不是后空翻本身。

**选动作**（flip3 @ log1632，每格 20 次，留出种子 7000+）：

| 动作 | 硬地 | 软垫 | 不平 | 不平+软 | 硬地落地力（中位 / 最大） | 软垫落地力（中位 / 最大） | qd_max |
|---|---|---|---|---|---|---|---|
| **002__A304（选定）** | 20 | 20 | 20 | 20 | 8.8 / 9.3 bw | 4.9 / 5.5 bw | ≤ 1.27 |
| 008__A416 | 20 | 20 | 20 | 20 | 9.3 / 10.1 bw | 4.9 / 5.9 bw | ≤ 1.58 |
| 004__A304 | 20 | 20 | 20 | 16 | 8.6 / 9.4 bw | 4.4 / 5.2 bw | ≤ 1.27 |
| 011__A416 | — | — | — | 19 | | | ≤ 1.54 |
| 009__A416 | — | — | — | 18 | | | ≤ 1.36 |
| 004__A415 | — | — | — | 14 | | | ≤ 1.44 |

* 力矩饱和：硬地、软垫、不平地约 1%，不平+软约 2.5%。
* **不平地面上的 `land40ms` 读数不可信**（几百倍体重）：CPU MuJoCo 的高度场接触会产生尖峰，所以表里没列。

### 3.4 起身和跳舞没有回退

* 后空翻是独立的 ONNX，v10 的权重没有改动。
* 部署代码改了参考时间线（见第 5 节坑 2），所以起身和跳舞的验收重新完整跑了一遍：

| | 硬地 | 软垫 | 不平 | 不平+软 |
|---|---|---|---|---|
| 起身（修复前 → 修复后） | 30 → 30 | 30 → 30 | 27 → 28 | 29 → 29 |
| 跳舞 + 推倒 | 18/18 | 18/18 | 18/18 | — |

---

## 4. 版本经过

| 版本 | 做了什么 | 结论 |
|---|---|---|
| v10 直接跟踪后空翻 | 不训练，直接评测 | 0/88：完全不会翻 |
| flip1 | 从 v10 热启动，只用后空翻 + 站立数据 | 训练曲线很好，但评测只有约 15%；精确起步时 100% |
| flip2_flat | 对照实验：只用平地 | 和 flip1 一样差，说明不是地形的问题，第 1489 轮停掉 |
| 修复部署端"参考晚一帧" | `RefTimeline.window` 从 t 改成 t+1 | 对后空翻帮助不大，但这是真 bug，修复后起身也略有提升 |
| **flip3** | 数据换成带部署过渡段的版本，从 flip1@2313 继续训 | 第 817 轮已经达到 33/30/33/30；第 1632 轮最好；继续训练后软垫成绩变差 |

---

## 5. 踩坑记录（后空翻部分）

### 坑 1：过滤规则把所有后空翻都删掉了
* **现象：** 训练数据里一段后空翻都没有。
* **原因：** `filter_bones.py` 按"关节 > 35 rad/s"等规则过滤，后空翻全部不合格。
* **解决：** 单独用电机空载转速审核（`flip_audit.py`），再做最小平滑（`flip_prepare.py`）。

### 坑 2：部署端参考动作晚了一帧（一直都存在的 bug）
* **现象：** `flip_parity.py` 发现，训练环境和部署代码面对同一个状态时，输出的动作不同。差异在身体倒立、动作快的阶段最大。
* **原因：** mjlab 的动作指令在观测之前已经前进了一帧，所以策略在第 t 步看到的参考是第 t+1、t+1+STRIDE…… 帧；而 `unified.py` 的 `RefTimeline.window` 用的是第 t 帧。
* **影响：** 跳舞和起身动作慢，基本看不出来；后空翻这种快动作会受影响。
* **解决：** `idx = t + 1 + STRIDE * arange(NGOAL)`。修复后起身、跳舞重新验收，结果不变或略好。

### 坑 3：仿真成功率只有约 15%，真正原因是起跳前的那一段
依次排除了下面这些可能（每项都做了开关对照）：

* 积分器和求解器设置（`S2S_MATCH_TRAIN=1`）；
* 模型参数、PD 增益、脚的碰撞体；
* 动作延迟（`--nolat`）、传感器噪声（`--clean`）、电机模型；
* 两个仿真器的单步物理差异（`step_compare.py`）。

最后发现：

* 从片段第一帧**精确起步**（和训练一样）时，成功率是 100%；
* 第一版评测是从被动蹲姿 + 1 s 过渡开始的，策略从来没练过这种起步。

**解决：** 训练数据直接用部署时真实播放的过渡片段（`flip_transitions.py`），评测也改成和部署完全一样的流程（`flip_deploy_eval.py`）。

**经验：** 训练和评测要从同一个起始状态出发，过渡段本身也是技能的一部分。

### 坑 4：训练越久，软垫上越差
* **现象：** flip3 第 1632 轮之后，软垫成绩从 33/33 降到 25–32/33。
* **解决：** 每约 100 轮存一个快照，用部署式评测挑最好的那个，不要默认用最终版。

### 坑 5：落地冲击的测量方法
* **现象：** 一开始用单个物理步（5 ms）的峰值力，CPU MuJoCo 的接触会出现上千倍体重的尖峰。
* **解决：** 改成每 20 ms 控制步的平均地面力，再做 40 ms 滑动平均。
* **局限：** 高度场地形上仍然有尖峰，只有平地（硬地、软垫）上的读数可用。

### 坑 6：角速度算错导致"没转满"
* **现象：** 统计转了多少度时，被判定成没转满。
* **原因：** MuJoCo 自由关节的 `qvel[3:6]` 本来就是**机体坐标系**下的角速度，又转了一次坐标系。
* **解决：** 直接累加 `qvel[4]`（俯仰角速度）。

### 坑 7：第一版评测把机器人放在固定高度 z = 0.8
* **现象：** 起步时脚陷进地面，或者机器人从空中掉下来。
* **解决：** 改用 `lift_out_of_floor`：让最低的碰撞体刚好贴着地面。

---

## 6. 部署

* **代码：** `deploy/unified.py`、`run_g1.py`、`keypad.py`、`start_show.sh`、`show.sh`。

### 6.1 状态机里的后空翻
`UnifiedSupervisor.request_flip(s)` 只在**空闲并且已站稳 ≥ 1 s** 时才会执行：

1. 截断参考时间线，接上后空翻过渡片段，标签记为 `"flip"`；
2. 启动后空翻策略。它接过 v10 的 `last_action`，所以切换时动作是连续的；
3. 片段播完（此时已回到站姿），切回 v10，标签恢复为 `"stand"`。

另外：

* 后空翻过程中**不做"偏离参考太大"的检查**：倒立时偏差本来就大，会误触发。
* 摔倒检测仍然有效。摔倒后进入阻尼，再按 `4` 起身。

### 6.2 启动
`run_g1.py --unified ... --keypad --flip policies/flip.onnx motions/backflip_002_A304_x.npz`

`start_show.sh` 会自动检测：`policies/flip.onnx` 和 `motions/backflip_002_A304_x.npz` 都存在时，才加上 `--flip`。

### 6.3 按键（`keypad.py`）
| 键 | 动作 | 什么时候有效 |
|---|---|---|
| 1 / 2 / 3 | 跳舞 1 / 2 / 3 | 站稳、空闲时 |
| 4 | 起身 | 阻尼或倒地时 |
| **5** | **后空翻** | 站稳 ≥ 1 s、空闲时；后空翻过程中按任何键都不起作用 |
| 空格 / x | 阻尼（急停） | 任何时候 |

遥控器**没有**映射后空翻，避免误触。

### 6.4 先在仿真里跑一遍
```bash
cd deploy
python run_g1.py --backend sim --sim-start supine \
  --unified policies/tracker.onnx policies/settle_prone.onnx motions/lafan_prone.npz policies/settle_supine.onnx motions/lafan_supine.npz \
  --dance <舞蹈1>.npz <舞蹈2>.npz <舞蹈3>.npz --getup-timeout 45 --keypad \
  --flip policies/flip.onnx motions/backflip_002_A304_x.npz \
  --script "0.5:4,16:5,24:5,40:1" --duration 60 --diag
# 0.5 s 起身 → 16 s 后空翻 → 24 s 再翻一次 → 40 s 跳舞 1
```

渲染视频：

```bash
MUJOCO_GL=egl python render_flip.py out.mp4 V10.onnx FLIP.onnx CLIPX.npz --cells "硬地:hard:7101" "软垫:soft:7102" "不平地砖:rough:7103" "不平+软:roughsoft:7104"
```

---

## 7. 上真机前必须知道的风险

仿真毕竟不是真机。下面这些数字都来自仿真：

* **落地力：** 硬地约 9 倍体重（约 3100 N），软垫约 5.5 倍。
  * 体操运动员落地一般是 4–10 倍体重，9 倍已经接近人的上限。
  * 人有肌腱缓冲，机器人的冲击直接打在减速器和连杆上。
* **关节速度：** 最高约为空载转速的 1.0–1.3 倍，基本发生在落地被地面反冲的那一下。
* **力矩饱和：** 1–2.5% 的时间。
* **MuJoCo 接触比真实地面"硬"：** 峰值可能偏高，但不能保证真机会更低。

建议：

1. 第一次只在**软垫**上做，挂好保护绳，人站远，遥控器拿在手上随时急停。
2. 每翻一次都检查电机温度和有没有异响；翻完看日志里的关节速度和电流。
3. 如果想在硬地上翻，先训练一个"软着陆"版本：
   * 加落地力惩罚，例如超过约 4 倍体重就扣分；
   * 奖励落地时膝盖多弯、缓冲时间更长；
   * 目标：硬地 ≤ 5 倍体重，成功率不降。

---

## 8. 权重和数据在哪

部署用的 `flip.onnx` 已公开在 [deploy/policies](../deploy/policies)。按键 5 播放的 `backflip_002_A304_x.npz` 也已公开在 [deploy/motions](../deploy/motions)。其余后空翻数据和训练快照不在公开仓库（BONES-SEED 许可），在私有仓库 `g1-supermimic-getup-data` 的 release `flip-v1` 里：

| 文件 | 内容 |
|---|---|
| `flip_v1_release.tar` | `flip.onnx`、`checkpoint/`（flip3 @ log1632 的 actor / world_model / critic）、`backflip_002_A304_x.npz`、`backflip_v1.mp4`、`SHA256SUMS` |
| `flip_data.tar.xz` | `flips_keep.csv`、`flips_smooth/`、`flips_final/`、`flipx/`、`flipx_final/`、`pack_flips/`、`pack_flipft/`、`pack_flipx/`、`pack_flipxft/`、`stand_lafan_prone_4s.npz`、`eval_flips.txt` |
| `flip_ckpts.tar.part00..03` | flip1 / flip2_flat / flip3 的所有快照，约 6 GB，用来复现"选 checkpoint"那一步；解压方法：`cat flip_ckpts.tar.part* \| tar xf -` |
| `flip_logs.tar.xz` | 三次训练的完整文本日志 |
| `SHA256SUMS_flip` | 以上文件的校验和 |

下载方法：`gh release download flip-v1 -R <owner>/g1-supermimic-getup-data`。

没有权限的话，按第 1、2 节可以从 BONES-SEED 原始数据完整复现。
