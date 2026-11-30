# 部署权重（ONNX）

真机演示模式（`start_show.sh`，按键 1–5）用的就是这 4 个文件，和 2026-11-26 真机 4/4 起身那次完全相同。

| 文件 | 大小 | 作用 | 来源 |
|---|---|---|---|
| `tracker.onnx` | 35 MB | **v10** SuperMimic 全身追踪器：起身、站立、跳舞都用它 | v10 最终快照（见 [docs/TRAINING.md](../../docs/TRAINING.md)） |
| `settle_prone.onnx` | 1.6 MB | 归位策略：任意倒地姿势 → 俯卧起身动作的第一帧 | v10 release |
| `settle_supine.onnx` | 1.6 MB | 归位策略：任意倒地姿势 → 仰卧起身动作的第一帧 | v10 release |
| `flip.onnx` | 35 MB | 后空翻专项策略（flip3 第 1632 轮），按键 5 | 见 [docs/BACKFLIP.md](../../docs/BACKFLIP.md) |

校验：`sha256sum -c SHA256SUMS`

## 用法

放到机器人目录的 `policies/` 下，命令见 [deploy/README.md](../README.md) 的「演示模式」：

```bash
python3 run_g1.py --backend real --iface eth0 \
  --unified policies/tracker.onnx policies/settle_prone.onnx motions/lafan_prone.npz \
            policies/settle_supine.onnx motions/lafan_supine.npz \
  --dance motions/<舞蹈1>.npz motions/<舞蹈2>.npz motions/<舞蹈3>.npz \
  --keypad --flip policies/flip.onnx motions/backflip_002_A304_x.npz
```

先在仿真里跑：把 `--backend real --iface eth0` 换成 `--backend sim`，或用 `sim2sim.py` / `flip_deploy_eval.py`。

**注意：** 追踪器的输入里有参考动作，所以还需要 `motions/*.npz`（起身、舞蹈、后空翻片段）。
这些文件在 [../motions](../motions) 里（从 LAFAN1 和 BONES-SEED 转换，按原许可使用）；
格式和生成方法见 [docs/DATA.md](../../docs/DATA.md)，也可以用自己的动作按同样格式生成。

## 许可

这些权重是用 LAFAN1（Ubisoft La Forge，CC BY-NC-ND 4.0）和 BONES-SEED 的动作训练的，**仅供研究和非商业用途**，
使用时请同时遵守这两个数据集的许可。后空翻**还没有在真机上测过**，落地冲击在硬地上约 9 倍体重，第一次请用软垫和保护绳。
