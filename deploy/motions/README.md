# 部署用的参考动作（`.npz`）

追踪器每一步都把参考动作作为输入，所以部署时除了 [../policies](../policies) 里的 ONNX，还需要这些动作文件。
真机演示模式（`start_show.sh`）用的就是下面这些，和 2026-11-26 真机测试时完全相同。

| 文件 | 用途 | 来源 |
|---|---|---|
| `lafan_prone.npz` | 俯卧起身参考动作；第一帧 = SETTLE 目标；**最后一帧 = 统一站姿** | LAFAN1，重定向到 G1 |
| `lafan_supine.npz` | 仰卧起身参考动作 | LAFAN1，重定向到 G1 |
| `dance_hiphop_box_step_R_loop_003__A321.npz` | 按键 1 的舞蹈 | BONES-SEED |
| `dance_freedom_wheels_001__A466.npz` | 按键 2 的舞蹈 | BONES-SEED |
| `victory_dance_macarena_change_direction_R_001__A321.npz` | 按键 3 的舞蹈 | BONES-SEED |
| `backflip_002_A304_x.npz` | 按键 5 的后空翻：站立 1 s → 过渡 1.5 s → 后空翻 → 过渡 1.5 s → 站立 2 s | BONES-SEED `flip_360_002__A304`，平滑 + 过渡段，见 [docs/BACKFLIP.md](../../docs/BACKFLIP.md) |
| `getup_supine.npz` | 旧方案的仰卧起身动作（v10 演示模式不用） | BONES-SEED，慢放 1.6 倍 |

格式：50 fps，`joint_pos` / `joint_vel`（29 个关节，顺序见 `joint_names`）、`root_pos_w`、`root_quat_w`（wxyz）、
`root_lin_vel_w`、`root_ang_vel_w`、`fps`。详见 [docs/DATA.md](../../docs/DATA.md)。校验：`sha256sum -c SHA256SUMS`。

## 许可

这些文件是从第三方数据集转换来的，**不是本仓库作者的原创数据**，使用时必须遵守原数据集的许可：

* **LAFAN1**（Ubisoft La Forge）：CC BY-NC-ND 4.0，仅限非商业用途，需署名。
* **BONES-SEED**（[bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed)）：BONES-SEED License，使用前请阅读并同意其条款。

如果权利方要求删除，我们会移除这些文件。
