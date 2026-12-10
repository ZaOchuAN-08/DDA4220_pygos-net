# B 模型初始化与工程检查交付

## 本次范围

共同初始化工具、模型检查脚本、测试和证据摘要最初基于 main 的 d1cf7dd 交付。A 随后在 main 的 4d6dd9f 接入共同初始化。本次在此基础上补充 `configs/final/plus_dcb.yaml` 和本说明。VGG-19、两个预测头、DCB 和 forward/predict 接口保持原样。本次没有修改 A 的公共配置、训练入口、Trainer、DataLoader、checkpoint，也没有修改 C 的损失或 D 的评估。报告、视频和架构图不在本次提交范围内。

## 文件用途

- `scripts/prepare_initial_weights.py`：生成一次训练前的完整初始参数；验证官方 VGG-19 缓存文件和实际 encoder 参数；检查两种模型的共同参数一致。
- `src/pygosnet/models/initialization.py`：加载共同参数的工具。Baseline 明确忽略 context 参数，其余名称、形状和 dtype 必须严格匹配；拒绝把普通训练 checkpoint 当作初始化。
- `scripts/check_b_final.py`：仅供 B 工程检查的 audit、fit 和 benchmark 模式，支持 CUDA/MPS/CPU；设备选择自包含，不依赖 integration 专有模块。fit 中的梯度累积属于诊断设置。
- `tests/test_initialization.py`：检查四组适用的参数一致，以及错误文件、缺失参数、额外参数、形状和 dtype 的拒绝行为。
- `experiments/member_b_readiness_20261210/`：官方权重/初始化检查记录、历史小样本和 MPS 测速摘要，以及本次在 main 基础上实际运行的测试与模型审计。

历史 B 交付的测试结果以 `tests_main.txt` 为准：85 项通过。摘要中的 `historical_integration_tests` 记录的是之前 integration/B 分支的 94 项测试，两者测试集合不同。A 完成共同初始化接入后，在 main 的 4d6dd9f 上重新检查，89 项测试通过。历史拟合和 MPS 测速仍是工程证据，不是正式 CUDA 实验。

## 共同权重

全组使用仓库中的 `initialization/shared_init_seed42.pt`，约 95 MiB。对应的 `initialization/shared_init_seed42.pt.sha256` 保存文件校验值。本次仅对这份固定初始权重添加 `.gitignore` 例外，其他训练 checkpoint 仍被忽略。

约定的 SHA-256：

```text
55ef9ceb679981c88e16fdbe5ac1cd014f3110d64012ba1663e2d66ae9936fe3
```

它包含官方 ImageNet VGG-19 encoder，以及按 mid 规则生成的随机预测头和 DCB；没有训练更新、optimizer 或最佳验证分数。各人自行重新生成会得到新的文件记录和文件校验值，因此正式比较应共享现有同一文件。

`prepare_initial_weights.py --verify-only` 能核查实际加载后的参数一致性并输出校验值。正式入口现在已与公共配置中的约定值比较；缺失文件或校验值不符会停止运行，不会重新生成另一套权重。

## A 已完成的共同初始化接入

main 的 `scripts/train.py` 已在创建 optimizer 之前接入 B 的加载工具。其主要顺序如下，实际执行应使用训练入口：

```python
from pygosnet.models import PygosNet
from pygosnet.models.initialization import file_sha256, load_shared_initialization

expected_sha256 = "55ef9ceb679981c88e16fdbe5ac1cd014f3110d64012ba1663e2d66ae9936fe3"
if file_sha256(initialization_path) != expected_sha256:
    raise ValueError("The shared initialization file differs from the agreed file.")
model = PygosNet(use_dcb=use_dcb, pretrained=False)
initialization_metadata = load_shared_initialization(model, initialization_path)
model = model.to(device)
# A resets fresh-run training RNG here and retains independent DataLoader seeding.
# Then construct the optimizer and start the agreed run.
```

这里的 `pretrained=False` 避免重复下载，随后共同文件会恢复已核验的官方 encoder。正式入口还会检查 seed，在新训练开始前重设训练随机种子，并把已验证的权重 SHA-256 写入运行记录和 checkpoint 配置。

不要把共同初始化文件传给 `--resume`；续训恢复真实训练 checkpoint、optimizer 和随机状态，不会用共同初始参数覆盖已经训练的模型。

## 梯度累积与统一协议

梯度累积是公共训练策略，不是 DCB 的网络层。是否采用，以及物理 batch、累积次数、有效 batch、epochs、学习率、损失权重、best 选择起点和续训策略，需要全组确认，再由 A 的公共 Trainer 实际执行。

本次没有修改正式 Trainer；在 B 的诊断脚本设置 `--accumulation-steps`，不会改变正式训练方式。公共配置采用 batch size 1，正式代码每个 batch 更新一次，不新增梯度累积。现有配置从 epoch 101 开始选择 best；1–2 轮短测试检查 `last.pt`、日志和重载，不需要改变正式 best 规则。

## B 正式 +DCB 配置与运行

本次仅完成配置继承比较、模型与损失构造、实际共同权重加载检查。按用户安排，游戏本测试暂缓；下方 CUDA 命令供后续使用，尚未执行正式训练或游戏本短测试。

`configs/final/plus_dcb.yaml` 继承 A 的 `common_training.yaml`。相对 Final Baseline，仅开启 DCB 并使用独立输出目录；两组均显式关闭 Hard Negative。这样不会误用省略该开关时的旧背景损失默认行为。

| 设置 | +DCB 的有效值 |
| --- | --- |
| 模型 | `PygosNet`，`use_dcb: true` |
| Hard Negative | `false`，不添加背景损失项 |
| 初始化 | 同一份 `initialization/shared_init_seed42.pt`，seed 42，检查公共 SHA-256 |
| 训练预算 | 200 epochs，batch size 1，无梯度累积 |
| 优化器 | Adam，学习率 `1e-5`，weight decay `1e-4` |
| 分割损失权重 | `lambda_seg: 0.1` |
| 数据与增强 | 继承公共 manifest、256 × 256 训练裁剪、随机翻转和 ImageNet 归一化；验证使用完整图像 |
| best 选择 | 从第 101 轮开始，验证 MAE + RMSE 最小；相同时保留更早轮次 |
| 正式输出目录 | `experiments/final/plus_dcb/seed_42` |

以下命令从游戏本的仓库根目录执行，先激活已安装依赖的 Python 环境，并准备好 manifest 对应的图片。全组确认公共协议后，再开始正式训练。`--require-cuda` 会在 CUDA 不可用时停止，不会自动转到 CPU。

先检查 CUDA 和共同权重：

```powershell
$env:PYTHONPATH = "src"
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
python scripts/prepare_initial_weights.py --output initialization/shared_init_seed42.pt --verify-only
```

短测试使用独立目录，保留 200 轮配置，在第 1 轮结束后停止。第二条命令从 `last.pt` 恢复并跑到第 2 轮，用于检查续训链路。该输出目录必须事先不存在，重复测试应换一个新名称。

```powershell
python scripts/train.py --config configs/final/plus_dcb.yaml --require-cuda --output-dir outputs/final-plus-dcb-smoke --stop-after 1
python scripts/train.py --config configs/final/plus_dcb.yaml --require-cuda --output-dir outputs/final-plus-dcb-smoke --resume outputs/final-plus-dcb-smoke/last.pt --stop-after 2
```

确认两轮日志中的损失和验证指标有限，`last.pt` 能成功恢复，且 `run_metadata.json` 记录了 CUDA、正确权重哈希和续训记录。前两轮不产生 `best.pt` 属于正常情况。短测试只能确认流程可执行，不能代表正式计数效果。

正式训练从共同初始化重新开始，使用独立的正式目录，不从短测试 checkpoint 续训：

```powershell
python scripts/train.py --config configs/final/plus_dcb.yaml --require-cuda
```

正式运行中断后，使用同一配置从正式 `last.pt` 恢复：

```powershell
python scripts/train.py --config configs/final/plus_dcb.yaml --require-cuda --resume experiments/final/plus_dcb/seed_42/last.pt
```

交给 D 的运行材料应包含 `best.pt`、`history.csv`、有效 `config.yaml` 和 `run_metadata.json`。`last.pt` 用于续训；`best_mae.pt` 和 `best_rmse.pt` 是单指标诊断模型，正式统一评估使用约定规则选出的 `best.pt`。训练权重继续保存到组内共享存储，不在本次配置提交中上传。

## 工程检查命令

在已有依赖的项目环境中，从仓库根目录运行（PowerShell 设置 PYTHONPATH 的语法见下方）：

```powershell
$env:PYTHONPATH = "src"
python scripts/prepare_initial_weights.py --output initialization/shared_init_seed42.pt --verify-only
python scripts/check_b_final.py --mode audit --initialization initialization/shared_init_seed42.pt --output-dir outputs/b_model_audit --device cuda
```

`--output-dir` 必须是新目录。audit 不训练、不需要图片，也不下载官方权重。fit 使用项目 train manifest 和已恢复的原图；benchmark 使用合成输入。诊断数据来自训练集，MPS 耗时不代表 RTX 4050 性能；这些结果不属于正式 validation/test 成绩。

## 待全组确认

1. A 共同初始化接入已完成；全组仍需确认并冻结当前公共训练协议。
2. 在游戏本验证 CUDA、图片、共同权重和短程训练/续训。
3. 正式运行 +DCB；其开关为 DCB on、Hard-Negative off。
4. 保存有效配置、日志和 checkpoint，交给 D 统一评估。
