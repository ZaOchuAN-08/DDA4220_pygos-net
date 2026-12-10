# B 模型初始化与工程检查交付

## 本次范围

本次基于 main 的 d1cf7dd，只新增 B 的共同初始化工具、模型检查脚本、测试和证据摘要。VGG-19、两个预测头、DCB 和 forward/predict 接口保持原样。没有修改 A 的正式训练入口、Trainer、DataLoader、checkpoint 或消融配置，没有修改 C 的损失或 D 的评估。报告、视频和架构图不在本次提交范围内。

## 文件用途

- `scripts/prepare_initial_weights.py`：生成一次训练前的完整初始参数；验证官方 VGG-19 缓存文件和实际 encoder 参数；检查两种模型的共同参数一致。
- `src/pygosnet/models/initialization.py`：加载共同参数的工具。Baseline 明确忽略 context 参数，其余名称、形状和 dtype 必须严格匹配；拒绝把普通训练 checkpoint 当作初始化。
- `scripts/check_b_final.py`：仅供 B 工程检查的 audit、fit 和 benchmark 模式，支持 CUDA/MPS/CPU；设备选择自包含，不依赖 integration 专有模块。fit 中的梯度累积属于诊断设置。
- `tests/test_initialization.py`：检查四组适用的参数一致，以及错误文件、缺失参数、额外参数、形状和 dtype 的拒绝行为。
- `experiments/member_b_readiness_20261210/`：官方权重/初始化检查记录、历史小样本和 MPS 测速摘要，以及本次在 main 基础上实际运行的测试与模型审计。

当前 main 基础上的测试结果以 `tests_main.txt` 为准：85 项通过。摘要中的 `historical_integration_tests` 记录的是之前 integration/B 分支的 94 项测试，两者测试集合不同。历史拟合和 MPS 测速仍是工程证据，不是本次重新训练或正式 CUDA 实验。

## 共同权重

全组使用仓库中的 `initialization/shared_init_seed42.pt`，约 95 MiB。对应的 `initialization/shared_init_seed42.pt.sha256` 保存文件校验值。本次仅对这份固定初始权重添加 `.gitignore` 例外，其他训练 checkpoint 仍被忽略。

约定的 SHA-256：

```text
55ef9ceb679981c88e16fdbe5ac1cd014f3110d64012ba1663e2d66ae9936fe3
```

它包含官方 ImageNet VGG-19 encoder，以及按 mid 规则生成的随机预测头和 DCB；没有训练更新、optimizer 或最佳验证分数。各人自行重新生成会得到新的文件记录和文件校验值，因此正式比较应共享现有同一文件。

`prepare_initial_weights.py --verify-only` 能核查实际加载后的参数一致性并输出校验值。当前加载工具会返回文件 SHA-256；正式训练接入时，还应与上面的约定值比较。

## A 后续接入的位置

新训练应在创建 optimizer 之前执行下列操作：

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

这里的 `pretrained=False` 避免重复加载，随后共同文件会恢复已核验的官方 encoder。把 initialization_metadata 记录到运行日志与 checkpoint 配置中。

正式训练入口尚未接入上述调用。不要把共同初始化文件传给 `--resume`；续训应恢复真实训练 checkpoint，也不能把共同初始参数重新覆盖到已经训练的模型上。

## 梯度累积与统一协议

梯度累积是公共训练策略，不是 DCB 的网络层。是否采用，以及物理 batch、累积次数、有效 batch、epochs、学习率、损失权重、best 选择起点和续训策略，需要全组确认，再由 A 的公共 Trainer 实际执行。

本次没有修改正式 Trainer；在 B 的诊断脚本设置 `--accumulation-steps`，不会改变正式训练方式。正式代码当前仍每个 batch 更新一次。现有配置从 epoch 101 选择 best；短训练需要另行确定合适的选择规则。

## 工程检查命令

在已有依赖的项目环境中，从仓库根目录运行（PowerShell 设置 PYTHONPATH 的语法见下方）：

```powershell
$env:PYTHONPATH = "src"
python scripts/prepare_initial_weights.py --output initialization/shared_init_seed42.pt --verify-only
python scripts/check_b_final.py --mode audit --initialization initialization/shared_init_seed42.pt --output-dir outputs/b_model_audit --device cuda
```

`--output-dir` 必须是新目录。audit 不训练、不需要图片，也不下载官方权重。fit 使用项目 train manifest 和已恢复的原图；benchmark 使用合成输入。诊断数据来自训练集，MPS 耗时不代表 RTX 4050 性能；这些结果不属于正式 validation/test 成绩。

## 待全组确认

1. A 接入共同初始化并记录 SHA-256。
2. 全组确定是否使用梯度累积及共同训练预算。
3. 在游戏本 CUDA 环境检查后运行正式 +DCB；其开关为 DCB on、Hard-Negative off。
4. 保存有效配置、日志和 checkpoint，交给 D 统一评估。
