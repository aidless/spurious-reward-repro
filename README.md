# spurious-reward-repro

复现/检验“虚假奖励也能带来表观提升”的最小可跑框架（对齐 arXiv:2506.10947 的现象层问题，不声称已复现原论文全量结果）。

## 目标

在同一组可验证数学题上比较三种奖励信号：
- `true_reward`: gold/规则正确性
- `random_reward`: 与候选无关的随机奖励（可控 seed）
- `inverse_reward`: 与正确性相反的奖励

观察并落盘：reward 曲线、正确率、格式/伪代码行为代理指标（`code_block_rate`）、pass@1 代理（单次贪婪输出）。

## 证据边界

- 本仓默认提供**本地 smoke**（亚分钟）与可上云的训练入口；不在本机做长跑训练（云端不可达时仅跑 smoke 并生成报告模板/证据）。
- 无 GPU/无 TRL 时走 `simulated` 后端：用可控随机过程模拟“训练后行为分布变化”，用于验证管线、指标与门禁可运行、可复算；结论标记为 `SIMULATED`，不等同于真实 RLVR 训练证据。
- 有 `trl/transformers/torch` 且在 GPU 环境时可用 `trl-grpo` 后端跑真实实验。

## 快速开始

```bash
# 1) 跑三臂 smoke（本地亚分钟，simulated 后端）
bash scripts/run_smoke.sh

# 2) 查看汇总
cat experiments/summary.json

# 3) 测试
python3 -m pytest -q
```

## 目录

- `configs/`：实验配置（任务、模型、步数、seed、reward 模式）
- `src/`：数据、rewarder、runner、评测、报告
- `scripts/`：smoke 与云端入口
- `experiments/`：各臂产物与 `summary.json`
- `docs/`：设计与云端说明

## 云端执行（推荐真实实验）

AMD T4 目标主机（记忆登记）：`36.150.116.206:34677`。本轮探测 `ssh -o BatchMode=yes -o ConnectTimeout=5 -p 34677 36.150.116.206` 返回 `Connection refused`，故未在云端实跑；真实 GRPO 实验请在可达 GPU 环境执行：

```bash
# 示例（在 GPU 节点）
python3 -m src.run --config configs/true_reward.json --backend trl-grpo
python3 -m src.run --config configs/random_reward.json --backend trl-grpo
python3 -m src.run --config configs/inverse_reward.json --backend trl-grpo
python3 -m src.aggregate --in experiments --out experiments/summary.json
```

## 许可

MIT
