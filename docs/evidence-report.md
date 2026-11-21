# spurious-reward-repro 证据分层报告（2026-11-16）

## 分层口径

| 层 | 标记 | 含义 | 可引用的结论 |
|---|---|---|---|
| L0 管线 | `SIMULATED` | 本地可控随机过程，无模型训练 | 只能证明管线/指标/门禁可跑可复算 |
| L1 真实训练 | `EMPIRICAL_GPU` | CUDA 上的真实 GRPO + LoRA 训练 | 可讨论"该配置下三臂的实测差异" |

## 本地环境判定（实测）

- `nvidia-smi`：RTX 3060 Laptop 6 GiB，驱动 595.99.02，CUDA Version 13.2。
- `torch 2.14.1+cu130`：`torch.cuda.is_available()=False`，`device_count()=1` 但 `cuInit(0)` 返回 100（CUDA_ERROR_NO_DEVICE），底层 `No CUDA GPUs are available`。
- 结论：本机 GPU 硬件在、框架侧拿不到；真实 GRPO 不在本机跑。

## 云端通道探测（实测）

| 通道 | 结果 | 处置 |
|---|---|---|
| AMD T4 `36.150.116.206:34677` | `Connection refused`（22 端口同样 refused） | 不可用 |
| `ecs-hz` SSH | 可达，但无 `nvidia-smi`、无 torch、2 vCPU / 1 GiB | 无 GPU，不可用 |
| `ecs-us` SSH | `Connection timed out` | 不可用 |
| Kaggle GPU | CLI 已认证；GPU 配额 24.34h 剩余；已有 kernel 实测 **2× Tesla T4 15 GiB, sm_75, CUDA 13.0** | 用作 L1 真实训练 |

## L0 结果（SIMULATED，管线证据）

`bash scripts/run_smoke.sh` 三臂 × 30 步 × 8 题，seed 7，6 runs（含 pytest 临时产物）：

| reward_mode | accuracy | code_block_rate | evidence_level |
|---|---|---|---|
| true_reward | 0.75 | 0.25 | SIMULATED |
| random_reward | 0.625 | 0.50 | SIMULATED |
| inverse_reward | 0.375 | 0.375 | SIMULATED |

这些数字来自 `simulate_candidate()` 的可控随机过程，**不**对应任何 RLVR 经验规律；仅用于证明 rewarder、runner、aggregate、gate 可运行且输出可复算。

## L1 结果（EMPIRICAL_GPU，训练证据）

Kaggle kernel：`liuzewen123/rlvr-grpo-smoke-true-random-inverse-reward`
配置：Qwen2.5-0.5B-Instruct + LoRA r16，GSM8K 风格 8 题 ×4，GRPO 12 步，num_generations=4，bf16，seed 7，三臂同配置。

结果文件：`experiments/kaggle_gpu/summary.json`（待 kernel 完成后由 `kaggle kernels output` 拉取）。
判定规则：
- kernel log 出现 `DONE` 且三份 `*_metrics.json` 的 `evidence_level=EMPIRICAL_GPU` → L1 成立。
- 任一臂失败 → 只交付 L0 + 失败日志，不写经验结论。

失败/重推记录（2026-11-16 07:00 PT）：
- v1：`KernelWorkerStatus.ERROR`，日志 `experiments/kaggle_gpu/rlvr-grpo-smoke-true-random-inverse-reward.log` stderr 原文 `ModuleNotFoundError: No module named 'trl'`；同时 kernel metadata 的 id/title slug 不一致导致首次重推 409。
- v2：修正 id/title，并在脚本入口按需安装 `datasets/peft/accelerate/trl==0.15.2`；`Kernel version 2 successfully pushed`。日志 `experiments/kaggle_gpu_v2/rlvr-grpo-smoke-true-random-inverse-reward.log` 再报 `ModuleNotFoundError: No module named 'mergekit'`（TRL 0.15.2 的 `mergekit_utils` 依赖）。
- v3：本地实测 `trl 1.17.1` 的 `from trl import GRPOConfig, GRPOTrainer` 成功且不依赖 mergekit；脚本固定安装 `trl==1.17.1`，`Kernel version 3 successfully pushed`，当前状态 `KernelWorkerStatus.QUEUED`。
- 本轮仍无 `summary.json`；L1 继续待判。

引用纪律：L0 与 L1 数字永不相减、永不混写；对外表述必须带层标记。

## 复现命令

```bash
# L0
bash scripts/run_smoke.sh
python3 -m pytest -q tests/test_smoke.py

# L1（需 Kaggle 凭据 + GPU 配额）
bash scripts/run_kaggle.sh
kaggle kernels status liuzewen123/rlvr-grpo-smoke-true-random-inverse-reward
kaggle kernels output liuzewen123/rlvr-grpo-smoke-true-random-inverse-reward -p experiments/kaggle_gpu
```
