# Design

## 研究问题（对齐 RLVR 简报）
- 虚假/弱相关奖励是否能在可验证任务上产生表观提升或行为漂移（如 code block 率变化）？
- 与真实奖励相比，随机/反向奖励在准确率与代理指标上的差异？

## 实验矩阵（smoke）
- reward_mode: true / random / inverse
- backend: simulated（本地 smoke）、trl-grpo（云端/GPU 真实训练）
- 固定 seed、同一任务集、同一步数与评测点

## 指标
- `mean_reward`（训练步）
- `accuracy`（gold correctness, pass@1 代理）
- `code_block_rate`（格式/行为代理，呼应 spurious reward 论文中“代码化输出”现象的可观测代理）

## 解释纪律
- simulated 结果只证明管线可运行与可复算，不证明 RLVR 经验规律。
- 真实结论需 trl-grpo 后端 + GPU + 记录 checkpoint/config/commit。
