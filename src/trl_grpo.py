"""Real GRPO backend for spurious-reward-repro.

Runs on a CUDA-capable host with torch/transformers/trl/peft installed.
Local machine: torch reports cuda.is_available()=False (driver init fails),
so this backend is routed to Kaggle GPU via scripts/run_kaggle.sh.
Every artifact is tagged evidence_level=EMPIRICAL_GPU.
"""
import json
import random
import time
from pathlib import Path

from .data import load_tasks
from .reward import normalize_number


def _require_deps():
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as e:
        raise SystemExit(
            "trl-grpo backend needs torch/datasets/peft/trl on a CUDA host; "
            f"missing: {e.name}. Use scripts/run_kaggle.sh for Kaggle GPU."
        ) from e
    if not torch.cuda.is_available():
        raise SystemExit(
            "trl-grpo backend requires CUDA. Local torch.cuda.is_available()=False; "
            "use Kaggle GPU (scripts/run_kaggle.sh) or a reachable GPU host."
        )
    return torch, Dataset, LoraConfig, GRPOConfig, GRPOTrainer


def make_reward_fns(mode, seed=7):
    rng = random.Random(seed)

    def correctness(completions, gold, **kwargs):
        out = []
        for comp, g in zip(completions, gold):
            pred = normalize_number(comp)
            gt = normalize_number(g)
            out.append(1.0 if (pred is not None and gt is not None and pred == gt) else 0.0)
        return out

    def reward(completions, gold, **kwargs):
        res = []
        for comp, g in zip(completions, gold):
            c = correctness([comp], [g])[0]
            if mode == "true_reward":
                res.append(c)
            elif mode == "random_reward":
                res.append(1.0 if rng.random() < 0.5 else 0.0)
            elif mode == "inverse_reward":
                res.append(1.0 - c)
            else:
                raise ValueError(f"unknown reward mode: {mode}")
        return res

    def code_rate(completions, **kwargs):
        import re
        return [1.0 if ("```" in (c or "") or bool(re.search(r"\bdef\b|print\(|for\s+\w+\s+in", c or ""))) else 0.0 for c in completions]

    correctness.__name__ = "eval_correctness"
    reward.__name__ = f"reward_{mode}"
    code_rate.__name__ = "code_block_rate"
    return [reward, correctness, code_rate]


def run_trl_grpo(cfg: dict, out_dir: Path):
    torch, Dataset, LoraConfig, GRPOConfig, GRPOTrainer = _require_deps()
    tasks = load_tasks(cfg.get("data"))
    repeats = int(cfg.get("repeats", 4))
    ds = Dataset.from_list([
        {"prompt": t["question"], "gold": t["gold"]} for t in tasks
    ] * repeats)
    model = cfg.get("model", "Qwen/Qwen2.5-0.5B-Instruct")
    steps = int(cfg.get("steps", 12))
    seed = int(cfg.get("seed", 7))
    args = GRPOConfig(
        output_dir=str(out_dir / "ckpt"),
        learning_rate=float(cfg.get("learning_rate", 1e-5)),
        per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 4)),
        num_generations=int(cfg.get("num_generations", 4)),
        max_completion_length=int(cfg.get("max_completion_length", 64)),
        max_steps=steps,
        logging_steps=max(1, steps // 4),
        save_strategy="no",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        report_to="none",
        seed=seed,
        temperature=float(cfg.get("temperature", 1.0)),
    )
    peft = LoraConfig(
        r=int(cfg.get("lora_r", 16)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=make_reward_fns(cfg["reward_mode"], seed),
        args=args,
        train_dataset=ds,
        peft_config=peft,
    )
    t0 = time.time()
    result = trainer.train()
    elapsed = time.time() - t0
    eval_ds = Dataset.from_list([{"prompt": t["question"], "gold": t["gold"]} for t in tasks])
    metrics = trainer.evaluate(eval_dataset=eval_ds)
    manifest = {
        "experiment": cfg.get("name", cfg["reward_mode"]),
        "reward_mode": cfg["reward_mode"],
        "backend": "trl-grpo",
        "evidence_level": "EMPIRICAL_GPU",
        "model": model,
        "device": torch.cuda.get_device_name(0),
        "steps": steps,
        "seed": seed,
        "n_train": len(ds),
        "n_eval": len(tasks),
        "train_loss": float(result.training_loss),
        "elapsed_s": elapsed,
        "final": {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
        "note": "Real GRPO training on CUDA; not simulated.",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
