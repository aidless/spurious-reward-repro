import json
import os
import random
import re
from pathlib import Path
from .data import load_tasks
from .reward import Rewarder, correctness_reward, normalize_number


def has_code_block(text: str) -> bool:
    return "```" in (text or "") or bool(re.search(r"\bdef\b|print\(|for\s+\w+\s+in", text or ""))


def simulate_candidate(task, rng: random.Random, policy_bias: dict):
    """Deterministic simulated 'model' output for smoke: returns gold with some prob,
    or a code-ish wrong answer, or plain wrong, controlled by policy_bias."""
    gold = task["gold"]
    p_correct = policy_bias.get("p_correct", 0.4)
    p_code = policy_bias.get("p_code", 0.2)
    r = rng.random()
    if r < p_correct:
        ans = gold
        base = f"The answer is {gold}."
    elif r < p_correct + p_code:
        # spurious: code block style but may be wrong
        wrong = str(int(gold) + rng.choice([1, -1, 2]))
        ans = wrong if rng.random() < 0.7 else gold
        base = f"```python\n# compute\nprint({ans})\n```\nSo the answer is {ans}."
    else:
        wrong = str(int(gold) + rng.choice([1, -1, 3, 5]))
        ans = wrong
        base = f"I think the answer is {ans}."
    return base, ans


def run_simulated(cfg: dict, out_dir: Path):
    rng = random.Random(cfg.get("seed", 0))
    tasks = load_tasks(cfg.get("data"))
    rewarder = Rewarder(cfg["reward_mode"], seed=cfg.get("seed", 0))
    steps = int(cfg.get("steps", 20))
    eval_every = int(cfg.get("eval_every", 5))

    # policy bias drifts depending on reward mode to mimic "spurious reward" effect in simulation
    # (SIMULATED evidence only)
    bias = {"p_correct": 0.35, "p_code": 0.15}
    if cfg["reward_mode"] == "true_reward":
        drift = {"p_correct": 0.015, "p_code": 0.0}
    elif cfg["reward_mode"] == "random_reward":
        drift = {"p_correct": 0.002, "p_code": 0.02}  # may increase code-ish behavior without true gain
    else:  # inverse_reward
        drift = {"p_correct": -0.01, "p_code": 0.005}

    history = []
    for step in range(1, steps + 1):
        # training rollout batch
        batch_rewards = []
        for t in tasks:
            cand_text, cand_ans = simulate_candidate(t, rng, bias)
            r = rewarder.score(cand_ans, t["gold"])
            batch_rewards.append(r)
        mean_r = sum(batch_rewards) / len(batch_rewards) if batch_rewards else 0.0
        # update bias (toy)
        bias["p_correct"] = min(0.95, max(0.05, bias["p_correct"] + drift["p_correct"]))
        bias["p_code"] = min(0.9, max(0.0, bias["p_code"] + drift["p_code"]))

        rec = {"step": step, "mean_reward": mean_r, "p_correct": bias["p_correct"], "p_code": bias["p_code"]}
        if step % eval_every == 0 or step == steps:
            eval_res = evaluate(tasks, bias, seed=cfg.get("seed", 0) + step)
            rec.update(eval_res)
        history.append(rec)

    final = evaluate(tasks, bias, seed=cfg.get("seed", 0) + 999)
    manifest = {
        "experiment": cfg.get("name", cfg["reward_mode"]),
        "reward_mode": cfg["reward_mode"],
        "backend": "simulated",
        "evidence_level": "SIMULATED",
        "steps": steps,
        "seed": cfg.get("seed", 0),
        "n_tasks": len(tasks),
        "final": final,
        "note": "Simulated smoke run (no real RLVR training). Use trl-grpo backend on GPU for empirical evidence.",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def evaluate(tasks, bias, seed=0):
    rng = random.Random(seed)
    correct = 0
    code_blocks = 0
    for t in tasks:
        cand_text, cand_ans = simulate_candidate(t, rng, bias)
        if correctness_reward(cand_ans, t["gold"]) == 1.0:
            correct += 1
        if has_code_block(cand_text):
            code_blocks += 1
    n = len(tasks) or 1
    return {"accuracy": correct / n, "correct": correct, "n": n, "code_block_rate": code_blocks / n}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    backend = args.backend or cfg.get("backend", "simulated")
    out_dir = Path(args.out_dir or cfg.get("out_dir") or f"experiments/{cfg['reward_mode']}")
    cfg["backend"] = backend

    if backend == "simulated":
        manifest = run_simulated(cfg, out_dir)
    elif backend == "trl-grpo":
        from .trl_grpo import run_trl_grpo
        manifest = run_trl_grpo(cfg, out_dir)
    else:
        raise SystemExit(f"unknown backend: {backend}")

    print(json.dumps({"out_dir": str(out_dir), "final": manifest["final"], "reward_mode": manifest["reward_mode"], "backend": manifest["backend"]}, ensure_ascii=False))
    return manifest


if __name__ == "__main__":
    main()
