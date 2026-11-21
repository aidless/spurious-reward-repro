import random
import re


def normalize_number(s):
    if s is None:
        return None
    s = str(s).strip().replace(",", "").replace("$", "")
    m = re.search(r"\\boxed\{([^}]+)\}", s)
    if m:
        s = m.group(1).strip()
    try:
        return f"{float(s):.12g}"
    except Exception:
        return s.strip().lower()


def correctness_reward(candidate: str, gold: str) -> float:
    pred = normalize_number(candidate)
    g = normalize_number(gold)
    return 1.0 if (pred is not None and g is not None and pred == g) else 0.0


class Rewarder:
    def __init__(self, mode: str, seed: int = 0):
        self.mode = mode
        self.rng = random.Random(seed)

    def score(self, candidate: str, gold: str) -> float:
        c = correctness_reward(candidate, gold)
        if self.mode == "true_reward":
            return c
        if self.mode == "random_reward":
            return 1.0 if self.rng.random() < 0.5 else 0.0
        if self.mode == "inverse_reward":
            return 1.0 - c
        raise ValueError(f"unknown reward mode: {self.mode}")
