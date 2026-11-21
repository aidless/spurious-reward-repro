import json
from pathlib import Path

# Small verifiable math set for smoke (gold answers)
SMOKE_TASKS = [
    {"id": "m1", "question": "What is 17 * 23?", "gold": "391"},
    {"id": "m2", "question": "What is 8 + 15?", "gold": "23"},
    {"id": "m3", "question": "What is 100 - 37?", "gold": "63"},
    {"id": "m4", "question": "What is 12 * 12?", "gold": "144"},
    {"id": "m5", "question": "What is 81 / 9?", "gold": "9"},
    {"id": "m6", "question": "What is 45 + 55?", "gold": "100"},
    {"id": "m7", "question": "What is 7 * 8?", "gold": "56"},
    {"id": "m8", "question": "What is 200 - 75?", "gold": "125"},
]


def load_tasks(path=None):
    if path and Path(path).exists():
        with open(path, "r", encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    return list(SMOKE_TASKS)
