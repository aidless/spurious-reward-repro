import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def test_reward_modes_and_aggregate(tmp_path):
    # run three small simulated experiments
    for name in ["true_reward", "random_reward", "inverse_reward"]:
        cfg = {
            "name": f"{name}_test", "reward_mode": name, "backend": "simulated",
            "steps": 6, "eval_every": 3, "seed": 7, "out_dir": f"experiments/_test_{name}"
        }
        cfg_path = tmp_path / f"{name}.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        r = run([sys.executable, "-m", "src.run", "--config", str(cfg_path)])
        assert r.returncode == 0, f"{name} failed: {r.stdout}\n{r.stderr}"
        m = json.loads((ROOT / f"experiments/_test_{name}/metrics.json").read_text(encoding="utf-8"))
        assert m["reward_mode"] == name
        assert m["evidence_level"] == "SIMULATED"
        assert 0.0 <= m["final"]["accuracy"] <= 1.0
    r = run([sys.executable, "-m", "src.aggregate", "--in", "experiments", "--out", "experiments/_test_summary.json"])
    assert r.returncode == 0, r.stderr
    s = json.loads((ROOT / "experiments/_test_summary.json").read_text(encoding="utf-8"))
    modes = {row["reward_mode"] for row in s["runs"]}
    assert {"true_reward", "random_reward", "inverse_reward"}.issubset(modes)
