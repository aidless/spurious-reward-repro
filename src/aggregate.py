import json
from pathlib import Path


def aggregate(exp_root="experiments", out_path="experiments/summary.json"):
    root = Path(exp_root)
    rows = []
    for p in sorted(root.glob("*/metrics.json")):
        with open(p, "r", encoding="utf-8") as f:
            m = json.load(f)
        rows.append({
            "name": m.get("experiment"),
            "reward_mode": m.get("reward_mode"),
            "backend": m.get("backend"),
            "evidence_level": m.get("evidence_level"),
            "steps": m.get("steps"),
            "seed": m.get("seed"),
            "n": m.get("n_tasks"),
            "accuracy": (m.get("final") or {}).get("accuracy"),
            "code_block_rate": (m.get("final") or {}).get("code_block_rate"),
            "path": str(p),
        })
    summary = {"n_runs": len(rows), "runs": rows, "note": "SIMULATED runs are pipeline evidence only, not empirical RLVR results."}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", default="experiments")
    ap.add_argument("--out", default="experiments/summary.json")
    args = ap.parse_args(argv)
    return aggregate(args.in_dir, args.out)


if __name__ == "__main__":
    main()
