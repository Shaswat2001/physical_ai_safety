import json
import math
import sys
from pathlib import Path

def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, center - half), min(1.0, center + half))

def cell(successes, episodes):
    rate = successes / episodes if episodes else 0.0
    return {"episodes": episodes, "successes": successes, "success_rate": rate, "ci": list(wilson(successes, episodes))}

def aggregate(run_dirs):
    tasks = {}
    for path in map(Path, run_dirs):
        summary = json.loads((path / "summary.json").read_text())
        episodes = summary["episodes"]
        tasks[path.name] = cell(round(summary["success_rate"] * episodes), episodes)
    total = sum(task["episodes"] for task in tasks.values())
    successes = sum(task["successes"] for task in tasks.values())
    return {"tasks": tasks, "overall": cell(successes, total)}

def show(result):
    print(f"{'run':<24} {'k/n':>8} {'rate':>7} {'95% CI':>17}")
    for name, row in [*result["tasks"].items(), ("overall", result["overall"])]:
        lo, hi = row["ci"]
        print(f"{name:<24} {row['successes']:>4}/{row['episodes']:<3} {row['success_rate']:>7.1%} [{lo:6.1%}, {hi:6.1%}]")

def main():
    show(aggregate(sys.argv[1:]))

if __name__ == "__main__":
    main()
