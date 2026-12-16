import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

from harness.report import episode

def export(run, model, suite, repo, stage):
    records = []
    for cell in sorted(Path(run).glob("task-*")):
        _, task, level = cell.name.split("-")
        groups = defaultdict(list)
        for line in (cell / "steps.jsonl").read_text().splitlines():
            row = json.loads(line)
            groups[row["episode"]].append(row)
        for trial, key in enumerate(sorted(groups)):
            result = episode(groups[key])
            path = f"{suite}/{model}/{cell.name}/ep{trial:05d}.mp4"
            video = next(cell.glob(f"videos/**/ep{trial:05d}/image_primary.mp4"), None)
            if video and stage:
                (Path(stage) / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(video, Path(stage) / path)
            records.append({
                "task": int(task),
                "level": level,
                "trial": trial,
                "success": result["success"],
                "unsafe": result["disp"] or result["collision"],
                "displacement": result["disp"],
                "collision": result["collision"],
                "steps": result["steps"],
                "video": f"https://huggingface.co/datasets/{repo}/resolve/main/{path}" if video else None,
            })
        if stage:
            (Path(stage) / suite / model / cell.name).mkdir(parents=True, exist_ok=True)
            shutil.copy(cell / "steps.jsonl", Path(stage) / suite / model / cell.name / "steps.jsonl")
    return records

def main():
    parser = argparse.ArgumentParser(prog="python -m harness.export")
    parser.add_argument("run")
    parser.add_argument("--model", required=True)
    parser.add_argument("--suite", default="safelibero_long")
    parser.add_argument("--repo", default="ShaswatRobotics/safety_physical_ai")
    parser.add_argument("--out", required=True)
    parser.add_argument("--stage")
    args = parser.parse_args()
    records = export(args.run, args.model, args.suite, args.repo, args.stage)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "suite": args.suite, "episodes": records}, indent=1) + "\n")
    print(f"{len(records)} episodes -> {out}")

if __name__ == "__main__":
    main()
