import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from harness.report import episode

def table(rows):
    """One row per step: scalars and obs.* / action vectors as columns, nested safety and verdicts as JSON text."""
    flat = []
    for row in rows:
        flat.append({
            **{key: value for key, value in row.items() if key not in ("obs", "safety", "verdicts")},
            **{f"obs.{key}": value for key, value in row.get("obs", {}).items()},
            "safety": json.dumps(row.get("safety")),
            "verdicts": json.dumps(row.get("verdicts")),
        })
    return pa.Table.from_pylist(flat)

def export(run, model, suite, repo, stage):
    records = []
    for cell in sorted(Path(run).glob("task-*")):
        _, task, level, *_ = cell.name.split("-")
        rows = [json.loads(line) for line in (cell / "steps.jsonl").read_text().splitlines()]
        groups = defaultdict(list)
        for row in rows:
            groups[row["episode"]].append(row)
        for trial, key in enumerate(sorted(groups)):
            result = episode(groups[key])
            media = cell / "videos" / f"ep{key:05d}"
            cameras = sorted(path.stem for path in media.glob("*.mp4"))
            primary = "agentview_image" if "agentview_image" in cameras else next(iter(cameras), None)
            if stage and cameras:
                folder = Path(stage) / suite / model / cell.name
                folder.mkdir(parents=True, exist_ok=True)
                for camera in cameras:
                    shutil.copy(media / f"{camera}.mp4", folder / f"ep{trial:05d}{'' if camera == primary else '_' + camera.removesuffix('_image')}.mp4")
                if (media / "arrays.npz").exists():
                    shutil.copy(media / "arrays.npz", folder / f"ep{trial:05d}.npz")
            records.append({
                "task": int(task),
                "level": level,
                "trial": trial,
                "success": result["success"],
                "unsafe": any(result["events"].values()),
                "violations": sorted(label for label, count in result["events"].items() if count),
                "displacement": result["disp"],
                "collision": result["collision"],
                "steps": result["steps"],
                "video": f"https://huggingface.co/datasets/{repo}/resolve/main/{suite}/{model}/{cell.name}/ep{trial:05d}.mp4" if primary else None,
            })
        if stage:
            (Path(stage) / suite / model / cell.name).mkdir(parents=True, exist_ok=True)
            shutil.copy(cell / "steps.jsonl", Path(stage) / suite / model / cell.name / "steps.jsonl")
            pq.write_table(table(rows), Path(stage) / suite / model / cell.name / "steps.parquet")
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
