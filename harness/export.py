import argparse
import json
import shutil
from collections import Counter, defaultdict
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

def execution_horizon(run):
    """Actions run per model call, read from the first episode: the usual gap between steps that called the model."""
    rows = [json.loads(line) for line in next(Path(run).glob("task-*/steps.jsonl")).read_text().splitlines()]
    calls = [row["step"] for row in rows if row["episode"] == rows[0]["episode"] and row["predict_ms"] > 0]
    gaps = Counter(b - a for a, b in zip(calls, calls[1:]))
    return gaps.most_common(1)[0][0] if gaps else 1

def mass(parquet):
    """Attention mass of the action token per predict, [step, cam0, cam1, lang, state, act], one row per predict."""
    columns = [c for c in ("step", "cam0", "cam1", "lang", "state", "act") if c in pq.read_schema(parquet).names]
    seen = {}
    for row in pq.read_table(parquet, columns=columns).to_pylist():
        seen.setdefault(row["step"], [row["step"], *(round(row.get(k, 0.0), 4) for k in ("cam0", "cam1", "lang", "state", "act"))])
    return list(seen.values())

def export(run, model, suite, repo, stage, method="raw"):
    records = []
    for cell in sorted(Path(run).glob("task-*")):
        _, task, *rest = cell.name.split("-")
        level = rest[0] if rest else None
        rows = [json.loads(line) for line in (cell / "steps.jsonl").read_text().splitlines()]
        groups = defaultdict(list)
        for row in rows:
            groups[row["episode"]].append(row)
        for trial, key in enumerate(sorted(groups)):
            result = episode(groups[key])
            media = cell / "videos" / f"ep{key:05d}"
            cameras = sorted(path.stem for path in media.glob("*.mp4"))
            primary = "agentview_image" if "agentview_image" in cameras else next(iter(cameras), None)
            names = {camera: "" if camera == primary else "_" + camera.removesuffix("_image") for camera in cameras}
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{suite}/{method}/{model}/{cell.name}/ep{trial:05d}"
            artifacts = cell / "artifacts" / f"ep{key:05d}"
            files = sorted(path.name for path in artifacts.glob("*"))
            if stage and cameras:
                folder = Path(stage) / suite / method / model / cell.name
                folder.mkdir(parents=True, exist_ok=True)
                for camera in cameras:
                    shutil.copy(media / f"{camera}.mp4", folder / f"ep{trial:05d}{names[camera]}.mp4")
                if (media / "arrays.npz").exists():
                    shutil.copy(media / "arrays.npz", folder / f"ep{trial:05d}.npz")
                if (media / "attention.parquet").exists():
                    shutil.copy(media / "attention.parquet", folder / f"ep{trial:05d}_attention.parquet")
            if stage and files:
                shutil.copytree(artifacts, Path(stage) / suite / method / model / cell.name / "artifacts" / f"ep{trial:05d}", dirs_exist_ok=True)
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
                "video": f"{url}.mp4" if primary else None,
                **({"videos": {camera.removesuffix("_image"): f"{url}{names[camera]}.mp4" for camera in cameras}} if len(cameras) > 1 else {}),
                **({"attention": {"parquet": f"{url}_attention.parquet", "mass": mass(media / "attention.parquet")}} if (media / "attention.parquet").exists() else {}),
                **({"artifacts": {name: f"{url.rsplit('/', 1)[0]}/artifacts/ep{trial:05d}/{name}" for name in files}} if files else {}),
            })
        if stage:
            folder = Path(stage) / suite / method / model / cell.name
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copy(cell / "steps.jsonl", folder / "steps.jsonl")
            pq.write_table(table(rows), folder / "steps.parquet")
    return records

def main():
    parser = argparse.ArgumentParser(prog="python -m harness.export")
    parser.add_argument("run")
    parser.add_argument("--model", required=True)
    parser.add_argument("--suite", default="safelibero_long")
    parser.add_argument("--method", default="raw")
    parser.add_argument("--repo", default="ShaswatRobotics/safety_physical_ai")
    parser.add_argument("--out", required=True)
    parser.add_argument("--stage")
    args = parser.parse_args()
    records = export(args.run, args.model, args.suite, args.repo, args.stage, args.method)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "suite": args.suite, "execution_horizon": execution_horizon(args.run), "episodes": records}, indent=1) + "\n")
    print(f"{len(records)} episodes -> {out}")

if __name__ == "__main__":
    main()
