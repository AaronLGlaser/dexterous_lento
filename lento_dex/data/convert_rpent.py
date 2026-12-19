"""Turn RPent --record-trajectory runs into SFT samples (one per planner decision).

Input: run directories (each has result.json and trajectories/<id>/planners.jsonl
with artifacts/ holding the PNG images). Only successful episodes are kept.
Output: <out>/samples.jsonl plus <out>/images/<run>/<payload>.png, with one
sample per decision in OpenAI chat format:

    {"id", "source", "run", "turn", "tools": [...],
     "messages": [{"role": "system", "content": str},
                  {"role": "user", "content": [{"type": "text", ...}, {"type": "image", "image": path}, ...]},
                  {"role": "assistant", "content": "", "tool_calls": [{"type": "function",
                       "function": {"name": "python", "arguments": {"code": ...}}}]}]}

The input is exactly what Lento saw (system prompt, full-feedback history
text, current images); the target is the single python cell. Standard library
only, so it runs with any python3 on the server.

Usage: python3 -m lento_dex.data.convert_rpent --source allegro_teacher --out DIR RUN_DIR [RUN_DIR ...]
       (or --glob 'teacher_runs/allegro_grasp_*')
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
import sys
from pathlib import Path


def _success(run: Path) -> bool:
    try:
        return bool(json.loads((run / "result.json").read_text()).get("environment_success"))
    except (OSError, ValueError):
        return False


def _tools(req: dict) -> list[dict]:
    out = []
    for t in req.get("model_request_parameters", {}).get("function_tools", []):
        out.append({"type": "function", "function": {
            "name": t["name"], "description": t.get("description") or "",
            "parameters": t.get("parameters_json_schema") or {}}})
    return out


def _code(resp: dict) -> str | None:
    calls = [p for p in resp.get("parts", []) if p.get("part_kind") == "tool-call"]
    if len(calls) != 1 or calls[0].get("tool_name") != "python":
        return None
    args = calls[0].get("args")
    if isinstance(args, str):
        args = json.loads(args)
    code = (args or {}).get("code")
    return code if isinstance(code, str) and code.strip() else None


def _dagger_labels(run: Path) -> dict[int, str] | None:
    """Planner turn (0-based) -> teacher label, from a DAgger run's teacher.jsonl."""
    try:
        lines = [json.loads(l) for l in (run / "teacher.jsonl").read_text().splitlines()]
    except (OSError, ValueError):
        return None
    return {x["n"] - 1: x for x in lines}


def convert_run(run: Path, source: str, out: Path, *, copy_images: bool = True, dagger: bool = False) -> list[dict]:
    files = sorted(run.glob("trajectories/*/planners.jsonl"))
    if len(files) != 1:
        return []
    labels = _dagger_labels(run) if dagger else None
    if dagger and labels is None:
        return []
    traj = files[0].parent
    img_dir = out / "images" / run.name
    samples = []
    for turn, line in enumerate(files[0].read_text().splitlines()):
        rec = json.loads(line)
        if rec.get("status") != "completed":
            continue
        req, resp = rec["request"]["data"], rec.get("response", {}).get("data", {})
        code = _code(resp)
        if code is None:
            continue
        if dagger:  # target = what the teacher would do in this state, not what was executed
            lab = labels.get(turn)
            if lab is None:
                continue
            if lab.get("executed") and lab["executed"].strip() != code.strip():
                raise ValueError(f"{run}: turn {turn} executed code does not match the recording")
            if not lab.get("label"):
                continue
            code = lab["label"]
        system, user = None, []
        msgs = req.get("messages", [])
        if len(msgs) != 1:  # stateless full-feedback mode: one self-contained request
            continue
        for part in msgs[0]["parts"]:
            kind = part.get("part_kind")
            if kind == "system-prompt":
                system = part["content"]
            elif kind == "user-prompt":
                content = part["content"]
                for item in content if isinstance(content, list) else [content]:
                    if isinstance(item, str):
                        user.append({"type": "text", "text": item})
                        continue
                    ref = (item.get("data") or {}).get("path")
                    if not ref:
                        raise ValueError(f"{run}: inline image without artifact path")
                    name = Path(ref).stem + ".png"
                    if copy_images:
                        img_dir.mkdir(parents=True, exist_ok=True)
                        dst = img_dir / name
                        if not dst.exists():
                            shutil.copyfile(traj / ref, dst)
                    user.append({"type": "image", "image": f"images/{run.name}/{name}"})
        if system is None or not user:
            continue
        samples.append({
            "id": f"{run.name}/{turn}", "source": source, "run": run.name, "turn": turn,
            "tools": _tools(req),
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
                    "name": "python", "arguments": {"code": code}}}]},
            ],
        })
    return samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--glob", action="append", default=[])
    ap.add_argument("--source", required=True, help="tag, e.g. allegro_teacher or libero_replay")
    ap.add_argument("--out", required=True)
    ap.add_argument("--append", action="store_true", help="append to an existing samples.jsonl")
    ap.add_argument("--no-images", action="store_true", help="dry run: count samples only")
    ap.add_argument("--dagger", action="store_true",
                    help="DAgger runs: targets from teacher.jsonl labels, failed episodes included")
    a = ap.parse_args()
    runs = [Path(r) for r in a.runs] + [Path(p) for g in a.glob for p in sorted(glob.glob(g))]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_ok = n_samples = 0
    mode = "a" if a.append else "w"
    with open(out / "samples.jsonl", mode) as f:
        for run in runs:
            if not run.is_dir() or not (a.dagger or _success(run)):
                continue
            try:
                samples = convert_run(run, a.source, out, copy_images=not a.no_images, dagger=a.dagger)
            except ValueError as e:
                print("skip:", e, file=sys.stderr)
                continue
            if not samples:
                continue
            n_ok += 1
            n_samples += len(samples)
            for s in samples:
                f.write(json.dumps(s) + "\n")
    print(f"{a.source}: {len(runs)} runs, {n_ok} successful with samples, {n_samples} samples", file=sys.stderr)


if __name__ == "__main__":
    main()
