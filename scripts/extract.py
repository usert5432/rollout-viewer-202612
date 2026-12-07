#!/usr/bin/env python3
"""Shrink raw rollout .jsonl files into small JSON files for the web viewer.

Usage: python3 scripts/extract.py SRC_DIR OUT_DIR
  SRC_DIR has one folder per run (e.g. good_run6/, bad_run5/) of <step>.jsonl files.
  OUT_DIR gets, per run, <run>/prompts.json and <run>/steps/<step>.json,
  plus runs.json (the list of runs and their steps).
"""
import json
import math
import sys
from pathlib import Path

THINK_END = "</think>"


def split_output(output):
    """Split model output into (reasoning, answer)."""
    if THINK_END in output:
        reasoning, answer = output.split(THINK_END, 1)
        return reasoning.strip(), answer.strip()
    return "", output.strip()


def small_eval(gts):
    """Keep status and measurements; drop simulation decks and logs."""
    diag = gts.get("diagnostics") or {}
    ev = diag.get("evaluation") or {}
    tests = {}
    for name, t in (ev.get("tests") or {}).items():
        tests[name] = {"status": t.get("status"), "measurements": t.get("measurements")}
    return {
        "task": diag.get("task"),
        "status": ev.get("status"),
        "tests": tests,
        "missing": diag.get("missing") or [],
        "unknown": diag.get("unknown") or [],
        "bad": diag.get("bad") or [],
    }


def extract_rollout(r, prompt_id):
    reasoning, answer = split_output(r["output"])
    gts = r.get("gts") or {}
    return {
        "step": r["step"],
        "uid": r["uid"],
        "score": r["score"],
        "prompt": prompt_id,
        "reasoning": reasoning,
        "answer": answer,
        "error": gts.get("error"),
        "terms": gts.get("terms"),
        "eval": small_eval(gts),
    }


def finite(x):
    """Replace NaN/Infinity (not valid JSON for browsers) with None."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [finite(v) for v in x]
    return x


def write_json(path, data):
    path.write_text(json.dumps(finite(data), separators=(",", ":"), allow_nan=False))


def extract_run(run_dir, out_dir):
    """Write one JSON file per step; prompts are stored once in prompts.json."""
    prompts, prompt_ids, steps = [], {}, []
    (out_dir / "steps").mkdir(parents=True, exist_ok=True)
    for f in sorted(run_dir.glob("*.jsonl"), key=lambda p: int(p.stem)):
        rollouts = []
        for line in f.open():
            r = json.loads(line)
            if r["input"] not in prompt_ids:
                prompt_ids[r["input"]] = len(prompts)
                prompts.append(r["input"])
            rollouts.append(extract_rollout(r, prompt_ids[r["input"]]))
        step = int(f.stem)
        write_json(out_dir / "steps" / f"{step}.json", rollouts)
        steps.append(step)
    write_json(out_dir / "prompts.json", prompts)
    return steps, len(prompts)


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for run_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        steps, n_prompts = extract_run(run_dir, out / run_dir.name)
        runs.append({"name": run_dir.name, "steps": steps})
        size = sum(f.stat().st_size for f in (out / run_dir.name).rglob("*.json"))
        print(f"{run_dir.name}: {len(steps)} steps, {n_prompts} prompts, {size / 1e6:.1f} MB")
    write_json(out / "runs.json", runs)


if __name__ == "__main__":
    main()
