#!/usr/bin/env python3
"""Per-step summary of every rollout file in a run, printed as JSON to stdout.

Usage: python3 summarize.py ROLLOUTS_DIR > summary.json
Meant to run where the full run lives (e.g. on Perlmutter) so only the summary is copied.
"""
import json
import statistics
import sys
from pathlib import Path


def summarize_step(path):
    scores, errors, passes, lengths = [], 0, 0, []
    for line in path.open():
        r = json.loads(line)
        gts = r.get("gts") or {}
        ev = (gts.get("diagnostics") or {}).get("evaluation") or {}
        scores.append(r["score"])
        errors += gts.get("error") is not None
        passes += ev.get("status") == "pass"
        lengths.append(len(r["output"]))
    n = len(scores)
    return {
        "step": int(path.stem),
        "n": n,
        "mean": statistics.mean(scores),
        "max": max(scores),
        "min": min(scores),
        "error_rate": errors / n,
        "pass_rate": passes / n,
        "mean_len": statistics.mean(lengths),
    }


def main():
    files = sorted(Path(sys.argv[1]).glob("*.jsonl"), key=lambda p: int(p.stem))
    json.dump([summarize_step(f) for f in files], sys.stdout, separators=(",", ":"))


if __name__ == "__main__":
    main()
