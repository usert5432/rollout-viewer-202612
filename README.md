# Rollout Viewer

Static web page for reading LLM training rollouts (circuit sizing, GRPO) from a good and a bad run.
Served by GitHub Pages; no build step.

## Data

- `data/runs.json` – runs and which steps are included (every 10th step, plus first and last)
- `data/meta.json` – run labels and tiers (good / bad), edited by hand
- `data/<run>/summary.json` – per-step stats for **every** training step (charts)
- `data/<run>/prompts.json` – unique prompts
- `data/<run>/steps/<step>.json` – rollouts of one step (prompt, reasoning, answer, score, error, measurements)

## Rebuilding the data

```sh
# per-step summary, run where the full run lives (only reads files)
ssh perlmutter "python3 - <ROLLOUTS_DIR>" < scripts/summarize.py > data/<run>/summary.json

# copy the selected <step>.jsonl files into SRC/<run>/, then
python3 scripts/extract.py SRC data
```

## Local preview

```sh
python3 -m http.server 8765
```
