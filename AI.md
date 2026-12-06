# AI.md

Guidance for AI coding assistants working in this repository.

## What this is

`visssinsects` turns VISSS video (a dual-camera snowfall sensor) into insect observations.
It is a thin layer on top of VISSSlib (`/home/mmaahn/projectsSrv/VISSSlib`, installed editable in the
`py313` env). Read [PLAN.md](PLAN.md) first; it records the agreed decisions.

## Rules

- **Reuse VISSSlib** instead of copying it: `VISSSlib.files.FindFiles` for file names, `VISSSlib.tools`
  for settings and time handling, `VISSSlib.detection` for background subtraction and particle
  properties, `VISSSlib.matching` for camera geometry. Never copy a VISSSlib function into this repo;
  if a small generic hook is missing in VISSSlib, propose it instead.
- Settings: `visssinsects.config.readSettings("config/auwald_insects.yaml")`. Insect parameters live
  under `config.insects`. No hard-coded paths or thresholds in code.
- Outputs go to `insects_v2/{level}` on `/projekt1`. Never write into the old
  `/projekt1/ag_maahn/data_obs_nobackup/auwald/insects/` tree or into `/home/faddison`.
- `legacy/` (local only, ignored by git) is read-only reference material: the original code (with known bugs, see PLAN.md §2)
  and its outputs. Use it to understand intent and to compare results, never import from it.
- `overleaf/` is a separate git repository synced with Overleaf. Do not push it without asking.
- Formatting: `black` (line length 88). Docstrings in numpy style. Tests: `pytest tests/`.
