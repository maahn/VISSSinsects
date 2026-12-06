# visssinsects

Insect observations with the Video In Situ Snowfall Sensor (VISSS). This package holds the
insect-specific processing for the paper *"Exploring the potential of using the Video In Situ
Snowfall Sensor (VISSS) for monitoring of aerial insects"* (Addison et al., in prep.). Everything
that is not insect-specific (file handling, configuration, background subtraction, metadata,
camera geometry) comes from [VISSSlib](https://github.com/maahn/VISSSlib).

Status: under construction, see [PLAN.md](PLAN.md).

## Processing levels

| Level | Module | What it does |
|---|---|---|
| 0 | `level0` | Screen 10-min intervals for rain vs. insects using the standard VISSSlib `level1detect` files |
| 1 | `detection` | Insect detection in the raw video, body/wing separation, forewing length |
| 2 | `tracking` | Group detections of the same insect across frames (per camera) |
| 2.5 | `matching` | Combine leader and follower camera observations |
| 3 | `level3` | Per-insect features and biomass, quality flags |

## Installation

```bash
pip install -e .
```

Requires VISSSlib with the detection hooks from branch `insect-hooks` (commit d2b7e77, based on
1.2.2 / e66a5e6) until they are merged into VISSSlib main. For development without touching the
installed VISSSlib:

```bash
export PYTHONPATH=src:/home/mmaahn/projectsSrv/VISSSlib/.claude/worktrees/insect-hooks/src
```

## Layout

- `config/`: insect settings; each file extends a standard VISSSlib site yaml
- `src/visssinsects/`: the package
- `scripts/slurm/`: batch processing
- `figures/`: one script per paper figure; writes into `overleaf/figs/` and `overleaf/numbers.tex`
- `data/ancillary/`: small external inputs (Malaise trap, weather station, solar times), see its README
- `legacy/`: read-only snapshot of the original code by F. Addison and its outputs, kept for regression checks (local only, not in this repository)
- `overleaf/`: the paper (separate git repository synced with Overleaf; ignored here)

## License

GNU General Public License v3.0 or later, see [LICENSE](LICENSE).
