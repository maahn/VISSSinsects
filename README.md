# visssinsects

Insect observations with the Video In Situ Snowfall Sensor (VISSS). This package holds the
insect-specific processing for the paper *"Exploring the potential of using the Video In Situ
Snowfall Sensor (VISSS) for monitoring of aerial insects"* (Addison et al., in prep.). Everything
that is not insect-specific (file handling, configuration, background subtraction, metadata,
camera geometry) comes from [VISSSlib](https://github.com/maahn/VISSSlib).

## Processing levels

| Level | Module | What it does |
|---|---|---|
| 1 | `detection` | Insect detection in the raw video, body/wing separation, forewing length |
| 2 | `tracking` | Group detections of the same insect across frames (per camera) |
| 2.5 | `matching` | Combine leader and follower camera observations |
| 3 | `level3` | Per-insect features and biomass, quality flags |

## Installation

```bash
pip install -e .
```

Requires [VISSSlib](https://github.com/maahn/VISSSlib) from its main branch, commit 99653a7 or later
(it contains the detection hooks used here).

## Layout

- `config/`: insect settings; each file extends a standard VISSSlib site yaml
- `src/visssinsects/`: the package
- `scripts/slurm/`: batch processing
- `figures/`: one script per paper figure; writes into `overleaf/figs/` and `overleaf/numbers.tex`
- `data/ancillary/`: small external inputs (Malaise trap, weather station, solar times), see its README
- `legacy/`: read-only snapshot of the original code by F. Addison and its outputs, kept for regression checks (local only, not in this repository)
- `overleaf/`: the paper (separate git repository synced with Overleaf; ignored here)
- `AI.md`: pipeline notes and analysis decisions

## Acknowledgements

The insect processing goes back to the original code by Freya I. Addison: the screening of
the videos, the detection of insects with the separation of body and wings, the grouping of
detections and the matching of the two cameras, the forewing length and dry mass of each
insect, and the comparison with the Malaise trap and the weather station. This package
reimplements her processing chain on top of VISSSlib and was checked against her results.

## License

GNU General Public License v3.0 or later, see [LICENSE](LICENSE).
