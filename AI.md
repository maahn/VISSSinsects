# AI.md

Guidance for AI coding assistants working in this repository.

## What this is

`visssinsects` turns VISSS video (a dual-camera snowfall sensor, 140 fps) into insect
observations. It is a thin layer on top of VISSSlib (`/home/mmaahn/projectsSrv/VISSSlib`,
main branch, installed editable in the `py313` env). The campaign is the Leipzig floodplain
forest ("auwald"), 11 June to 9 October 2024; the paper is in `overleaf/`.

## Rules

- **Reuse VISSSlib** instead of copying it: `VISSSlib.files.FindFiles` for file names,
  `VISSSlib.tools` for settings and time handling, `VISSSlib.detection` for background
  subtraction and particle properties, `VISSSlib.matching` for camera geometry. Never copy a
  VISSSlib function into this repo; if a small generic hook is missing in VISSSlib, propose it.
- Settings: `visssinsects.config.readSettings("config/auwald_insects.yaml")`. Insect parameters
  live under `config.insects`. No hard-coded paths or thresholds in code. The comments in the
  yaml record why each value was chosen and what it was tested on; keep that up to date.
- Outputs go to `insects_v2/{level}` on `/projekt1`. Never write into the old
  `/projekt1/ag_maahn/data_obs_nobackup/auwald/insects/` tree or into `/home/faddison`.
- **The GitHub repository is public** (github.com/maahn/VISSSinsects, GPL-3.0-or-later).
- `legacy/` (local only, ignored by git, never commit it) is read-only reference material: the
  original code and its outputs. Use it to understand intent and to compare results, never
  import from it.
- `overleaf/` is a separate git repository synced with Overleaf. `git pull` before editing and
  do not push it without asking.
- Formatting: `black` (line length 88). Docstrings in numpy style. Tests: `pytest tests/`.

## Pipeline

`python -m visssinsects <command> config/auwald_insects.yaml YYYYMMDD[-YYYYMMDD]` with the
commands `detect`, `track`, `rotation`, `match`, `level3`, `quicklook`, `grouping`
(`bodywing` redoes the body/wing split from the stored crops, `listdetect` lists the videos
still to detect). Season runs: `scripts/reprocess.sh` (`reprocess` command), never one SLURM
job per day: all tasks go into one file task queue drained by VISSSlib workers (one job per
node, one task per CPU), detection with one task per video, the later steps with one per day,
step after step for all days.

- Files are assigned to days by their 10-min interval, not by directory (a video starting at
  23:59:59 belongs to the next day), so days can run in parallel. Day boundaries are not
  stitched.
- Camera alignment is fitted **daily** from the insects (`rotation`): the cameras moved during
  the 6-10 July gap and drift. With a fixed alignment about 40 % of the matches were lost.
  Rejected days must be refitted one after the other (`reprocess` does this after the
  parallel fit).
- OpenCV's KNN background subtraction samples randomly; `insects.randomSeed` makes detection
  reproducible (standard VISSSlib processing does not seed it).
- Hour-long rain videos take hours to detect; with one job per day most cores of a node
  stayed idle waiting for them.
- `calibration.slope` is in px/um: divide to get lengths from pixels.

## Analysis decisions (agreed with Max Maahn)

- Statistics use insects **seen by both cameras** in at least `minMatchedPairs` frames
  (`analysis.sample: matched`): their observation volume is known from the geometry. There is
  no blur limit, because the blur index depends on insect size.
- Usable time = both cameras observed and not drop-rich (`rain.denseDrops`); counts are
  normalised by usable time. In drop-rich intervals raindrops are chained into false tracks.
- **Day and night are analysed separately**: night counts are dominated by insects attracted
  to the VISSS backlight, which are also counted repeatedly.
- Rain is separated from insects by shape and persistence (round filter, isolated drops), not
  by blur.
- Weather station (crane) time stamps mark the end of the 10-min interval. It sits above the
  canopy: its wind and the onset of its rain are not those at the VISSS.
- Tracking uses frame gap, position and size (Hungarian assignment), no Kalman filter, because
  flight paths are random.
- Forewing length (FWL) and the dry mass from it are **weak measures**. The forewing line
  of the body/wing split follows legs or the abdomen (blind manual check), so the FWL is
  the median leg-free length over the frames (8 px opening) divided by a factor calibrated
  on 32 manually measured insects (`insects.level3.legFree`). The median agrees best with
  the manual FWL; upper percentiles and the maximum pick leg pieces and blur. The body
  length uses the 90th percentile.
- Spearman correlations; binned medians instead of linear fits on non-linear relations.
- Daily rates are autocorrelated: the bands of the diel cycles are moving-block bootstrap intervals
  of whole days (`analysis.bootstrap`), not standard errors.
- p values of correlations between daily or weekly series use an effective number of pairs
  (`analysis.spearmanSeries`, Pyper and Peterman 1998), because the series are autocorrelated.

## Paper

- Numbers in the text are macros written by `figures/*.py` and collected by
  `figures/make_numbers.py` into `overleaf/numbers.tex`; do not type numbers by hand.
- Write "weather station", not "gauge". Qualify rates and events ("insect rate", "rain rate",
  "rain event", "sampling rate").
- The Malaise comparison gives an effective sampling rate of the trap, never an air flow or
  wind speed: insects are not air tracers.
- Notes to the authors are visible in the PDF (`\claude`, `\open`), not `%` comments.
