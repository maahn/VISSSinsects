# Paper figures

One script per figure. Each script

- is run as `python figures/<name>.py config/auwald_insects.yaml` (with `PYTHONPATH=src` and VISSSlib from its main branch installed),
- reads the data only through `visssinsects.analysis` (`loadSeason`, `intervalCounts`, `dielCycle`, `periodTotals`,
  `dailyTable`, `rainEvents`, `rainComposite`) and `visssinsects.ancillary`; it does no own normalisation that is not
  in `analysis` (add a function there instead, with a test),
- writes `overleaf/figs/<name>.pdf` and `.png` (300 dpi), and the numbers quoted in the text as LaTeX macros to
  `figures/numbers/<name>.tex` (`\newcommand{\nDielPeakNight}{410}` etc.; `make_numbers.py` concatenates them into
  `overleaf/numbers.tex`),
- takes no hard-coded paths or thresholds except plot styling; analysis parameters live in `config.insects.analysis`.

Common choices (see also `AI.md`):

- One sample for all statistics, `config.insects.analysis.sample` (`matched`: seen by both cameras).
- Rates are insects per observed hour (usable = both cameras observed, not drop-rich).
- **Day and night separately.** Night counts are dominated by insects attracted by the VISSS backlight. Meteorology,
  Malaise and rain use daytime rates (`when="day"`); night only as sensitivity (numbers, not extra panels unless noted).
- Time of day in local mean solar time (`solar_hour`); UTC for dates.
- Spearman rho with p in the panels for correlations; no linear fits on non-linear relations (binned medians with
  interquartile range instead).
- Colour-blind safe colours, equal panel heights, axis labels with units.

## Figures

| script | content |
|---|---|
| `diel_cycle.py` | sharp insects per hour vs local solar time (1 h bins, mean over days with block-bootstrap interval, log y); night shaded with the range of sunrise/sunset over the season (band, not average); solar noon = 12. Macros for the factor that blurred insects would add. |
| `diel_size.py` | size-resolved diel cycle, `sharp` sample, 2 h bins: (a) biomass classes, (b) body length classes, each class normalised by its own 24 h mean; equal panel heights; class n in the legend; classes chosen so that each holds >= 500 insects. |
| `meteorology.py` | daytime rate vs weather. Daily: T_max, T_mean, RH, rain hours, wind (above canopy, say so) with binned medians + IQR and Spearman rho/p. Interval scale: daytime rate vs interval temperature, stratified by time of day (morning / midday / afternoon). Night as numbers only. |
| `rain_composite.py` | daytime rain events: insect rate relative to the event's pre-onset baseline (-60 to -10 min) vs lag (-60 to +180 min) per class light/moderate/heavy (mean +- SE over events), lower panel: number of events with a usable interval per lag and the fraction raining. Event counts and durations as numbers. |
| `malaise.py` | per Malaise sample: VISSS daytime rate (count per h, FWL biomass per h) vs Malaise biomass per h; (a) time series, (b) scatter log-log with Spearman rho; coverage of each sample as numbers. |
| `malaise_hourly.py` | the hourly Malaise samples 11-14 June vs VISSS rate in the same hours (all hours, day and night marked). |
| `climate.py` | season overview: daily T min/mean/max, daily rain, VISSS data coverage per day (usable fraction, and rain-flag share); the gaps cluster in rain. |
| `calibration.py` | FWL calibration with the manual measurements (`insects.ancillary.fwlManual`, data/manual): (a) median leg-free length / `legFree.toFWL` vs manual FWL per insect, (b) leg-free length of each frame / manual FWL (each insect weighted equally) with the factor. Reads the Level 2 track files directly (per-frame values) and warns if the median differs from Level 3 or the calibrated factor from `toFWL`. |
