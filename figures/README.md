# Paper figures

One script per figure. Each script

- is run as `python figures/<name>.py config/auwald_insects.yaml` (with `PYTHONPATH=src:<VISSSlib insect-hooks>/src`),
- reads the data only through `visssinsects.analysis` (`loadSeason`, `intervalCounts`, `dielCycle`, `periodTotals`,
  `dailyTable`, `rainEvents`, `rainComposite`) and `visssinsects.ancillary`; it does no own normalisation that is not
  in `analysis` (add a function there instead, with a test),
- writes `overleaf/figs/<name>.pdf` and `.png` (300 dpi), and the numbers quoted in the text as LaTeX macros to
  `figures/numbers/<name>.tex` (`\newcommand{\nDielPeakNight}{410}` etc.; `make_numbers.py` concatenates them into
  `overleaf/numbers.tex`),
- takes no hard-coded paths or thresholds except plot styling; analysis parameters live in `config.insects.analysis`.

Common choices (PLAN.md 4g):

- Sample `level3` (>= 7 frames, any blur) for counts; `sharp` wherever FWL, biomass or body length is used.
- Rates are insects per observed hour (usable = both cameras observed).
- **Day and night separately.** Night counts are dominated by insects attracted by the VISSS backlight. Meteorology,
  Malaise and rain use daytime rates (`when="day"`); night only as sensitivity (numbers, not extra panels unless noted).
- Time of day in local mean solar time (`solar_hour`); UTC for dates.
- Spearman rho with p in the panels for correlations; no linear fits on non-linear relations (binned medians with
  interquartile range instead).
- Colour-blind safe colours, equal panel heights, axis labels with units.

## Figures

| script | content |
|---|---|
| `diel_cycle.py` | (a) insects per hour vs local solar time (1 h bins, mean +- SE over days, log y) for `level3` and `sharp`; night shaded with the range of sunrise/sunset over the season (band, not average); solar noon = 12. (b) share of sharp insects per hour. |
| `diel_size.py` | size-resolved diel cycle, `sharp` sample, 2 h bins: (a) biomass classes, (b) body length classes, each class normalised by its own 24 h mean; equal panel heights; class n in the legend; classes chosen so that each holds >= 500 insects. |
| `meteorology.py` | daytime rate vs weather. Daily: T_max, T_mean, RH, rain hours, wind (above canopy, say so) with binned medians + IQR and Spearman rho/p. Interval scale: daytime rate vs interval temperature, stratified by time of day (morning / midday / afternoon). Night as numbers only. |
| `rain_composite.py` | daytime rain events: insect rate relative to the event's pre-onset baseline (-60 to -10 min) vs lag (-60 to +180 min) per class light/moderate/heavy (mean +- SE over events), lower panel: number of events with a usable interval per lag and the fraction raining. Event counts and durations as numbers. |
| `malaise.py` | per Malaise sample: VISSS daytime rate (level3 count per h, sharp FWL biomass per h) vs Malaise biomass per h; (a) time series, (b) scatter log-log with Spearman rho; coverage of each sample as numbers. |
| `malaise_hourly.py` | the hourly Malaise samples 11-14 June vs VISSS rate in the same hours (all hours, day and night marked). |
| `climate.py` | season overview: daily T min/mean/max, daily rain, VISSS data coverage per day (usable fraction, and rain-flag share); the gaps cluster in rain. |
| `blur_limit.py` | counts vs blur limit (none, 10, 30, 100): season totals and diel cycle per limit, plus a panel of example crops per blur class (use `visssinsects.quicklooks` helpers to read crops). |
