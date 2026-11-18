# VISSS insects: pipeline changes and status

Insect observations from the VISSS (two cameras, 140 fps) at the Leipzig floodplain forest,
June–October 2024. The original analysis code was replaced by the package `visssinsects`,
built on VISSSlib. This note covers what was found in the old code, how many insects the
new pipeline finds, and the recent changes to the size measurement (forewing length, FWL).

## Number of insects: old code → new pipeline

| | Old code | New pipeline |
|---|---|---|
| Insects counted | 10,634 (the old paper said 21,268 because of double counting) | 577,601 |
| Seen in ≥ 7 frames | 6,122 | 323,963 |
| Seen by both cameras | 1,575 | 48,421 |
| In focus (≥ 7 frames) | – | 29,154, of which 79 % seen by both cameras |
| Data used | 1,846 ten-minute intervals, 111 days | 15,415 ten-minute intervals (2,569 h), all videos |

About 91 % of the insects are seen at night, when they are attracted by the camera's backlight.

## Bugs found

**In the old code:**
- Insects seen by only one camera were counted twice.
- Insects seen only by the leader camera were never counted, and intervals with a file from
  only one camera were skipped.
- 422 insects got a made-up dry mass of 1.0 mg (from exp(0)); the leader-camera dry mass was
  always missing; body and wing length were swapped.
- Tracking compared four different features with t-tests.
- Matching paired many insects with many, without checking positions.
- The paper and the code disagree on the rain threshold, the ≥ 7-frame rule and the
  observation volume.
- 16 flaws in the body/wing split, including a crash and copy-paste errors. After fixing
  them, insects without an FWL dropped from 23.8 % to 17 %.
- Two different detection versions were used, and the background subtraction was not
  reproducible (unseeded).
- An 8×12 erosion cut off legs and wings.
- The paper says 15 px ≈ 0.765 mm; correct is 0.88 mm.

**In the new pipeline (all fixed):**
- Image crops were missing because of a VISSSlib default.
- `--force` was ignored by the detection step.
- Files at midnight were processed by two days.
- Days without data crashed.
- Dmax and area had the wrong unit.
- Body lengths reached up to 18 m.
- The maximum FWL was dominated by outliers.
- The in-mask test of the FWL line only looked at the part inside the image.
- A config entry that is not a path crashed the loader.
- The camera alignment used for matching came from June only. The cameras were moved during the
  7–9 July gap and drifted afterwards, so from July on about 40 % of the in-focus insects seen by
  both cameras were not matched and were counted twice. The alignment is now fitted for every day
  from the insects themselves (vertical offset 58 px in June, 47 px after the gap, 36 px in
  September).
- Matching was strictly one-to-one: an insect leaving one camera's image and coming back produced
  several tracks there, and only one was matched. Such pieces are now joined.
- Effect of these two fixes: 395,934 → 385,805 insects, in-focus insects 24,235 → 20,155,
  matched insects 23,517 → 30,556; weekly Malaise dry-mass correlation 0.70 → 0.80.
- 3,442 camera files (about 10 %) had no video, mostly insect-rich nights and rain. The videos were
  recovered; the standard detection had written "broken" placeholders for them and was rerun, then the
  whole insect pipeline. Observed time 2,400 → 2,569 h; insects (≥ 7 frames) 210,746 → 323,963;
  night/day ratio 11.1 → 15.9; daytime results and the Malaise correlation (0.80) unchanged.
- With all rain files present, the heavy-rain screening skips 7 % of the intervals, including 73 % of
  those with light gauge rain, so the response to rain still cannot be studied (open decision).

## Size measurement (FWL)

FWL is measured in every frame from a split of the insect into body and wing; dry mass is
derived from FWL. Two changes were evaluated.

### 1. Per-insect FWL: 90th percentile instead of maximum (adopted)

| Statistic | Leader/follower agreement | FWL growth, 3–5 → ≥ 51 frames | FWL > 0.8 × Dmax | Weekly Malaise ρ (dry mass) |
|---|---|---|---|---|
| Maximum (old) | 21 % median deviation | +48 % | 5.2 % of insects | 0.79 |
| 90th percentile (new) | 17 % median deviation | +22 % | 0.1 % of insects | 0.70 |

The maximum grows with the number of frames and picks up outliers; the 90th percentile is
more stable and agrees better between the cameras. The Malaise correlation was not used to
choose the statistic.

Effect on the results:
- Median FWL of sharp insects falls from 2.2 to 1.8 mm, median dry mass from 0.41 to 0.28 mg.
- Weekly correlation of the daytime dry mass with the Malaise trap: ρ = 0.70 (p = 0.002); 0.80 after the matching fixes listed under "Bugs found".
- The smallest body-length class (< 2 mm) still peaks in the afternoon. The smallest
  dry-mass class (< 0.2 mg) now peaks at night, with a secondary afternoon peak.

### 2. Geometric check of the FWL line (implemented, switched off)

The check accepts a forewing line only if all of these hold:
- at least 90 % of the line lies on the insect;
- the line starts at most 2 px from the body;
- the wing is at least 3 px wide along the outer half of the line;
- the tip is far enough from the body.

Tested on 842 insects seen in focus by both cameras, on 12 days spread over the season:

| | Without check | With check |
|---|---|---|
| Frames with an FWL | 61 % | 16 % |
| Insects with an FWL in both cameras | 99 % | 60 % |
| Agreement between cameras (ρ) | 0.72 | 0.58 |
| Cameras within 20 % of each other | 58 % | 42 % |
| Median FWL | 1.77 mm | 1.45 mm |

The check removes most lines, and the remaining ones agree less between the cameras. The
cause is the body/wing split itself: what it labels "wing" is mostly legs, antennae and the
blurred edge of the body. A check on the line cannot fix that, so the check is off in the
config (`insects.detection.fwlLineCheck.enabled: false`).

**Consequence:** FWL, and the dry mass derived from it, are weak measures. The best evidence
for them is the agreement between the two cameras (ρ ≈ 0.7) and the match with the Malaise
dry mass (ρ = 0.80 after the matching fixes).

## Code changes

**`src/visssinsects/level3.py`**
- `lengthStatistic(values, quantile)`: reduces the per-frame values to one number; a
  quantile of 1 gives the maximum (old behaviour).
- `validLengths(detections, config)`: drops body lengths and FWLs longer than the Dmax of
  their frame, and FWLs of 25 mm or more.
- `insectFeatures` uses both; FWL and body length are the quantile from
  `config.insects.level3.lengthQuantile`. New output column `n_FWL` (frames with a valid FWL).
- Dmax and area are converted to mm correctly.
- `insectTable` split into `insectGroups` (each insect's detections per camera), `dayFiles`
  (match and track files of a day) and the table itself. Output verified identical on
  16 June (4,095 insects).

**`src/visssinsects/bodywing.py`**
- `bodyWingGeometry` returns the shapes of the body/wing split (body outline, ellipse axes,
  wing mask, FWL line); `bodyWingFeatures` wraps it, so the pipeline and the method figure
  share one implementation. Values are unchanged.
- `_forewing` replaced by `_forewingLine`, which also returns the line end points.
- The optional line check: `lineMetrics` and `checkFWLLine`. Unlike the old in-mask test,
  it samples the whole line, including parts outside the image.

**`src/visssinsects/detection.py`**
- Reads `insects.detection.fwlLineCheck` from the config, with an `enabled` switch.

**`config/auwald_insects.yaml`**
- `level3.lengthQuantile: 0.9` and `detection.fwlLineCheck` (disabled), each with its
  evaluation result in the comment.

**Scripts**
- `scripts/fwl_quantile.py`: FWL at the 50, 75 and 90 % quantiles and the maximum for every
  insect of the season; `--analyse` prints the comparison.
- `scripts/fwl_check_eval.py`: FWL with and without the line check, recomputed from the
  stored images.
- Results in `insects_v2/eval_fwl_quantile/`.

**Tests**
- `test_level3.py`: tests for `lengthStatistic` and the quantile; existing tests set the
  maximum explicitly.
- `test_bodywing.py`: four tests for the line check (wing accepted; leg, outside-image and
  margin lines rejected).
- All 105 tests pass.

**Figures and paper**
- `figures/method.py` draws the method figure; the example insect is set in the config.
- `figures/processing.py` writes the quantile as a text macro, so the paper follows the config.
- All figures and `numbers.tex` regenerated; methods and discussion updated for the
  90th percentile.

## Open points
- The paper does not yet state plainly that FWL and dry mass are weak measures.
- The line check would need a season rerun from detection (about 3 h) to take effect; given
  the evaluation, this is not planned.
