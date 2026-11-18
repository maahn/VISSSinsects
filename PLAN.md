# VISSS insects: plan for code clean-up and paper completion

Status: proposal, 2026-11-12. Nothing has been changed yet.
Reference for intent: `overleaf/plos_latex_template.tex` (PLOS draft, F. Addison et al.).

---

## 1. What exists

### Paper (`overleaf/`)
- Full draft: intro, methods (Levels 0, 1, 2, 2.5, 3), results (diel cycle, meteorology, rain, biomass vs. Malaise), conclusions.
- **49 open review comments** (Ronny, Roel, Heike, Moritz, Max) as `\ovc{open}` todonotes, plus 4 `XXX` placeholders.
- Acknowledgements are empty. There is no data/code availability statement, which PLOS requires.
- Figures are loose PNGs, some of them screenshots. **No script on the server produces any final paper figure.**
  `Diel_Cycle_*`, `NormBiomass_2Hourly_*`, `Spearman_Multi_Wind`, `Weekly_AllSeries_LogY`, `Weekly_ScatterLine_*`
  and the rain table were most likely made on the author's laptop. Their code is lost.

### Code (`/home/faddison/frezjup`, ~100 notebooks plus scripts, partly duplicated in `Final/` and `LeipzigVISSSInsectID/`)
Documented run order (`Final/InsectId.txt`): MeteorLimits → detectionlv2 → Grouping → detectionlv3. The real chain behind the current numbers:

| Paper level | Code actually used | Input → output |
|---|---|---|
| L0 rain/insect screening | `MeteorLimits_Auwald.ipynb` | standard `visss_1.0/level1detect` → `auwald_level0_insects_datetime.csv` |
| L1 insect detection + body/wing split | `detectionNewBodyPart.py` (forked `VISSSlib.detection`), driven by `detectionlv2Auwald.ipynb` / `pidetecAuwald.py` | raw video → `insects/data_level1detect` (Nov 2024), `insects/data_level2detect` (Mar 2025, adds FWL, body length, …) |
| L2 tracking + L2.5 matching + L3 features | `Auwald_Biomass.ipynb` (Mar 2026); `Untitled7.ipynb` → `level1group.nc` | `data_level2detect` → `Insect_Features.nc` (10 634 groups) |
| Figures and statistics | missing | `Insect_Features.nc` + weather + Malaise |

- Built on a **forked VISSSlib from Jan 2024** (`frezjupy/VISSSlib` @ ebd8314/107401b). It also carries modified copies
  `detectionNew*.py`, `metadataNew.py`, `toolsNew.py`, `matchingNew.py`, `analysisNew.py`, … (~14.6k lines,
  mostly duplicated VISSSlib). Current VISSSlib has moved on a lot (config-driven detection, new matching).
- Hard-coded paths, `sys.path` hacks, `importlib.reload`, and joblib misuse (`delayed(f(x))` runs serially).

### Data (`/projekt1/ag_maahn/data_obs_nobackup/auwald/insects`)
- Raw video: `/projekt1/ag_maahn/data_obs/auwald/visss/level0`, ~103 GB, 2024-06-11 to 2024-10-09. **Full reprocessing is feasible.**
- Standard snow processing: `visss_1.0` and `visss_1.2/level1detect` (used by L0).
- Ancillary data: Malaise biomass `data_biomass_17102024.csv` (includes hourly samples 11 to 14 June),
  crane weather `180927-upls-31_KranWetter_*.xlsx`, solar times, Hyytiälä temperatures.

## 2. Problems that change the paper's numbers

These come from reading `Auwald_Biomass.ipynb` and checking `Insect_Features.nc`:

1. **Double counting.** The "unmatched" loop runs over *all* follower groups, including groups already counted as
   matched. The paper's "18118 unmatched vs. 3150 matched" is exactly 2× the file's 9059/1575. Every count in the
   rain table (Table 2) is even, which points to the same problem.
2. **Leader-only insects are never counted.** Inside the both-cameras branch the code sets `cam = "f"` unconditionally.
   10-min intervals with only one camera file are skipped entirely.
3. **Fabricated biomass.** If no valid FWL exists, `exp(0)` gives **1.0 mg** (422 groups). "Estimated (L) Biomass"
   for unmatched insects is always NaN (`log10(-0.761)`). There is also a swap bug for body length vs. wing length.
4. **Tracking (L2).** `ttest_ind` compares 4-vectors of *different* features (aspect ratio, area, blur, pixMax) as if
   they were samples. This is statistically meaningless, and the paper describes it as the method.
5. **Matching (L2.5).** Any frame within half a frame period counts as a match. Matching is many-to-many and uses no
   position check, although the paper says position is used.
6. **Paper vs. code inconsistencies.** L0 threshold: the paper says "video > 1 MB", the code uses level1detect nc
   > 10 MB. Level 3 "≥ 7 frames" is not applied in `Insect_Features.nc` (min = 1 frame). Observation volume:
   the text says 75.2×60.1×60.1 mm, the table says 75.2×75.2×60.1 mm.

→ All quantitative results must be regenerated. The qualitative story (diel cycle, temperature dependence,
rain suppression, phenology similar to Malaise) may well survive, but we have to check.

## 3. Target: a clean, separate repository that reuses VISSSlib

The code stays out of VISSSlib, as you asked, but depends on it: a pinned current VISSSlib commit, not a fork.

```
VISSSinsects2/                 (git init here)
├── pyproject.toml             # package "visssinsects", depends on VISSSlib @ <pinned commit>
├── README.md, AI.md
├── config/
│   └── auwald_insects.yaml    # includes VISSS_config/auwald_v1.yaml + insect section + new output paths
├── src/visssinsects/
│   ├── level0.py      # screen 10-min intervals from standard VISSSlib level1detect (rules from MeteorLimits)
│   ├── detection.py   # insect contours (merge, border particles) + body/wing split, FWL; reuses VISSSlib.detection
│   ├── tracking.py    # L2 per-camera grouping
│   ├── matching.py    # L2.5 leader/follower, reuses VISSSlib.matching geometry (calc_L_z, probability)
│   ├── level3.py      # per-insect product: size, body length, FWL, biomass (Mazon 2020), quality flags
│   ├── ancillary.py   # weather station, Malaise, solar time readers
│   ├── analysis.py    # diel / weekly / rain-composite / correlation aggregations
│   └── __main__.py    # CLI: python -m visssinsects level0|detect|track|match|level3 settings.yaml CASE
├── scripts/slurm/             # batch processing on the cluster
├── figures/                   # one script per paper figure + make_numbers.py → overleaf/numbers.tex
├── data/ancillary/            # small inputs (Malaise csv, weather, solar times) with provenance README
├── legacy/                    # read-only snapshot of the old .py modules + code-only notebooks (no outputs), for reference
├── tests/
└── overleaf/                  # paper (unchanged location)
```

Principles:
- **Maximum reuse of VISSSlib**: file naming (`files.FindFiles`), config, metaEvents/metaFrames, background subtraction,
  training frames, netCDF writing, matching geometry. Only insect-specific logic lives here.
- In-text numbers come from generated `\newcommand` macros (`numbers.tex`), so text and data cannot drift apart again.
- New output tree `/projekt1/ag_maahn/data_obs_nobackup/auwald/insects_v2/{level}`. The old data stays untouched for comparison.
- `make all` = level0 → … → level3 → figures, which gives a fully reproducible chain.

## 4. Work phases

**P0 Setup (me).** git init, skeleton, ancillary data with provenance, legacy snapshot, environment pinned to a VISSSlib commit.

**P1 Design spike (me).** Decide how to plug insect detection into current `VISSSlib.detection`:
subclassing `detectedParticles`/`singleParticle` if possible, otherwise **one minimal, generic hook in VISSSlib**
(e.g. an injectable particle class / mask post-processor) on a branch. Then write precise module specs.

**P2 Port (Sonnet agents, one module each; I review every diff).**
- a) `level0.py` + `ancillary.py` (independent, in parallel)
- b) `detection.py` (body/wing split ≈ 700 lines in the fork, the largest piece)
- c) `tracking.py` + `matching.py`
- d) `level3.py`

Port faithfully first. Then fix each bug from §2 in **its own commit, with before/after numbers**.

**P3 Verification (me + agent).**
- Run new L1 on ~20 sample intervals and compare with the existing `data_level2detect`
  (counts, area/FWL distributions; bit-identical is not expected because VISSSlib changed).
- Validate tracking/matching on the author's case-study intervals (`casestudies_data` in `detectionlv2Auwald`) and
  the manual checks (`match_manual*.ipynb`).
- Unit tests on small cut-outs.

**P4 Reprocess (SLURM / ptq).** Auwald 2024-06-11 to 10-09.

**P5 Figures and numbers (Sonnet agents, one per figure, in parallel).** Rebuild all figures from L3 + ancillary data,
with the reviewers' requests built in:
- diel cycle in local solar time with SE
- size-resolved diel cycle with equal panel heights
- meteorology: non-linear/binned fits with ρ in the panels, stratified by time of day, wind discussed as above-canopy only
- rain composite as a **figure** instead of Table 2, with defined light/medium/heavy classes and event durations
- weekly VISSS vs. Malaise with regression
- climate diagram
- hourly Malaise vs. VISSS for 11 to 14 June
- clean method figure replacing the blurry Fig. 3
- share of sharp (L3-quality) vs. blurry detections

**P6 Paper (me).**
- Update methods to the code as it really is: tracking, matching, L0 thresholds, quality criteria.
- Rewrite results from `numbers.tex`.
- Add results to the abstract.
- Add an intro paragraph on radar/other sensors and the motivation for size-resolved diel cycles.
- Add a limitations discussion (sampling geometry, taxa excluded, re-counting).
- Fill the XXX placeholders.
- Add data/code availability, acknowledgements, and Lina v. Wedel's role.
- Resolve all 49 `\ovc` comments; keep a list of how each was handled for the co-authors.

Division of labour: I do the architecture, specs, reviews, verification, statistics choices and all paper text.
Sonnet agents do the mechanical porting and the per-figure plotting scripts.

## 4b. Detection design (result of the P1 spike)

Current `VISSSlib.detection`: `detectParticles()` → `detectedParticles.update()` (background subtraction → fgMask →
contours) → `add()` (border check, optional Canny, quality filters) → `singleParticle(...)` → `collectResults()`.

What the fork changed, and where it goes now:

| Fork change | New home |
|---|---|
| Contour step: `open(fgMask, ellipse 2×2)` → merge contours < 10 px apart → optional Canny → `erode(ellipse 8×12)` (in the fork the first two morphology calls are dead code, because each starts again from `fgMask`) | `InsectParticles.findContours()` override |
| Border rejection with 1 px margin, tested on the *raw* contour (`cnt0`). The zip of raw and processed contour lists can pair the wrong contours | VISSSlib config flag; keep rejecting for the faithful port, decide later (the paper claims border insects are kept) |
| Canny `threshold2` 35 instead of 25 | VISSSlib config key |
| Parameters `blurSigma=1`, `minDmax=15`, `minBlur=3`, `minArea=0`, `backSubKW={dist2Threshold: 75, detectShadows: False, history: 100}` | `config/auwald_insects.yaml` (`level1detect` overrides) |
| Body/wing split (~700 lines inside the main loop; works only on `particleBoxCropped`, `particleBoxMask`, `cnt`) → `angle_body, FWL, FWL_angle, area_wings, body_length, body_width, body_area` | pure function `visssinsects.bodywing.bodyWingFeatures(...)`, called from `InsectParticle(singleParticle)` before `dropImages()` |
| Extra output variables | `InsectParticles.collectResults()` = `super()` + insect variables |

Generic hooks needed in VISSSlib (small, on a branch, default behaviour unchanged):
1. `detectParticles(..., particlesClass=detectedParticles)`.
2. `detectedParticles.singleParticleClass = singleParticle` (class attribute used in `add()`).
3. Move the contour finding out of `update()` into an overridable `detectedParticles.findContours(fgMask)`.
4. Config keys `level1detect.rejectBorderParticles` (default True) and `level1detect.cannyThreshold2` (default 25).

Regression gate: on ~20 intervals from the old `auwald_level0_insects_datetime.csv` (several days and times of day,
including the author's case studies), compare new vs. old `data_level2detect`: particle counts per interval, and the
distributions of Dmax, area, FWL and body length. Bit-identical results are not expected (the VISSSlib background
subtraction and filters changed since 2024). Differences must be small or explained.

## 4c. Detection port: result (2026-11-12)

- Faithful port committed (`detection.py`, `bodywing.py`). On 27 camera runs from 20 intervals it finds 96 % of
  the particles in the old `data_level2detect` again, and median Dmax, area, body length and FWL agree within 0–1 %
  (FWL spread 0.92–1.19). Runtime: median 12 s, nights up to ~3 min per 10-min file.
- The old chain used **two different detection versions**: `data_level1detect` came from `detectionNew.py`
  (minContrast 20, other morphology), grouping selected frames from it, and `data_level2detect` (body/wing,
  minContrast 50) was computed only for those frames. So the old counts and sizes come from different settings.
- The body/wing code has 16 flaws (marked `# LEGACY:` in `bodywing.py`). These include a NameError that turns many
  particles into NaN, copy-paste errors for the second wing tip, a wrong major-axis assumption, and unwrapped angle
  sectors. → Fix the clear bugs one commit at a time, with before/after numbers. Treat threshold choices separately.
- `minContrast`: on 17 camera files, 20 gives +17 % detections (35: +9 %) but almost no additional tracks
  (crude count 212 / 231 / 216 for 20 / 35 / 50). The extra detections are strongly defocused blobs of
  insects that are already seen. **Keep 50**; mention the sensitivity in the paper. Crops:
  scratchpad `mincontrast/mosaic_only20_stretched.png`.
- **Body/wing fixes merged** (9 commits, before/after numbers in each message). FWL NaN 23.8 % → 17 %, body length
  NaN 0.2 %; medians barely change (FWL 0.95 → ~1.0 mm). Contour merging is now transitive and lossless (+1.6 %
  particles). Judgement: body length is reasonably reliable; FWL is meaningful only for sharp insects, because on
  blurry blobs the "wing" is the blur halo. → FWL-based biomass only for the sharp Level 3 subset. Remaining method
  choices (histogram threshold, FWL as tip-to-axis-end line) to be revisited if time allows; a wing-tip-to-wing-root
  definition would be better.
- **Reproducibility:** OpenCV's KNN background subtraction samples randomly, so repeated runs differed by a few
  particles. `detectInsects` now seeds the OpenCV RNG (`insects.randomSeed`), and repeated runs are identical.
  VISSSlib's standard processing has the same issue (follow-up for VISSSlib).

## 4d. Levels 2–3: first end-to-end test (20240616, 20240820)

- Merged: frame-gap tracking with Hungarian assignment, track matching via `VISSSlib.matching.doMatch`
  (capture_id offset from geometrically consistent pairs, fallback to the nearest interval), and a per-insect Level 3
  table with an interval table of observed time. Also a CLI (`python -m visssinsects detect|track|match|level3`).
  Runtime per day with 8 jobs: detect 9–17 min; the other levels take < 1 min.
- 16 June: 7,578 insects (500 matched); 20 Aug: 4,275 (125 matched). 44 % have ≥ 7 frames; `sharp` (median
  blur ≥ 100) holds for 20 %, and sharp and ≥ 7 frames for 7–8 %.
- The old final table had only 328 and 150 insects on these days. This is not inflation by the new code. The old
  intermediate `level1group.nc` had 2,393 groups on 16 June, but from only 64 of 144 intervals: the old Level 0
  dropped most of the busy night intervals, and the old Level 3 then used only the frames its grouping selected.
  Per observed interval, old ~37 groups vs. new ~54 insects.
- Issues found (solved in 4e): tracks cut at the 10-min file boundaries, fragments of one insect as separate tracks,
  `maxFrameGap = 5` frames (36 ms) splitting flickering, defocused insects.

## 4e. Level 2 refinements: frame gap, file boundaries, fragments

- **Frame gap = 140 frames (1 s) with position limit.** The time gaps between consecutive detections have no sharp
  break (flat in log(gap) beyond ~10 frames, tracks 8323/7615/7409/7169/6699 for a gap of 5/20/40/140/700 on 16 June),
  but the position does. Share of detection pairs closer than 150 px: 95 % (2-5 frames apart), 71 % (6-10), 51 % (11-20),
  43 % (21-40), 25 % (41-140), 14 % (141-700); random pairs of positions: 5 %. Corrected for chance, 86 % (21-40) and
  72 % (41-140) of the close pairs are the same insect, 58 % beyond 140. A displacement limit `maxDriftPx = 150` replaces
  `maxJumpPx * gap` (would allow the whole image after 7 frames) and a gap penalty (`gapWeight`) prefers recently seen
  tracks. The position check also applies when only one track is open (before, one detection and one open track always
  joined): 1 % of the consecutive-frame pairs of the old tracks are 350-750 px apart (mostly two identical-looking blurry
  blobs in consecutive frames) and are now separate tracks.
- **Stitching over file boundaries** (`tracking.stitchFiles`, run by `track` after the per-file tracking): same cost as
  inside a file for tracks that end/start within `maxFrameGap` frames over the boundary; global id `YYYYMMDD-HHMMSS_camera_n`
  in `track_global` (a file alone has its own ids). Level 3 joins match rows that share a global id (`insectTable`).
  Effect is tiny: only 0-6 detections per camera and day are within 140 frames of a file boundary and 0-3 tracks per
  day are joined, because tracks last ~0.3 s. Day boundaries are not stitched.
- **Fragments.** 4-5 % of the frames have more than one detection; in half of those the closest boxes are <= 10 px apart
  (wing/body pieces, all 32 inspected crops are one insect). Detections of one frame with boxes closer than
  `mergeDistancePx = 10` are one object in the tracking. Tracks sharing >= 3 frames (>= 50 % of the shorter one) with a
  median separation <= 100 px are merged (separation is bimodal, 20-80 px vs > 300 px). Together 17 % of the tracks
  disappear (same-frame merge 16.6 %, parallel merge another 0.5 %).
- **Result** (insects, 16 June / 20 Aug; fraction >= 7 frames; sharp and >= 7 frames): before 7578 / 4275, 44 / 43 %,
  563 / 359; all fixes 6660 / 3133, 41 / 47 %, 449 / 278. Matched pairs 500 / 125 -> 434 / 101. The new code with the old
  parameters (gap 5, position check only) has 8668 / 4399, gap 140 alone 8009 / 3806, stitching alone 8668 / 4398,
  fragments alone 7242 / 3613.
- **RESOLVED (2026-11-12): the alternating blobs are raindrops** (each drop is seen in one or two frames; consecutive
  frames show different drops). Round detections (aspect ratio > 0.75 and complexity < 1.15) are now removed before
  tracking (`tracking.isRound`, `insects.roundFilter`). Thresholds come from insect detection on three rain intervals
  vs. the dry 20 Aug: 65 % vs. 4 % flagged. Effect: 16 June 6,660 → 4,764 insects (≥ 7 frames 41 → 56 %), 20 Aug
  3,133 → 3,172; sharp & ≥ 7 frames unchanged (452 / 278). 16 June had only 0.08 mm gauge rain but 10,171 round
  detections → drizzle or throughfall below the canopy that the crane gauge barely sees. This is relevant for the rain
  analysis in the paper. The Level 0 round fraction was also lowered from 0.5 to 0.45: heavy-rain files with
  > 100,000 particles had 0.48–0.49.
- Former open item, kept for reference: "alternating blobs". Identical round, defocused blobs alternate between two
  positions 200–850 px apart from frame to frame. Both resulting tracks always have the same number of detections
  (2/2, 3/3, 18/18, 37/37), and in A's frame nothing is visible at B's position. One object cannot do that. Candidate
  causes:
  - frame order or frame mapping (metaFrames, `record_id` → frame index; VISSSlib frameMapping fixes);
  - two stationary objects (e.g. on the window) detected in alternate frames by the background subtraction;
  - interleaved acquisition.
  
  Check consecutive raw frames of one example (mosaic: scratchpad `l23b/mosaics/old_tracks_jump_gt200px.png`).
  If it is an artefact, remove these detections; currently they become two tracks and inflate counts.

## 4f. Quicklooks, erosion, blur and rain (2026-11-13)

- **Quicklooks** (`visssinsects.quicklooks`, `python -m visssinsects quicklook`): per day 60 time tiles with random
  insects (sharpest leader | follower crop), coloured by level 3 class. To show blurry insects, detection now keeps
  every crop (`minBlur4picturewrite 0`; VISSSlib default keeps only blur >= 250).
- **Erosion 8x12 -> 3x3 (decided by Max).** The quicklooks showed cut-off insects. The original final erosion with an
  8x12 ellipse shrank the masks: legs and wings were cut off, thin sharp insects were often lost completely, the
  crops (= bounding box) cut through the insects, and Dmax/FWL were too small (20 Aug 21:40 median Dmax 53/80/91 px,
  FWL 1.2/2.0/2.4 mm for 8x12/3x3/none). The paper text already says 3x3. Comparison masks: scratchpad `erode/cmp_*.png`.
  Round filter rechecked with 3x3: removes ~80 % of the rain-interval detections, 3.3 % on the dry 20 Aug.
- **Blur (decided by Max): no blur limit for the counts (blur >= 0).** The original kept all blurry detections on
  purpose (paper l. 356: larger, less constrained volume). `scripts/blur_vs_rain.py`: raindrops are round at every
  blur and nearly always 1-frame tracks; blurry insects get rounder with blur (blur < 10 is shapeless) but persist
  (median 5-12 frames) and move up as often as down (not falling drizzle). So rain is separated by shape + track
  length (round filter + >= 7 frames), not by blur. The effective volume grows with blur and with insect size.
  **Paper:** discuss how the counts change with the blur limit (none, 10, 30, 100), with a figure of example images
  per blur class.
- **Rain as a product (requested by Max).** Level 3 interval table gets per camera the number of detections and of
  round detections (from level1detect, since a file with only round detections has no track file), and an interval
  status (observed / skipped as heavy rain in L0 / no video). Heavy-rain intervals skipped in L0 must count as observed
  rain, not as a data gap. Rain flag threshold from comparison with the crane gauge after the season run.
  Done (`rain.intervalRain`, `level3.intervalTable`): all 144 intervals per day, status observed / heavy_rain /
  no_video / failed / missing.
  **Rain flag (2026-11-13):** round detections alone are no rain indicator: round-looking insects are 3-6 % of the
  dry detections (90 % quantile 49 round per dry interval). Raindrops cross the image within one frame, so
  `n_drops` counts round detections without any detection within 60 px in +-2 frames (sample: 12 Sep 04:50 462
  round -> 1 drop; rain intervals keep nearly all). Flag `rain` = heavy-rain skip in a camera, or >= 20 drops that
  are >= 10 % of the detections of a camera; NaN if no camera observed. Gauge (crane, duration > 0, time stamp =
  interval end): POD 77 % (86 % for >= 60 s rain; the heavier rain is mostly skipped in L0 anyway), false alarms
  0.57 % of intervals > 1 h from gauge rain. Many "false alarms" are 20-40 min before gauge onset (VISSS sees the
  event start earlier). Details in the config comment.
  Season (job 113596): rain 800 intervals (133 h), no rain 14,279, unknown 1,913. **The video gaps are not random:**
  63 % of the intervals with gauge rain have no leader video, but only 8 % of the dry ones; 234 of the 267 mm of
  gauge rain fell in no_video intervals (616 intervals no_video in both cameras). The level0txt metadata exist there.
  So "no_video" mostly means rain. Cause (Max): the data were transferred over a poor cellular connection and rain
  videos are large (many particles), so they were often not transferred. Consequences:
  counts normalised by observed time are fine, but rain composites and the rain share of the season must use the
  gauge (or level0txt) for these intervals, and the data-gap statement in the paper must say so.
- **Day ownership.** A video started at 23:59:59 lies in the previous day's directory but belongs to the 00:00
  interval. All steps now select files by interval (`byInterval`), so every file belongs to exactly one day and days
  can run in parallel (before, detect/track listed by directory and match/level3 by interval -> race, level 3 KeyError
  on 4 and 27 July).
- **Season run (3x3, blur >= 0), 2026-11-13, jobs 113057 + 113352:** 121 days, 118 with data (no video 7-9 July),
  no failures. 395,934 insects, 217,269 with >= 7 frames, 24,235 sharp with >= 7 frames, 23,517 matched; median FWL of
  sharp >= 7 frames 2.36 mm. Intervals leader/follower: observed 14459/14706, heavy rain 235/319, no video 1887/1555,
  missing 411/412. 5.1 % of the leader detections in observed intervals are round. Loky semaphore errors on the nodes
  made 16 days retry detection once (season.sh retry), all succeeded.

## 4g. Season analysis (2026-11-13)

`visssinsects.analysis`: insects of a sample (`all`, `level3` = >= 7 frames any blur, `sharp` = level3 and sharp) per
**usable** interval (both cameras observed: 14,400 intervals = 2,400 h); rates per observed hour; diel cycle in local
mean solar time, mean over days with SE over days; Malaise comparison per Malaise sample period; gauge time stamp =
end of interval (`weatherStampAtEnd`); rain events from the gauge (gaps <= 30 min, >= 60 min dry before, classes by
peak 10-min rate, AMS 2.5 / 7.6 mm/h): 142 events (107 light, 13 moderate, 22 heavy), median 30 min, median 26 % of
their intervals with video.

**Night = light attraction (decided by Max: analyse day and night separately).** 86 % of the level3 insects are at
night (between sunset and sunrise): 300-410 per hour at 22-01 local solar time vs 8-30 per hour by day, up to 900 per
10 min; median gap between insects 2 s at night vs 45 s by day; night insects are larger (FWL of sharp ones 2.7 vs
1.4 mm) and blurrier (9 vs 22 % sharp). Interpretation: insects attracted by the VISSS backlight, circling it and
counted several times (tracks split after 1 s). So: the diel cycle shows the full day with night as its own regime
and the light attraction discussed; meteorology, Malaise and rain analyses use **daytime** rates
(`intervalCounts(..., when="day")`), night only as sensitivity.

**Dmax unit bug (fixed 2026-11-13, 381230e).** `calibration.slope` is px/um; level 3 multiplied Dmax and area by it,
so Dmax was 3.5x too small (median sharp insect 4.0 mm, not 1.2 mm). FWL and body length were right. Body/wing
lengths above the frame's Dmax (degenerate ellipse fits, up to 18 m) are now ignored. Paper l. 359 "15 px
(approximately 0.765 mm)" is wrong too: 15 px = 0.88 mm.

**Figures (P5, scripts in figures/, numbers in overleaf/numbers.tex), first results:**
- diel: night peak 412 h-1 at 23-24 h, daytime max 29 h-1 at 16-17 h; sharp share 22 % day, 9 % night.
- size-resolved: only the smallest class (< 0.2 mg / < 2 mm) peaks in the afternoon, all larger classes at night
  (light attraction of larger, mostly nocturnal insects).
- daytime rate vs daily weather: rho T_mean 0.73, T_max 0.69, RH -0.59, rain hours -0.35, wind 0.07 (n.s.).
- Malaise (17 weekly samples, daytime): VISSS sharp FWL biomass rho 0.79 (p < 0.001), level3 count 0.33 (p 0.20);
  night count 0.86 (shared autumn decline). Hourly samples 11-14 June: no relation.
- blur limits none/10/30/100 keep 100/64/25/11 % of the insects; diel shape unchanged.
- rain composite: weak, few moderate/heavy events have video after onset (rain videos missing); light rain shows
  no clear suppression, rates rise around onset.

## 5. Decisions (agreed 2026-11-12)

- **Detection.** Port it, then gate on a regression check against the existing `data_level2detect` (counts per interval,
  area/Dmax/FWL/body-length distributions on a sample of intervals). The goal is not to break insect detection.
  Reprocess only once the check passes or every difference is explained.
- **Tracking (L2).** No Kalman filter, because flight paths are random. Usually only one insect is in view, so:
  consecutive detections with a frame gap ≤ N belong to one insect. Only when several particles share a frame are they
  assigned frame-to-frame by nearest centroid plus size similarity (Hungarian assignment). The old t-test ran
  `ttest_ind` on the 4-vector (aspect ratio, area [px], blur, pixMax). It treats these 4 different quantities as
  4 samples of one variable, so the p-value mostly reflects the area in arbitrary units (same insect p≈0.97, very
  different insects p≈0.4 with threshold 0.5). Replace it and update the methods text.
- **VISSSlib.** A small, generic hook in VISSSlib is acceptable.
- **Hyytiälä.** Dropped for now. L0 becomes a simple, self-contained rain/insect screening on the existing
  standard `level1detect` files: per 10-min interval, the number of particles and the fraction of round particles
  (perimeter vs. area-equivalent-circle perimeter, aspect ratio). Many round particles = rain → skip; few oddly shaped
  particles = candidate. Its only purpose is to save processing time. Check it against the crane rain gauge.
- **Paper additions.** Start with the cheap reviewer requests; larger ones go to the discussion/outlook.
- **Overleaf.** `overleaf/` is its own git clone of the Overleaf project (synced by `git push`). The code repo ignores it;
  figure scripts write into `overleaf/figs/` and `overleaf/numbers.tex`. I commit there but ask before pushing.
- **Repo.** Local git only for now; GitHub later.
- **Compute.** SLURM and ptq (task queue) are available for reprocessing.
- **Missing raw video = data gap.** 3,442 camera files (~10 %; mostly at night, increasing to ~1,300 per
  month in Aug/Sep, some full days) have only the `.txt` frame metadata and `.jpg`, no `.mkv`. The old analysis
  had the same gap. Treat them as missing data: exclude these intervals consistently from all statistics
  (normalise counts by observed time, not by calendar time) and state the gap and its diel/seasonal
  distribution in the paper (methods + data availability).
- **Level 0 rule.** Skip a camera file if `n_particles > 5000` and `fraction_round > 0.5` (standard
  visss_1.2 level1detect). Light rain is kept on purpose (rain analysis).

## 4h. FWL statistic (2026-11-13)

The body/wing split fails in single frames (e.g. a line from a leg tip, dark wing veins counted as body; poor on
small insects of a few tens of px). Level 3 used the maximum over the frames, which picks those outliers.
`scripts/fwl_quantile.py` compared quantiles 0.5/0.75/0.9/max over the season (details in the config comment):
q90 agrees best between leader and follower (median deviation 17 vs 21 % for the max), removes the frame-number
bias of the max (+22 vs +48 %) and the FWL close to Dmax (0.1 vs 5.2 %). `level3.lengthQuantile: 0.9` for FWL and
body length. Effect: median FWL of sharp insects 2.2 -> 1.8 mm, dry mass 0.41 -> 0.28 mg; weekly Malaise rho of
the daytime dry mass 0.79 -> 0.70 (p = 0.002; not used for the choice). Open: a geometric check of the FWL line.

## 4i. FWL line check, grouping quicklook, camera alignment (2026-11-13 to 2026-11-16)

- **FWL line check** (`bodywing.checkFWLLine`, `insects.detection.fwlLineCheck`): line on the insect, starting at
  the body, ending in a wing >= 3 px wide. On 842 matched sharp insects (12 days) it keeps 16 % instead of 61 % of
  the frames and lowers the leader/follower agreement (rho 0.72 -> 0.58). The wing mask is mostly legs, antennae and
  blur halo, so the check is implemented but disabled. FWL/dry mass remain weak measures.
- **Grouping quicklook** (`quicklooks_grouping.py`, command `grouping`): flight paths per camera coloured by track
  segment with other detections within 1 s in grey, and crop strips along the track; 30 class-balanced insects/day.
- **Missed matches** (`scripts/single_camera_check.py`): single-camera insects with an insect in the other camera
  in the same frames at a consistent image row. Sharp single-camera insects with such a partner: 1 % in June, 41 %
  in July, 37 % in Aug/Sep. Cause 1: `config.rotate` had June estimates only; the cameras moved during the 7-9 July
  gap (z off by ~11 px, matching sigma 2.5 px; frame offset estimates flipping between -1 and +1, whole evenings
  without matching) and drifted afterwards. Cause 2: one-to-one matching left pieces of insects that leave and
  re-enter one camera's image as extra insects.
- **Fix**: `rotation.py` fits phi, theta and Ofz per day with `VISSSlib.matching.retrieveRotation` (matching width
  15 -> 6 -> 2.5 px); estimates in `insects_v2/rotation/`, added to `config.rotate` by `readSettings`. Ofz 57-60 px in
  June, 47 after the gap, 36 in September. Days with too few pairs use the previous day's estimate (refit one after
  the other). `resolveTrackPairs` joins a further track that shares >= 2 pairs with the insect's track in the other
  camera and does not overlap in time with the insect's tracks in its own camera.
- **Effect** (first pass): insects 395,934 -> 385,805; >= 7 frames 217,269 -> 210,746; sharp 24,235 -> 20,155;
  matched 23,517 -> 30,556; sharp insects matched in Jul/Aug/Sep 46/38/35 % -> 79/67/68 %. Remaining sharp
  single-camera insects with a partner: 1-2 % Jun-Aug, 7 % Sep, 35 % Oct (34 insects); 90 of 121 days have an own
  alignment estimate. Paper numbers: Malaise dry-mass rho 0.70 -> 0.80, matched share of sharp insects 49 -> 75 %,
  smallest dry-mass class peaks at 15 h again (like the smallest body-length class).

## 4j. Recovered videos (2026-11-17/18)

- The 3,442 camera files without video (4b "missing raw video") were recovered into the level 0 tree. Their standard
  visss_1.2 level1detect files were `.broken.txt` placeholders ("movie files of other threads not found"), written
  when the videos were missing (Aug 2026). The placeholders were archived
  (`insects_v2/eval_videos/broken_placeholders/level1detect_broken.tar`), the standard detection rerun
  (`scripts/slurm/standard_detect.sh`, VISSSlib main), then insect detection (new videos only), tracking, alignment,
  matching, level 3 and quicklooks for the whole season. Old level 3 and rotation in `insects_v2/eval_videos/before/`.
- Effect: usable 2,400 -> 2,569 h (85 -> 91 %), no `no_video` intervals left. Insects (>= 7 frames) 210,746 ->
  323,963, sharp 20,155 -> 29,154, matched share of sharp 75 -> 79 %. The recovered files were mostly insect-rich
  nights (night hours 848 -> 1,010, night/day ratio 11.1 -> 15.9, night share 86 -> 91 %) and rain. Daytime
  results nearly unchanged (day rate 18.1 -> 18.3/h, Malaise dry-mass rho 0.80). Nocturnal rates now weakly related
  to rain duration (rho -0.26, p = 0.005). Smallest dry-mass class: night values (1.8x) slightly above the 15 h
  afternoon peak (1.5x).
- Level 0 screening with all rain files (superseded by 4k): skips 6.9 % of the files (was 2.1 %), 98 % of files with >= 0.2 mm/10 min but
  also 73 % with < 0.1 mm; 7 % of the intervals are skipped heavy rain, not usable. The rain composite therefore
  hardly changed. Open: process the rain intervals (raise the level 0 thresholds or switch the screening off) to
  study the response to rain.
- Screening and rain-flag statistics are now computed (`analysis.screeningStatistics`, `rainFlagStatistics`) and
  written as macros by `figures/processing.py`. `rematch.sh` refits rejected alignment days one after the other.

## 4k. Heavy rain processed, sharp sample (2026-11-18)

- Level 0 now only flags heavy rain (`level0.skipHeavyRain: false`, flag `{role}_l0_heavy` enters the rain flag);
  the 2,044 flagged videos were detected (`scripts/slurm/detect_files.sh`, one forked process per video because loky
  lost its semaphores on hour-long rain videos), then tracking, rematch, level 3, quicklooks. Usable 2,763 h (98 %).
- Sharp insects in heavy rain are insects (`scripts/rain_sharp_check.py`, quicklooks in `insects_v2/eval_rain/`):
  1.1/h by day and 5.7/h at night vs 3.7 and 24.8/h in dry intervals, same frames, size, blur and matched share.
  Blurred insects are not checked in rain.
- **All statistics use the sharp sample** (`analysis.sample: sharp`, decided by Max): known sampling volume,
  separable from raindrops. 29,732 sharp of 334,367 insects >= 7 frames (11x; 5.5x by day, 13x at night), diel
  shape of both rho 0.95. `blur_limit` figure removed.
- Frame limit `maxMovingObjects: 5` (original value): frames with more contours (any size) in the foreground mask
  are dropped by the detection, on average 14 % of the frames (9 % by day, 20 % at night and in heavy rain). Busy
  frames are lost, so busy periods (night) are undercounted. Open: rerun detection with a higher limit.
- Rain composite (daytime, sharp): heavy rain onset interval 4.7x the baseline in 5 of 7 events (quicklooks: flies,
  crane flies), then near zero; light rain no effect.
- Standard visss_1.2 reprocessing paused: metaRotation must run one day after the other (valid through 20240625),
  then level1match .. level2track.
