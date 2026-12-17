# Manual forewing lengths

## `fwl_largest.csv` (used)

Largest forewing length (FWL) of 103 insects, measured by hand (17 Dec 2026, blind: the
measuring page showed the images only, no mask or automatic length;
`scripts/fwl_largest_sample.py`). For each insect all valid frames of the camera that Level 3
sizes it with (the sharper one; at most 40, spread over the track) were shown side by side;
the forewing was measured in the frame where it looked longest. The insects are the 32 of
`fwl_manual.csv`, 68 sharp insects of the analysis sample drawn evenly over the logarithm of
their FWL, and 3 very large ones (a fly, a crane fly, a moth).

Columns:

- `insect`: id on the measuring page (m001-m103)
- `frame`: index of the measured frame among those shown
- `n_frames_shown`: number of frames shown
- `camera`: camera role (`leader` or `follower`)
- `interval`: time stamp of the Level 2 file of the frame (YYYYMMDD-HHMMSS)
- `pid`: particle id of the detection in that file
- `status`: `measured` (all)
- `fwl_mm`: manual FWL [mm]

## `fwl_manual.csv` (earlier)

FWL measured on 3-4 random frames each of 32 sharp insects (Dec 2026); the FWL of an insect
is the largest of its frames. Same columns except `frame` (id of the frame) and no
`n_frames_shown`; `status` is `none` if no forewing was visible.

Used by `figures/calibration.py` (file given by `insects.ancillary.fwlManual` in
`config/auwald_insects.yaml`) to set `insects.level3.legFree.toFWL`.
