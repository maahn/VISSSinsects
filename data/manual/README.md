# Manual forewing lengths

`fwl_manual.csv`: forewing length (FWL) measured by hand on 3-4 frames each of 32 sharp
insects in the common observation volume (Dec 2026, blind: the measuring page showed the
image only, no mask or automatic length). The frames come from the camera that Level 3
sizes the insect with (the sharper one). The FWL of an insect is the largest manual value
of its frames, because the wing is foreshortened in the others.

Columns:

- `insect`: number of the insect (0-31)
- `frame`: id of the measured frame
- `camera`: camera role (`leader` or `follower`)
- `interval`: time stamp of the Level 2 file of the frame (YYYYMMDD-HHMMSS)
- `pid`: particle id of the detection in that file
- `status`: `measured`, or `none` if no forewing was visible
- `fwl_mm`: manual FWL [mm], empty if `none`

Used by `figures/calibration.py` and to set `insects.level3.legFree.toFWL` in
`config/auwald_insects.yaml`.
