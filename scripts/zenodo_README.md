# VISSS insect observations, Leipzig floodplain forest, June to October 2024

Data behind the paper on monitoring aerial insects with the Video In Situ Snowfall Sensor
(VISSS) (Addison et al.). The VISSS was operated from 11 June to 9 October 2024 next to a
Malaise trap in the Leipzig floodplain forest, Germany. Processing and figure code:
https://github.com/maahn/VISSSinsects, version 0.1.0 (built on
https://github.com/maahn/VISSSlib, version 1.2.3). The version is part of the file names
(`level3insects_V0.1.0_...`).

## Files

| File | Content |
|---|---|
| `insects.tar.gz` | `level3insects/YYYY/MM/DD/*.nc`: one netCDF file per day. `rotation/*.yaml`: daily camera alignment |
| `ancillary.tar.gz` | Malaise trap biomass per sample (csv) and sunrise/sunset times for Leipzig 2024 |
| `weather_station.tar.gz` | 10-min data of the weather station on top of the Leipzig Canopy Crane |
| `settings.tar.gz` | Processing settings; `auwald_insects_zenodo.yaml` points to the unpacked data |
| `SHA256SUMS` | Checksums |

The raw video (about 260 GB) is not included and is available from the authors on request.

## Reproducing the figures

Clone the code, unpack all archives into `data/zenodo/` inside it, and run from the root of
the repository, for example

```bash
for f in *.tar.gz; do tar -xzf "$f" -C /path/to/VISSSinsects/data/zenodo; done
```

```bash
PYTHONPATH=src python figures/diel_cycle.py data/zenodo/auwald_insects_zenodo.yaml
```

Figures and numbers are written to `overleaf/figs/` and `figures/numbers/`. The method figure
(`figures/method.py`) also needs the images and tracks of the intermediate processing levels,
which are not included.

## Level 3 files

All times are UTC. A 10-min `interval` is labelled with its start.

### One entry per 10-min interval (dimension `interval`, 144 per day)

`leader_*` and `follower_*` refer to the two cameras.

| Variable | Meaning |
|---|---|
| `{camera}_status` | `observed`, `no_video`, `failed` or `missing` |
| `{camera}_observed` | status is `observed` |
| `{camera}_n_detections` | detected objects in all frames |
| `{camera}_n_round` | round detections |
| `{camera}_n_drops` | isolated round detections, counted as raindrops |
| `{camera}_skipped_frames` | fraction of frames skipped by the detection |
| `rain` | rain flag from the VISSS (1 rain, 0 no rain, NaN unknown) |
| `n_insects` | insects in the interval |
| `n_chains` | left-out chains of raindrops (tracks with `track_adjacency` below 0.5) |

### One entry per insect (dimension `insect_id`)

| Variable | Meaning | Unit |
|---|---|---|
| `interval_start` | 10-min interval of the insect | UTC |
| `start_time`, `end_time` | first and last detection | UTC |
| `camera` | cameras that saw it: `both`, `leader`, `follower` | |
| `matched` | seen by both cameras at the same time | |
| `n_matched_pairs` | frames matched between the cameras | |
| `n_frames`, `n_frames_leader`, `n_frames_follower` | frames with a detection (`n_frames`: maximum of the cameras) | |
| `leader_track`, `follower_track` | track identifiers, several separated by `;` | |
| `size_camera` | camera used for the sizes (the sharper one) | |
| `Dmax_max`, `Dmax_median` | maximum dimension | mm |
| `area_median` | projected area | mm² |
| `body_length` | body length | mm |
| `length_legfree` | median leg-free length over the frames | mm |
| `n_legfree` | frames with a valid leg-free length | |
| `FWL` | forewing length: `length_legfree` / 1.49 (calibrated on manually measured insects) | mm |
| `n_FWL` | frames with a valid forewing length | |
| `FWL_split`, `n_FWL_split` | forewing length from the body/wing split and its frames, not used in the paper | mm |
| `biomass_mg` | dry mass from forewing length (NaN without it) | mg |
| `blur_median`, `blur_leader`, `blur_follower` | sharpness index, larger is sharper | |
| `track_fill` | share of the frames spanned by the track that have a detection (largest of its tracks) | |
| `track_adjacency` | share of the frames of the track with a detection in an adjacent frame (largest of its tracks) | |
| `enough_frames`, `sharp` | quality flags | |

The paper uses insects with `n_matched_pairs` of at least 3 in intervals observed by both
cameras and without very dense rain (`insects.analysis` and `insects.rain` in the settings).
Forewing length and dry mass are weak measures.
