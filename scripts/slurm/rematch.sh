#!/bin/bash
# Redo the camera alignment, matching and level 3 for the whole season (all days on one
# node), e.g. after a change of the matching or level 3 code. Detection is not touched,
# tracking only with TRACK=yes. The alignment of all days is estimated first (in parallel), because the
# settings read by the matching include all daily estimates.
#
#   sbatch scripts/slurm/rematch.sh
#   sbatch --export=ALL,ROTATION=no scripts/slurm/rematch.sh   # keep the alignment
#   sbatch --export=ALL,TRACK=yes scripts/slurm/rematch.sh     # redo the tracking first (~25 s per
#       day), e.g. to remove track files of an earlier run whose videos now have no detections
#
#SBATCH --job-name=insects-rematch
#SBATCH --partition=pq2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --output=/projekt1/ag_maahn/data_obs_nobackup/auwald/insects_v2/logs/rematch-%j.out

REPO=/home/mmaahn/projectsSrv/VISSSinsects2
SETTINGS=$REPO/config/auwald_insects.yaml
START=20240611
NDAYS=121
JOBS=${SLURM_CPUS_PER_TASK:-16}

export PYTHONPATH=$REPO/src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON=/projekt4/ag_maahn/mmaahn/miniforge/envs/py313/bin/python
echo "visssinsects $(git -C $REPO rev-parse --short HEAD)"

cd $REPO
if [ "${TRACK:-no}" = "yes" ]; then
    echo "$(date -u) track"
    for ((i = 0; i < NDAYS; i++)); do date -u -d "$START + $i days" +%Y%m%d; done \
        | xargs -P $JOBS -I{} sh -c "$PYTHON -m visssinsects track $SETTINGS {} --force > /dev/null 2>&1 \
            || echo FAILED track {}"
fi
if [ "${ROTATION:-yes}" != "no" ]; then
    echo "$(date -u) rotation"
    for ((i = 0; i < NDAYS; i++)); do date -u -d "$START + $i days" +%Y%m%d; done \
        | xargs -P $JOBS -I{} sh -c "$PYTHON -m visssinsects rotation $SETTINGS {} --force 2>/dev/null \
            || echo FAILED rotation {}"
    # rejected days (too few pairs for the wide first step) once more, one after the other, so that
    # each starts from the estimate of the previous day (the parallel run used older priors)
    REJECTED=$($PYTHON - "$SETTINGS" <<'EOF'
import glob, sys, yaml
from visssinsects.config import readSettings
from visssinsects.rotation import rotationDir
for f in sorted(glob.glob(f"{rotationDir(readSettings(sys.argv[1]))}/rotation_*.yaml")):
    est = yaml.safe_load(open(f))
    if not est.get("accepted", False):
        print(str(est["time"])[:8])
EOF
)
    REJECTED=$(echo "$REJECTED" | grep -E '^[0-9]{8}$')
    echo "$(date -u) refit of the rejected days:" $REJECTED
    for DAY in $REJECTED; do
        $PYTHON -m visssinsects rotation $SETTINGS $DAY --force 2>/dev/null || echo "FAILED rotation $DAY"
    done
fi
for ((i = 0; i < NDAYS; i++)); do
    DAY=$(date -u -d "$START + $i days" +%Y%m%d)
    echo "$(date -u) day $DAY"
    $PYTHON -m visssinsects match $SETTINGS $DAY --jobs $JOBS --force 2>/dev/null \
        || echo "$(date -u) FAILED match $DAY"
    $PYTHON -m visssinsects level3 $SETTINGS $DAY 2>/dev/null \
        || echo "$(date -u) FAILED level3 $DAY"
done
echo "$(date -u) done"
