#!/bin/bash
# Process the Auwald insect season, one array task per day:
# detect -> track -> match -> level3 -> quicklook -> grouping.
#
#   sbatch scripts/slurm/season.sh                 # whole season (20240611 + 0..120 days)
#   sbatch --array=82 scripts/slurm/season.sh      # one day (test)
#   sbatch --export=ALL,STEPS=detect,FORCE=--force scripts/slurm/season.sh  # redo detection only
#   sbatch --export=ALL,STEPS="detect track",FORCE="--force --redo-above 5" scripts/slurm/season.sh  # redo only videos that had frames above the old limit
#   sbatch --export=ALL,STEPS="bodywing track",FORCE=--force scripts/slurm/season.sh  # new body/wing split, then rematch.sh
#   sbatch --export=ALL,STEPS=quicklook scripts/slurm/season.sh             # quicklooks only
#   sbatch --export=ALL,STEPS=grouping scripts/slurm/season.sh              # grouping quicklooks only
#
#SBATCH --job-name=insects
#SBATCH --partition=pq2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --array=0-120
#SBATCH --output=/projekt1/ag_maahn/data_obs_nobackup/auwald/insects_v2/logs/slurm-%A_%a.out

REPO=/home/mmaahn/projectsSrv/VISSSinsects2
SETTINGS=$REPO/config/auwald_insects.yaml
START=20240611
JOBS=${SLURM_CPUS_PER_TASK:-16}

# VISSSlib with the detection hooks (branch insect-hooks)
export PYTHONPATH=$REPO/src:/home/mmaahn/projectsSrv/VISSSlib/.claude/worktrees/insect-hooks/src
# one OpenCV/BLAS thread per worker process
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON=/projekt4/ag_maahn/mmaahn/miniforge/envs/py313/bin/python

DAY=$(date -u -d "$START + ${SLURM_ARRAY_TASK_ID:-0} days" +%Y%m%d)
echo "$(date -u) host $(hostname) day $DAY jobs $JOBS"
echo "visssinsects $(git -C $REPO rev-parse --short HEAD)," \
    "VISSSlib $(git -C /home/mmaahn/projectsSrv/VISSSlib/.claude/worktrees/insect-hooks rev-parse --short HEAD)"

cd $REPO
for STEP in ${STEPS:-detect track match level3 quicklook grouping}; do
    echo "$(date -u) start $STEP"
    # retry once (joblib/loky occasionally fails to start its workers), and stop the day if a step
    # fails twice, so that later steps never run on a mix of old and new files
    if ! $PYTHON -m visssinsects $STEP $SETTINGS $DAY --jobs $JOBS $FORCE; then
        echo "$(date -u) retry $STEP $DAY"
        if ! $PYTHON -m visssinsects $STEP $SETTINGS $DAY --jobs $JOBS $FORCE; then
            echo "$(date -u) FAILED $STEP $DAY"
            exit 1
        fi
    fi
done
echo "$(date -u) done $DAY"
