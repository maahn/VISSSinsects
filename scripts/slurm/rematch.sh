#!/bin/bash
# Redo matching and level 3 for the whole season (all days on one node), e.g. after a
# change of the matching or level 3 code. Detection and tracking are not touched.
#
#   sbatch scripts/slurm/rematch.sh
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

export PYTHONPATH=$REPO/src:/home/mmaahn/projectsSrv/VISSSlib/.claude/worktrees/insect-hooks/src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON=/projekt4/ag_maahn/mmaahn/miniforge/envs/py313/bin/python
echo "visssinsects $(git -C $REPO rev-parse --short HEAD)"

cd $REPO
for ((i = 0; i < NDAYS; i++)); do
    DAY=$(date -u -d "$START + $i days" +%Y%m%d)
    echo "$(date -u) day $DAY"
    $PYTHON -m visssinsects match $SETTINGS $DAY --jobs $JOBS --force 2>/dev/null \
        || echo "$(date -u) FAILED match $DAY"
    $PYTHON -m visssinsects level3 $SETTINGS $DAY 2>/dev/null \
        || echo "$(date -u) FAILED level3 $DAY"
done
echo "$(date -u) done"
