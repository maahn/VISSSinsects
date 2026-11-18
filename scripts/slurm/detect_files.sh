#!/bin/bash
# Insect detection for a list of level 0 videos, spread over several nodes, e.g. the heavy-rain
# videos after switching off the level 0 skipping. A per-day array (season.sh) leaves most cores
# idle when a day has only a few slow (rain) videos.
#
#   python -m visssinsects listdetect config/auwald_insects.yaml 20240611-20241009 | grep ^/ > list.txt
#   sbatch --export=ALL,LIST=list.txt scripts/slurm/detect_files.sh
#   sbatch --export=ALL,STEPS=track scripts/slurm/season.sh   # then track the days again
#
# Array task i processes every NTASKS-th video (line number modulo NTASKS = i).
#
#SBATCH --job-name=insects-detect
#SBATCH --partition=pq2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --array=0-5
#SBATCH --output=/projekt1/ag_maahn/data_obs_nobackup/auwald/insects_v2/logs/detectfiles-%A_%a.out

REPO=/home/mmaahn/projectsSrv/VISSSinsects2
SETTINGS=$REPO/config/auwald_insects.yaml
JOBS=${SLURM_CPUS_PER_TASK:-16}
NTASKS=${SLURM_ARRAY_TASK_COUNT:-1}
TASK=${SLURM_ARRAY_TASK_ID:-0}
export PYTHONPATH=$REPO/src:/home/mmaahn/projectsSrv/VISSSlib/.claude/worktrees/insect-hooks/src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON=/projekt4/ag_maahn/mmaahn/miniforge/envs/py313/bin/python
echo "$(date -u) host $(hostname) task $TASK of $NTASKS, visssinsects $(git -C $REPO rev-parse --short HEAD)"

cd $REPO
awk -v n=$NTASKS -v i=$TASK 'NR % n == i' "$LIST" \
    | xargs -P $JOBS -I{} sh -c "$PYTHON -c 'import sys; from visssinsects.__main__ import _detectOne; _detectOne(sys.argv[1], None, sys.argv[2])' $SETTINGS {} 2>/dev/null | grep FAILED"
echo "$(date -u) done"
