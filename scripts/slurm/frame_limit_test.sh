#!/bin/bash
# Detection of a few videos without the frame limit (scripts/frame_limit_test.py).
#
#   sbatch --export=ALL,STAMPS="20240720-213000 20240720-111000" scripts/slurm/frame_limit_test.sh
#
#SBATCH --job-name=insects-framelimit
#SBATCH --partition=pq1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --output=/projekt1/ag_maahn/data_obs_nobackup/auwald/insects_v2/logs/framelimit-%j.out

REPO=/home/mmaahn/projectsSrv/VISSSinsects2
OUT=/projekt1/ag_maahn/data_obs_nobackup/auwald/insects_v2/eval_framelimit
export PYTHONPATH=$REPO/src:/home/mmaahn/projectsSrv/VISSSlib/.claude/worktrees/insect-hooks/src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON=/projekt4/ag_maahn/mmaahn/miniforge/envs/py313/bin/python
echo "$(date -u) host $(hostname), visssinsects $(git -C $REPO rev-parse --short HEAD)"
cd $REPO
$PYTHON scripts/frame_limit_test.py detect config/auwald_insects.yaml $OUT $STAMPS 2>&1 | grep -v "SKIPPED\|WARNING"
$PYTHON scripts/frame_limit_test.py compare config/auwald_insects.yaml $OUT $STAMPS 2>&1 | grep -v WARNING
echo "$(date -u) done"
