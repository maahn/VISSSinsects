#!/bin/bash
# Rerun the standard VISSSlib detection (visss_1.2 level1detect, the snow product used by the
# level 0 rain screening) for a list of raw files, e.g. for videos that were restored after the
# standard processing had written `.broken.txt` placeholders ("movie files ... not found").
# Remove the placeholders first, otherwise --skip-existing skips the files.
#
#   sbatch --export=ALL,LIST=/path/to/txt_files.txt scripts/slurm/standard_detect.sh
#
# The list holds the level 0 `.txt` files, one per line; array task i processes every
# NTASKS-th file (line number modulo NTASKS = i).
#
#SBATCH --job-name=std-detect
#SBATCH --partition=pq2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --array=0-11
#SBATCH --output=/projekt1/ag_maahn/data_obs_nobackup/auwald/insects_v2/logs/stddetect-%A_%a.out

SITE=/projekt1/ag_maahn/VISSS_config/auwald_v1.yaml
JOBS=${SLURM_CPUS_PER_TASK:-16}
NTASKS=${SLURM_ARRAY_TASK_COUNT:-1}
TASK=${SLURM_ARRAY_TASK_ID:-0}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON=/projekt4/ag_maahn/mmaahn/miniforge/envs/py313/bin/python
echo "$(date -u) host $(hostname) task $TASK of $NTASKS," \
    "VISSSlib $(git -C /home/mmaahn/projectsSrv/VISSSlib rev-parse --short HEAD)"

cd /tmp
awk -v n=$NTASKS -v i=$TASK 'NR % n == i' "$LIST" \
    | xargs -P $JOBS -I{} sh -c "$PYTHON -m VISSSlib detection.detectParticles $SITE {} --skip-existing \
        >/dev/null 2>&1 || echo FAILED {}"
echo "$(date -u) done"
